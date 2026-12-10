// SPDX-FileCopyrightText: 2026 Foundation Devices, Inc. <hello@foundation.xyz>
// SPDX-License-Identifier: MIT

// Reading Penlock share strips and handwritten phrases from camera frames with Bitcoin Vision's
// on-device models.
//
// Inference takes far longer than a frame, so it runs on its own thread. Frames are only handed over
// while that thread is idle, so the preview never waits on the model and no backlog builds up.

use std::sync::mpsc;

use image::RgbImage;
use penlock::word::WORD_LEN;
use penlock::{Distribution, ShareIndex};
use penlock_scan::{ScanOptions, Scanner};
use slint_keyos_platform::slint::{Rgb8Pixel, SharedPixelBuffer};

pub const SIZE: u32 = camera::CAMERA_WIDTH as u32;
// tract's graph optimisation recurses deeply; the KeyOS default thread stack is too small for it.
// ponytail: fixed guess, raise it if the reader thread faults while loading the model.
const READER_STACK: usize = 8 << 20;

#[derive(Clone, Copy, PartialEq)]
pub enum Source {
    Shares,
    Phrase,
    Qr,
}

pub enum Event {
    /// The model is loaded and reading.
    Ready,
    Failed(String),
    Read { index: ShareIndex, cells: Vec<[Distribution; WORD_LEN]>, unread: usize },
    /// A written phrase, in reading order. A passing checksum doesn't prove it was read correctly.
    Words { words: Vec<String>, checksum: bool },
    /// A QR code's text.
    Qr(String),
    /// The frame had nothing readable.
    Nothing,
}

/// What a reader is handed: a camera frame, or an uploaded photo, still encoded. An upload carries the
/// share that was tapped, which only names a strip whose own code can't be read.
enum Job {
    Frame(RgbImage),
    Upload(Vec<u8>, Option<ShareIndex>),
}

pub struct Reader {
    frames: mpsc::SyncSender<Job>,
    pub events: mpsc::Receiver<Event>,
}

impl Reader {
    pub fn start(source: Source) -> Self {
        // Zero capacity: a send only succeeds while the thread is blocked waiting for a frame.
        let (frames, frame_rx) = mpsc::sync_channel::<Job>(0);
        let (event_tx, events) = mpsc::channel();
        std::thread::Builder::new()
            .name("penlock-reader".into())
            .stack_size(READER_STACK)
            .spawn(move || {
                let before = if source == Source::Phrase { bench() } else { String::new() };
                // KeyOS schedules by strict priority on one core: at the UI's priority, minutes of model
                // work would freeze the screen, the camera preview and the back button.
                if let Err(e) = xous::set_thread_priority(xous::ThreadPriority::AppBackground0) {
                    log::warn!("reader priority: {e:?}");
                }
                if source == Source::Phrase {
                    log::info!("bench: default priority: {before} | background priority: {}", bench());
                }
                match source {
                    Source::Shares => read_shares(frame_rx, event_tx),
                    Source::Phrase => read_phrases(frame_rx, event_tx),
                    Source::Qr => read_qr_codes(frame_rx, event_tx),
                }
            })
            .expect("spawn reader thread");
        Self { frames, events }
    }

    /// Hand a frame to the reader if it is idle. Returns false (and drops the frame) if it is busy.
    pub fn offer(&self, frame: RgbImage) -> bool { self.frames.try_send(Job::Frame(frame)).is_ok() }

    /// The same for an uploaded photo. Returns false if the reader is busy.
    pub fn offer_upload(&self, photo: Vec<u8>, share: Option<ShareIndex>) -> bool {
        self.frames.try_send(Job::Upload(photo, share)).is_ok()
    }
}

/// Free memory in MB, for the device log. ponytail: diagnostic only; drop once the device timings are known.
fn free_mb() -> usize {
    #[cfg(keyos)]
    return xous::get_system_stat(xous::SystemStat::FreeMemory).unwrap_or(0) >> 20;
    #[cfg(not(keyos))]
    0
}

/// Raw speed of this thread: a register-only loop (CPU clock and share of the CPU), a sum over 16 KB (L1
/// cache) and over 4 MB (RAM). ponytail: diagnostic for the Prime's slow reads; drop once explained.
fn bench() -> String {
    use std::hint::black_box;
    use std::time::Instant;
    let t = Instant::now();
    let mut x = 1u32;
    for i in 0..10_000_000u32 {
        x = black_box(x.wrapping_mul(1_664_525).wrapping_add(i));
    }
    let spin = t.elapsed().as_nanos() as f64 / 10e6;
    let sum = |buf: &[u32], passes: usize| {
        let t = Instant::now();
        let mut s = 0u32;
        for _ in 0..passes {
            for v in buf {
                s = black_box(s.wrapping_add(*v));
            }
        }
        black_box(s);
        (buf.len() * 4 * passes) as f64 / t.elapsed().as_secs_f64() / 1e6
    };
    let small = vec![1u32; 4096];
    let big = vec![1u32; 1 << 20];
    format!("spin {spin:.1} ns/iter, L1 {:.0} MB/s, RAM {:.0} MB/s", sum(&small, 256), sum(&big, 4))
}

/// The share strip reader, with Penlock's own cell model (models/README.md): 3.1 M multiply-adds a cell,
/// against 203 M for bitcoin-vision's cell-reference.onnx, in the same ONNX contract.
pub fn share_scanner() -> Result<Scanner, penlock_scan::ScanError> {
    Scanner::new(penlock_scan::ModelBytes { cells: include_bytes!("../models/cell-student.onnx") })
}

fn read_shares(jobs: mpsc::Receiver<Job>, events: mpsc::Sender<Event>) {
    let started = std::time::Instant::now();
    log::info!("share reader: loading, {} MB free", free_mb());
    let scanner = match share_scanner() {
        Ok(s) => s,
        Err(e) => {
            let _ = events.send(Event::Failed(e.to_string()));
            return;
        }
    };
    log::info!("share reader: ready in {:.1} s, {} MB free", started.elapsed().as_secs_f32(), free_mb());
    let _ = events.send(Event::Ready);
    for job in jobs {
        let started = std::time::Instant::now();
        let (read, tapped) = match job {
            Job::Frame(frame) => (scanner.scan_rgb(&frame, ScanOptions::default()), None),
            Job::Upload(photo, tapped) => (scanner.scan(&photo, ScanOptions::default()), tapped),
        };
        log::info!(
            "share reader: read in {:.1} s ({}), {} MB free",
            started.elapsed().as_secs_f32(),
            if read.is_ok() { "ok" } else { "no strip" },
            free_mb()
        );
        let event = match read {
            Ok(result) => result
                .shares
                .into_iter()
                .find_map(|s| {
                    let index = s.identity.share().or(tapped)?;
                    Some(Event::Read { index, unread: s.unread.len(), cells: s.cells })
                })
                .unwrap_or(Event::Nothing),
            Err(_) => Event::Nothing,
        };
        if events.send(event).is_err() {
            break;
        }
    }
}

fn read_phrases(jobs: mpsc::Receiver<Job>, events: mpsc::Sender<Event>) {
    let started = std::time::Instant::now();
    let haller = match crate::haller::Haller::new() {
        Ok(h) => h,
        Err(e) => {
            let _ = events.send(Event::Failed(format!("Haller-1: {e}")));
            return;
        }
    };
    log::info!("phrase reader: Haller-1 ready in {:.1} s", started.elapsed().as_secs_f32());
    let _ = events.send(Event::Ready);
    for job in jobs {
        let started = std::time::Instant::now();
        let photo = match job {
            Job::Frame(frame) => Some(image::DynamicImage::ImageRgb8(frame).into_luma8()),
            Job::Upload(photo, _) => image::load_from_memory(&photo).ok().map(|i| i.into_luma8()),
        };
        let (read, stages) = photo.map(|p| haller.read(&p)).unwrap_or_default();
        log::info!(
            "phrase reader: {} words in {:.1} s ({stages} s): {:?}",
            read.len(),
            started.elapsed().as_secs_f32(),
            read.iter().map(|w| (w.word, w.margin.round())).collect::<Vec<_>>()
        );
        let event = if read.is_empty() {
            Event::Nothing
        } else {
            let words: Vec<String> = read.iter().map(|w| w.word.to_string()).collect();
            let checksum = bip39::Mnemonic::parse_in_normalized(bip39::Language::English, &words.join(" ")).is_ok();
            Event::Words { words, checksum }
        };
        if events.send(event).is_err() {
            break;
        }
    }
}

fn read_qr_codes(jobs: mpsc::Receiver<Job>, events: mpsc::Sender<Event>) {
    let _ = events.send(Event::Ready);
    for job in jobs {
        let Job::Frame(frame) = job else { continue };
        let event = decode_qr(&frame).map_or(Event::Nothing, Event::Qr);
        if events.send(event).is_err() {
            break;
        }
    }
}

fn decode_qr(frame: &RgbImage) -> Option<String> {
    let mut image = rqrr::PreparedImage::prepare_from_greyscale(frame.width() as usize, frame.height() as usize, |x, y| {
        let [r, g, b] = frame.get_pixel(x as u32, y as u32).0;
        ((r as u16 + g as u16 + b as u16) / 3) as u8
    });
    image.detect_grids().iter().find_map(|grid| grid.decode().ok().map(|(_, text)| text))
}

/// Convert the visible part of a camera frame into the model's input and a preview buffer.
pub fn convert(content: &[u8]) -> (RgbImage, SharedPixelBuffer<Rgb8Pixel>) {
    let mut rgb = Vec::with_capacity((SIZE * SIZE * 3) as usize);
    #[cfg(keyos)]
    for px in content.chunks_exact(2) {
        // RGB565, little-endian.
        let v = u16::from_le_bytes([px[0], px[1]]);
        let (r, g, b) = ((v >> 11) & 0x1F, (v >> 5) & 0x3F, v & 0x1F);
        rgb.extend_from_slice(&[(r << 3 | r >> 2) as u8, (g << 2 | g >> 4) as u8, (b << 3 | b >> 2) as u8]);
    }
    #[cfg(not(keyos))]
    for px in content.chunks_exact(4) {
        // The simulator's frames are RGBA.
        rgb.extend_from_slice(&px[..3]);
    }
    let preview = SharedPixelBuffer::clone_from_slice(&rgb, SIZE, SIZE);
    (RgbImage::from_raw(SIZE, SIZE, rgb).expect("frame is SIZE x SIZE"), preview)
}

#[cfg(test)]
mod tests {
    use image::Rgb;

    use super::*;

    fn frame_of(text: &str) -> RgbImage {
        let code = qrcode::QrCode::new(text.as_bytes()).unwrap();
        let modules = code.width() as u32;
        let colors = code.to_colors();
        let scale = SIZE / (modules + 8);
        let margin = (SIZE - modules * scale) / 2;
        RgbImage::from_fn(SIZE, SIZE, |x, y| {
            let inside = |v: u32| v >= margin && v < margin + modules * scale;
            let dark = inside(x) && inside(y) && {
                let (column, row) = ((x - margin) / scale, (y - margin) / scale);
                colors[(row * modules + column) as usize] == qrcode::Color::Dark
            };
            if dark { Rgb([0, 0, 0]) } else { Rgb([255, 255, 255]) }
        })
    }

    #[test]
    fn bench_runs() { println!("host bench: {}", bench()); }

    #[test]
    fn reads_qr_codes_at_camera_size() {
        // A short key, and a PSBT as long as the signing rounds produce.
        for length in [120, 900] {
            let text = "cHNidP8B".repeat(length / 8);
            assert_eq!(decode_qr(&frame_of(&text)).as_deref(), Some(text.as_str()));
        }
        assert_eq!(decode_qr(&RgbImage::new(SIZE, SIZE)), None);
    }
}
