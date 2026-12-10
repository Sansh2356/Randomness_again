// Handwritten BIP39 phrases read with Haller-1 (vendor/haller-1): its word detector and capitals word reader,
// both computed in 16-bit integers by Haller's C core, and its dictionary decoder.
//
// The networks, their weights and the decoder are Haller's own, checked against its reference vectors (tests
// below). The page reading around them is a minimal port of the SeedSigner fork's engine
// (helpers/handwriting/detector.py and preprocess.py): words found, grouped in lines and columns, each read
// alone, then the BIP39 checksum. ponytail: no cards, line numbers, lowercase expert, re-reads or fingerprint;
// port them from detector.py and __init__.py if photos of real pages need them.

use std::collections::HashMap;
use std::ffi::c_void;

use image::GrayImage;

const CAPITALS: &[u8] = include_bytes!("../vendor/haller-1/haller-1-capitals.npz");
const DETECTOR: &[u8] = include_bytes!("../vendor/haller-1/haller-1-detector.npz");

const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
const CLASSES: usize = 37;
const INPUT_HEIGHT: usize = 32;
const MAX_INPUT_WIDTH: usize = 256;
const WORKING_HEIGHT: u32 = 64;
const DET_W: usize = 288;
const DET_H: usize = 384;
const DET_OUTPUTS: usize = 11;
const WORD_MAP: usize = 0;
const HEIGHT_MAP: usize = 7;
const HEIGHT_SCALE: f32 = 8.0;
const BEAM: f32 = 30.0;
// detector.py constants.
const MIN_KERNEL_PIXELS: usize = 2;
const COLUMN_GAP: f32 = 1.5;
const SAME_LINE: f32 = 0.55;
const SAME_WORD: f32 = 0.3;
const CROP_MARGINS: (f32, f32, f32) = (0.6, 0.85, 0.75); // CROP_VARIANTS[0]
const WORD_LAYERS: [&str; 6] = ["b1", "b2", "b3", "b4", "t1", "t2"];
const DET_LAYERS: [&str; 12] = ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "d4", "d3", "d2", "d1"];

#[repr(C)]
struct HwNetwork {
    c1: i32,
    c2: i32,
    c3: i32,
    hidden: i32,
    w: [*const i16; 6],
    b: [*const i32; 6],
    m: [*const i32; 6],
    wo: *const i16,
    so: *const f32,
    bo: *const f32,
}

#[repr(C)]
struct HwTrie {
    nodes: i32,
    words: i32,
    parent: *const i32,
    letter: *const i16,
    word_end: *const i32,
}

#[repr(C)]
struct HwDetector {
    channels: [i32; 12],
    w: [*const i16; 12],
    b: [*const i32; 12],
    m: [*const i32; 12],
    wo: *const i16,
    so: *const f32,
    bo: *const f32,
}

extern "C" {
    fn hw_network_work_size(net: *const HwNetwork, width: i32) -> usize;
    fn hw_network_logits(net: *const HwNetwork, img: *const u8, width: i32, work: *mut c_void, out: *mut f32) -> i32;
    fn hw_log_softmax(z: *mut f32, frames: i32);
    fn hw_decoder_work_size(trie: *const HwTrie) -> usize;
    fn hw_word_scores(trie: *const HwTrie, lp: *const f32, frames: i32, beam: f32, work: *mut c_void, out: *mut f32);
    fn hw_detector_work_size(net: *const HwDetector) -> usize;
    fn hw_detector_maps(net: *const HwDetector, img: *const u8, work: *mut c_void, out: *mut f32);
    fn hw_components(mask: *const u8, h: i32, w: i32, labels: *mut i32, work: *mut i32) -> i32;
}

/// An array of a .npz file, copied out so it is aligned for the C core. int16 arrays are held in u32 words:
/// the C core reads them as 4-byte pairs, built without -mno-unaligned-access (build.rs).
enum Array {
    I16(Vec<u32>, usize),
    I32(Vec<i32>),
    F32(Vec<f32>),
}

/// Arrays of an uncompressed .npz (numpy's zip64 local headers, .npy format 1.0, little-endian, C order).
fn npz(bytes: &[u8]) -> Result<HashMap<String, Array>, String> {
    let u16_at = |p: usize| u16::from_le_bytes([bytes[p], bytes[p + 1]]) as usize;
    let u32_at = |p: usize| u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
    let mut arrays = HashMap::new();
    let mut at = 0;
    while at + 30 <= bytes.len() && u32_at(at) == 0x0403_4b50 {
        if u16_at(at + 8) != 0 {
            return Err("compressed .npz".into());
        }
        let (name_len, extra_len) = (u16_at(at + 26), u16_at(at + 28));
        let name = std::str::from_utf8(&bytes[at + 30..at + 30 + name_len]).map_err(|_| "npz name")?;
        let mut size = u32_at(at + 18);
        if size == 0xFFFF_FFFF {
            // zip64 extra field: id 1, then the uncompressed and compressed sizes.
            let extra = at + 30 + name_len;
            size = u32_at(extra + 12);
        }
        let data = &bytes[at + 30 + name_len + extra_len..][..size];
        if &data[..8] != b"\x93NUMPY\x01\x00" {
            return Err(format!("{name}: not .npy 1.0"));
        }
        let header_len = u16::from_le_bytes([data[8], data[9]]) as usize;
        let header = std::str::from_utf8(&data[10..10 + header_len]).map_err(|_| "npy header")?;
        if header.contains("'fortran_order': True") {
            return Err(format!("{name}: Fortran order"));
        }
        let body = &data[10 + header_len..];
        let array = if header.contains("'<i2'") {
            let mut words = vec![0u32; body.len().div_ceil(4)];
            for (i, c) in body.chunks_exact(2).enumerate() {
                words[i / 2] |= (u16::from_le_bytes([c[0], c[1]]) as u32) << (16 * (i % 2));
            }
            Array::I16(words, body.len() / 2)
        } else if header.contains("'<i4'") {
            Array::I32(body.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
        } else if header.contains("'<f4'") {
            Array::F32(body.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        } else {
            return Err(format!("{name}: unexpected type in {header}"));
        };
        arrays.insert(name.trim_end_matches(".npy").to_string(), array);
        at += 30 + name_len + extra_len + size;
    }
    Ok(arrays)
}

/// Weights of one network, and the C structure pointing into them.
struct Weights<T> {
    _arrays: HashMap<String, Array>,
    net: T,
}

fn i16s<'a>(a: &'a HashMap<String, Array>, name: &str) -> Result<&'a [i16], String> {
    match a.get(name) {
        // Little-endian target: the low half of each word is the earlier int16.
        Some(Array::I16(words, len)) => Ok(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<i16>(), *len) }),
        _ => Err(format!("{name}: missing or not int16")),
    }
}
fn i32s<'a>(a: &'a HashMap<String, Array>, name: &str) -> Result<&'a [i32], String> {
    match a.get(name) {
        Some(Array::I32(v)) => Ok(v),
        _ => Err(format!("{name}: missing or not int32")),
    }
}
fn f32s<'a>(a: &'a HashMap<String, Array>, name: &str) -> Result<&'a [f32], String> {
    match a.get(name) {
        Some(Array::F32(v)) => Ok(v),
        _ => Err(format!("{name}: missing or not float32")),
    }
}

fn word_network(bytes: &[u8]) -> Result<Weights<HwNetwork>, String> {
    let a = npz(bytes)?;
    let count = |n: &str| i32s(&a, n).map(|v| v.len() as i32);
    let mut net = HwNetwork {
        c1: count("b1.bias")?,
        c2: count("b2.bias")?,
        c3: count("b3.bias")?,
        hidden: count("t1.bias")?,
        w: [std::ptr::null(); 6],
        b: [std::ptr::null(); 6],
        m: [std::ptr::null(); 6],
        wo: i16s(&a, "out.weight")?.as_ptr(),
        so: f32s(&a, "out.scale")?.as_ptr(),
        bo: f32s(&a, "out.bias")?.as_ptr(),
    };
    // Sizes as native/__init__.py checks them: the C core trusts them.
    let (c1, c2, c3, hidden) = (net.c1 as usize, net.c2 as usize, net.c3 as usize, net.hidden as usize);
    let shapes = [(c1, 9, 1), (c2, 9, c1), (c3, 9, c2), (c3, 9, c3), (hidden, 3, 2 * c3), (hidden, 3, hidden)];
    if [c1, c2, c3, hidden].iter().any(|&c| c == 0 || c % 2 != 0) || i16s(&a, "out.weight")?.len() != CLASSES * hidden {
        return Err("word network: unexpected shapes".into());
    }
    for (i, (layer, (outputs, taps, inputs))) in WORD_LAYERS.iter().zip(shapes).enumerate() {
        let (w, b, m) = (i16s(&a, &format!("{layer}.weight"))?, i32s(&a, &format!("{layer}.bias"))?, i32s(&a, &format!("{layer}.mul"))?);
        if w.len() != outputs * taps * inputs || b.len() != outputs || m.len() != outputs {
            return Err(format!("word network: {layer} has unexpected shapes"));
        }
        (net.w[i], net.b[i], net.m[i]) = (w.as_ptr(), b.as_ptr(), m.as_ptr());
    }
    if f32s(&a, "out.scale")?.len() != CLASSES || f32s(&a, "out.bias")?.len() != CLASSES {
        return Err("word network: output layer has unexpected shapes".into());
    }
    Ok(Weights { _arrays: a, net })
}

fn detector_network(bytes: &[u8]) -> Result<Weights<HwDetector>, String> {
    let a = npz(bytes)?;
    let mut c = [0usize; 12];
    for (i, layer) in DET_LAYERS.iter().enumerate() {
        c[i] = i32s(&a, &format!("{layer}.bias"))?.len();
    }
    if c.iter().any(|&c| c == 0 || c % 4 != 0) {
        return Err("detector: channels not multiples of 4".into());
    }
    // e1..e8 take the previous layer; d4..d1 an encoder layer concatenated with the upsampled previous one.
    let inputs = [1, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[5] + c[7], c[2] + c[8], c[1] + c[9], c[0] + c[10]];
    let mut net = HwDetector {
        channels: c.map(|c| c as i32),
        w: [std::ptr::null(); 12],
        b: [std::ptr::null(); 12],
        m: [std::ptr::null(); 12],
        wo: i16s(&a, "head.weight")?.as_ptr(),
        so: f32s(&a, "head.scale")?.as_ptr(),
        bo: f32s(&a, "head.bias")?.as_ptr(),
    };
    for (i, layer) in DET_LAYERS.iter().enumerate() {
        let (w, b, m) = (i16s(&a, &format!("{layer}.weight"))?, i32s(&a, &format!("{layer}.bias"))?, i32s(&a, &format!("{layer}.mul"))?);
        if w.len() != c[i] * 9 * inputs[i] || m.len() != c[i] {
            return Err(format!("detector: {layer} has unexpected shapes"));
        }
        (net.w[i], net.b[i], net.m[i]) = (w.as_ptr(), b.as_ptr(), m.as_ptr());
    }
    if i16s(&a, "head.weight")?.len() != DET_OUTPUTS * 9 * c[11]
        || f32s(&a, "head.scale")?.len() != DET_OUTPUTS
        || f32s(&a, "head.bias")?.len() != DET_OUTPUTS
    {
        return Err("detector: head has unexpected shapes".into());
    }
    Ok(Weights { _arrays: a, net })
}

/// Prefix tree of the BIP39 English words, as native.trie builds it (prefixes by length, then alphabetically).
struct Trie {
    parent: Vec<i32>,
    letter: Vec<i16>,
    word_end: Vec<i32>,
    words: &'static [&'static str; 2048],
}

impl Trie {
    fn bip39() -> Self {
        let words = bip39::Language::English.word_list();
        let mut prefixes: Vec<&str> = words.iter().flat_map(|w| (1..=w.len()).map(move |i| &w[..i])).collect();
        prefixes.sort_by(|a, b| (a.len(), a).cmp(&(b.len(), b)));
        prefixes.dedup();
        let mut index: HashMap<&str, i32> = HashMap::from([("", 0)]);
        let (mut parent, mut letter) = (vec![0], vec![0i16]);
        for p in prefixes {
            index.insert(p, parent.len() as i32);
            parent.push(index[&p[..p.len() - 1]]);
            letter.push(ALPHABET.iter().position(|&c| c == p.as_bytes()[p.len() - 1]).unwrap() as i16 + 1);
        }
        let word_end = words.iter().map(|w| index[w]).collect();
        Self { parent, letter, word_end, words }
    }

    fn raw(&self) -> HwTrie {
        HwTrie {
            nodes: self.parent.len() as i32,
            words: self.word_end.len() as i32,
            parent: self.parent.as_ptr(),
            letter: self.letter.as_ptr(),
            word_end: self.word_end.as_ptr(),
        }
    }
}

/// A 4-byte aligned work buffer of at least `bytes`.
fn work(bytes: usize) -> Vec<u32> { vec![0; bytes.div_ceil(4)] }

pub struct Haller {
    detector: Weights<HwDetector>,
    reader: Weights<HwNetwork>,
    trie: Trie,
}

/// One word read: the best BIP39 word and its log-likelihood lead over the second.
#[derive(Debug, Clone)]
pub struct Word {
    pub word: &'static str,
    pub margin: f32,
}

impl Haller {
    pub fn new() -> Result<Self, String> {
        Ok(Self { detector: detector_network(DETECTOR)?, reader: word_network(CAPITALS)?, trie: Trie::bip39() })
    }

    /// The detector's output maps (DET_OUTPUTS x DET_H/2 x DET_W/2) of a DET_H x DET_W grayscale image.
    fn maps(&self, image: &[u8]) -> Vec<f32> {
        assert_eq!(image.len(), DET_W * DET_H);
        let net = &self.detector.net;
        let mut w = work(unsafe { hw_detector_work_size(net) });
        let mut out = vec![0f32; DET_OUTPUTS * (DET_H / 2) * (DET_W / 2)];
        unsafe { hw_detector_maps(net, image.as_ptr(), w.as_mut_ptr().cast(), out.as_mut_ptr()) };
        out
    }

    /// Network logits (CLASSES x frames, class-major) of an ink map (INPUT_HEIGHT x width).
    fn logits(&self, ink: &[u8], width: usize) -> Vec<f32> {
        assert!(ink.len() == INPUT_HEIGHT * width && (1..=MAX_INPUT_WIDTH).contains(&width));
        let net = &self.reader.net;
        let mut w = work(unsafe { hw_network_work_size(net, width as i32) });
        let mut out = vec![0f32; CLASSES * (width / 4).max(1)];
        let frames = unsafe { hw_network_logits(net, ink.as_ptr(), width as i32, w.as_mut_ptr().cast(), out.as_mut_ptr()) };
        out.truncate(CLASSES * frames as usize);
        out
    }

    /// Log-likelihood of each of the 2048 BIP39 words for these logits.
    fn scores(&self, mut logits: Vec<f32>) -> Vec<f32> {
        let frames = (logits.len() / CLASSES) as i32;
        let trie = self.trie.raw();
        let mut w = work(unsafe { hw_decoder_work_size(&trie) });
        let mut out = vec![0f32; 2048];
        unsafe {
            hw_log_softmax(logits.as_mut_ptr(), frames);
            hw_word_scores(&trie, logits.as_ptr(), frames, BEAM, w.as_mut_ptr().cast(), out.as_mut_ptr());
        }
        out
    }

    #[cfg(test)]
    fn read_ink(&self, ink: &[u8], width: usize) -> Word { self.best(self.scores(self.logits(ink, width))) }

    fn best(&self, scores: Vec<f32>) -> Word {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        Word { word: self.trie.words[order[0]], margin: scores[order[0]] - scores[order[1]] }
    }

    /// The words written on an upright grayscale photo, in reading order: columns left to right, lines top to
    /// bottom. Also returns where the time went, for the device log.
    pub fn read(&self, photo: &GrayImage) -> (Vec<Word>, String) {
        // ponytail: stage timings for the device log; drop once the Prime's speed is understood.
        let t = std::time::Instant::now();
        let (input, s, ox, oy) = reduce_photo(photo);
        let t_reduce = t.elapsed();
        let maps = self.maps(&input);
        let t_detector = t.elapsed() - t_reduce;
        let fill = median(photo.as_raw());
        let to_photo = |(u, v): (f32, f32)| ((2.0 * u - ox) / s, (2.0 * v - oy) / s);
        let lines = group_lines(boxes(&maps));
        let t_boxes = t.elapsed() - t_reduce - t_detector;
        let (mut t_crop, mut t_net, mut t_decode) = <(std::time::Duration, std::time::Duration, std::time::Duration)>::default();
        let mut words = Vec::new();
        for column in lines {
            for line in column {
                let c = std::time::Instant::now();
                let quad = line.quad(CROP_MARGINS).map(to_photo);
                let crop = rectified_crop(photo, quad, fill);
                let found = locate_word(&crop);
                t_crop += c.elapsed();
                if let Some((ink, width)) = found {
                    let w = std::time::Instant::now();
                    let logits = self.logits(&ink, width);
                    t_net += w.elapsed();
                    let w = std::time::Instant::now();
                    words.push(self.best(self.scores(logits)));
                    t_decode += w.elapsed();
                }
            }
        }
        let stages = format!(
            "{}x{}: reduce {:.2}, detector {:.2}, boxes {:.2}, crops {:.2}, word nets {:.2}, decoder {:.2}",
            photo.width(),
            photo.height(),
            t_reduce.as_secs_f32(),
            t_detector.as_secs_f32(),
            t_boxes.as_secs_f32(),
            t_crop.as_secs_f32(),
            t_net.as_secs_f32(),
            t_decode.as_secs_f32()
        );
        (words, stages)
    }
}

fn median(pixels: &[u8]) -> u8 {
    let mut histogram = [0usize; 256];
    pixels.iter().for_each(|&p| histogram[p as usize] += 1);
    let (mut seen, half) = (0, pixels.len().div_ceil(2));
    (0..=255u8).find(|&v| {
        seen += histogram[v as usize];
        seen >= half
    }).unwrap_or(128)
}

/// detector.reduce_photo: the photo fitted into the detector input, aspect kept, padded with its median gray.
/// Returns the image, the scale from the photo, and the offset of the photo in the input.
fn reduce_photo(photo: &GrayImage) -> (Vec<u8>, f32, f32, f32) {
    let s = (DET_W as f32 / photo.width() as f32).min(DET_H as f32 / photo.height() as f32);
    let (w, h) = (((photo.width() as f32 * s).round() as u32).max(1), ((photo.height() as f32 * s).round() as u32).max(1));
    // ponytail: Triangle filter, close to PIL's BOX on a reduction; match it exactly if detection suffers.
    let small = image::imageops::resize(photo, w, h, image::imageops::FilterType::Triangle);
    let mut canvas = GrayImage::from_pixel(DET_W as u32, DET_H as u32, image::Luma([median(small.as_raw())]));
    let (ox, oy) = ((DET_W as u32 - w) / 2, (DET_H as u32 - h) / 2);
    image::imageops::replace(&mut canvas, &small, ox as i64, oy as i64);
    (canvas.into_raw(), s, ox as f32, oy as f32)
}

/// A word box in output pixels (detector.Box): along the text direction (ux, uy) from a0 to a1, centered at c
/// across it, of height h.
#[derive(Clone, Debug)]
struct Box {
    ux: f32,
    uy: f32,
    a0: f32,
    a1: f32,
    c: f32,
    h: f32,
    pixels: usize,
}

impl Box {
    fn middle(&self) -> f32 { (self.a0 + self.a1) / 2.0 }

    fn point(&self, a: f32, b: f32) -> (f32, f32) { (a * self.ux - b * self.uy, a * self.uy + b * self.ux) }

    /// Corners clockwise from the top left, with margins in box heights (horizontal, top, bottom).
    fn quad(&self, (mx, mt, mb): (f32, f32, f32)) -> [(f32, f32); 4] {
        let (a0, a1, b0, b1) = (self.a0 - mx * self.h, self.a1 + mx * self.h, self.c - mt * self.h, self.c + mb * self.h);
        [self.point(a0, b0), self.point(a1, b0), self.point(a1, b1), self.point(a0, b1)]
    }

    fn merge(&mut self, other: &Box) {
        (self.a0, self.a1) = (self.a0.min(other.a0), self.a1.max(other.a1));
        let n = (self.pixels + other.pixels) as f32;
        self.c = (self.c * self.pixels as f32 + other.c * other.pixels as f32) / n;
        self.h = self.h.max(other.h);
        self.pixels += other.pixels;
    }
}

/// (y, x) pixels of the 8-connected components of a mask, in raster order of their first pixel.
fn components(mask: &[u8], h: usize, w: usize) -> Vec<Vec<(usize, usize)>> {
    let mut labels = vec![0i32; h * w];
    let mut scratch = vec![0i32; h * w];
    let n = unsafe { hw_components(mask.as_ptr(), h as i32, w as i32, labels.as_mut_ptr(), scratch.as_mut_ptr()) };
    let mut out = vec![Vec::new(); n as usize];
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 {
            out[l as usize - 1].push((i / w, i % w));
        }
    }
    out
}

/// detector.principal_angle: angle of the main axis of the pixels, and its elongation.
fn principal_angle(pixels: &[(usize, usize)]) -> (f32, f32) {
    let n = pixels.len() as f64;
    let (mx, my) = pixels.iter().fold((0.0, 0.0), |(x, y), &(py, px)| (x + px as f64, y + py as f64));
    let (mx, my) = (mx / n, my / n);
    let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
    for &(py, px) in pixels {
        let (dx, dy) = (px as f64 - mx, py as f64 - my);
        (cxx, cyy, cxy) = (cxx + dx * dx, cyy + dy * dy, cxy + dx * dy);
    }
    let (cxx, cyy, cxy) = (cxx / n, cyy / n, cxy / n);
    let angle = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let (trace, det) = (cxx + cyy, cxx * cyy - cxy * cxy);
    let d = (trace * trace / 4.0 - det).max(0.0).sqrt();
    (angle as f32, ((trace / 2.0 + d) / (trace / 2.0 - d).max(0.05)) as f32)
}

/// Word boxes of the detector maps (detector.Detection: word kernels, text_angle, Box).
fn boxes(maps: &[f32]) -> Vec<Box> {
    let (h, w) = (DET_H / 2, DET_W / 2);
    let map = |k: usize| &maps[k * h * w..(k + 1) * h * w];
    let mask: Vec<u8> = map(WORD_MAP).iter().map(|&z| (z > 0.0) as u8).collect();
    let kernels: Vec<_> = components(&mask, h, w).into_iter().filter(|p| p.len() >= MIN_KERNEL_PIXELS).collect();
    // text_angle: mean axis of the elongated kernels, weighted by size.
    let (mut c, mut s) = (0f32, 0f32);
    for p in kernels.iter().filter(|p| p.len() >= 6) {
        let (a, elongation) = principal_angle(p);
        if elongation > 6.0 {
            c += (2.0 * a).cos() * p.len() as f32;
            s += (2.0 * a).sin() * p.len() as f32;
        }
    }
    let angle = if c == 0.0 && s == 0.0 { 0.0 } else { 0.5 * s.atan2(c) };
    let (ux, uy) = (angle.cos(), angle.sin());
    let height = map(HEIGHT_MAP);
    kernels
        .iter()
        .map(|p| {
            let mut heights: Vec<f32> = p.iter().map(|&(y, x)| height[y * w + x]).collect();
            heights.sort_by(f32::total_cmp);
            let n = heights.len();
            let median = if n % 2 == 1 { heights[n / 2] } else { (heights[n / 2 - 1] + heights[n / 2]) / 2.0 };
            let bh = (median * HEIGHT_SCALE).max(1.0);
            let (mut lo, mut hi, mut across) = (f32::MAX, f32::MIN, 0f32);
            for &(y, x) in p {
                let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                let along = x * ux + y * uy;
                (lo, hi) = (lo.min(along), hi.max(along));
                across += -x * uy + y * ux;
            }
            Box { ux, uy, a0: lo - 0.5 - 0.25 * bh, a1: hi + 0.5 + 0.25 * bh, c: across / n as f32, h: bh, pixels: n }
        })
        .collect()
}

/// detector.stacked: boxes overlapping along the text by more than a third of the shorter one.
fn stacked(a: &Box, b: &Box) -> bool { a.a1.min(b.a1) - a.a0.max(b.a0) > 0.33 * (a.a1 - a.a0).min(b.a1 - b.a0) }

/// detector.group_lines: columns of lines, lines top to bottom.
fn group_lines(boxes: Vec<Box>) -> Vec<Vec<Box>> {
    if boxes.is_empty() {
        return Vec::new();
    }
    let mut heights: Vec<f32> = boxes.iter().map(|b| b.h).collect();
    heights.sort_by(f32::total_cmp);
    let n = heights.len();
    let h = if n % 2 == 1 { heights[n / 2] } else { (heights[n / 2 - 1] + heights[n / 2]) / 2.0 };
    let mut spans: Vec<(f32, f32)> = boxes.iter().map(|b| (b.a0, b.a1)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut columns = Vec::new();
    let (mut s0, mut s1) = spans[0];
    for &(a0, a1) in &spans[1..] {
        if a0 - s1 > COLUMN_GAP * h {
            columns.push((s0, s1));
            (s0, s1) = (a0, a1);
        } else {
            s1 = s1.max(a1);
        }
    }
    columns.push((s0, s1));
    columns
        .into_iter()
        .map(|(c0, c1)| {
            let mut members: Vec<&Box> = boxes.iter().filter(|b| c0 <= b.middle() && b.middle() <= c1).collect();
            members.sort_by(|a, b| a.c.total_cmp(&b.c));
            let mut lines: Vec<Box> = Vec::new();
            for b in members {
                if let Some(last) = lines.last_mut() {
                    let gap = (b.c - last.c).abs();
                    let m = h.max(b.h);
                    if gap < SAME_WORD * m || (gap < SAME_LINE * m && !stacked(last, b)) {
                        last.merge(b);
                        continue;
                    }
                }
                lines.push(b.clone());
            }
            lines
        })
        .collect()
}

/// detector.rectified_crop for a box quad (a rotated rectangle): cut out and straightened, bilinear, `fill`
/// outside the photo.
fn rectified_crop(photo: &GrayImage, q: [(f32, f32); 4], fill: u8) -> GrayImage {
    let dist = |a: (f32, f32), b: (f32, f32)| (b.0 - a.0).hypot(b.1 - a.1);
    let w = (((dist(q[0], q[1]) + dist(q[3], q[2])) / 2.0).round() as u32).max(4);
    let h = (((dist(q[0], q[3]) + dist(q[1], q[2])) / 2.0).round() as u32).max(4);
    let (pw, ph) = (photo.width() as i64, photo.height() as i64);
    let get = |x: i64, y: i64| if x < 0 || y < 0 || x >= pw || y >= ph { fill as f32 } else { photo.get_pixel(x as u32, y as u32).0[0] as f32 };
    GrayImage::from_fn(w, h, |i, j| {
        let (u, v) = ((i as f32 + 0.5) / w as f32, (j as f32 + 0.5) / h as f32);
        let x = q[0].0 + u * (q[1].0 - q[0].0) + v * (q[3].0 - q[0].0) - 0.5;
        let y = q[0].1 + u * (q[1].1 - q[0].1) + v * (q[3].1 - q[0].1) - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = get(x0, y0) * (1.0 - fx) + get(x0 + 1, y0) * fx;
        let bottom = get(x0, y0 + 1) * (1.0 - fx) + get(x0 + 1, y0 + 1) * fx;
        image::Luma([(top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8])
    })
}

/// preprocess.box_mean: mean over a (2r+1)² window, edges replicated.
fn box_mean(a: &[f32], h: usize, w: usize, r: usize) -> Vec<f32> {
    // Integral image of the padded array, as numpy computes it.
    let (ph, pw) = (h + 2 * (r + 1), w + 2 * (r + 1));
    let mut s = vec![0f64; ph * pw];
    for y in 0..ph {
        let sy = (y as i64 - r as i64 - 1).clamp(0, h as i64 - 1) as usize;
        let mut row = 0f64;
        for x in 0..pw {
            let sx = (x as i64 - r as i64 - 1).clamp(0, w as i64 - 1) as usize;
            row += a[sy * w + sx] as f64;
            s[y * pw + x] = row + if y > 0 { s[(y - 1) * pw + x] } else { 0.0 };
        }
    }
    let k = 2 * r + 1;
    let mut out = vec![0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let total = s[(y + k) * pw + x + k] - s[y * pw + x + k] - s[(y + k) * pw + x] + s[y * pw + x];
            out[y * w + x] = (total / (k * k) as f64) as f32;
        }
    }
    out
}

/// numpy.percentile, linear interpolation.
fn percentile(values: &[f32], q: f32) -> f32 {
    let mut v = values.to_vec();
    v.sort_by(f32::total_cmp);
    let pos = q / 100.0 * (v.len() - 1) as f32;
    let (i, f) = (pos.floor() as usize, pos - pos.floor());
    if i + 1 < v.len() { v[i] + (v[i + 1] - v[i]) * f } else { v[i] }
}

/// preprocess.text_rows: rows of the main line of text.
fn text_rows(mask: &[bool], h: usize, w: usize) -> Option<(usize, usize)> {
    let profile: Vec<usize> = (0..h).map(|y| mask[y * w..(y + 1) * w].iter().filter(|&&m| m).count()).collect();
    let max = *profile.iter().max()?;
    if max == 0 {
        return None;
    }
    let limit = 2f32.max(0.08 * max as f32);
    let mut blocks: Vec<[usize; 2]> = Vec::new();
    let mut start = None;
    for y in 0..=h {
        let on = y < h && profile[y] as f32 > limit;
        match (on, start) {
            (true, None) => start = Some(y),
            (false, Some(s)) => {
                match blocks.last_mut() {
                    Some(last) if s - last[1] <= 2 => last[1] = y,
                    _ => blocks.push([s, y]),
                }
                start = None;
            }
            _ => {}
        }
    }
    // max() keeps the last of equal maxima, as Python's max keeps the first: reverse to match.
    let [mut y0, mut y1] = *blocks.iter().rev().max_by_key(|b| profile[b[0]..b[1]].iter().sum::<usize>())?;
    while y0 > 0 && profile[y0 - 1] > 0 {
        y0 -= 1;
    }
    while y1 < h && profile[y1] > 0 {
        y1 += 1;
    }
    Some((y0, y1))
}

/// preprocess.locate_word: the ink map (INPUT_HEIGHT x width) of the word written on a line crop, and its width.
fn locate_word(line: &GrayImage) -> Option<(Vec<u8>, usize)> {
    // PIL's reduce: mean of factor x factor blocks, partial blocks at the edges.
    let line = if line.height() > WORKING_HEIGHT {
        let f = line.height().div_ceil(WORKING_HEIGHT);
        GrayImage::from_fn(line.width().div_ceil(f), line.height().div_ceil(f), |x, y| {
            let (mut sum, mut n) = (0u32, 0u32);
            for yy in y * f..((y + 1) * f).min(line.height()) {
                for xx in x * f..((x + 1) * f).min(line.width()) {
                    sum += line.get_pixel(xx, yy).0[0] as u32;
                    n += 1;
                }
            }
            image::Luma([((sum as f32) / n as f32).round() as u8])
        })
    } else {
        line.clone()
    };
    let (w, h) = (line.width() as usize, line.height() as usize);
    let a: Vec<f32> = line.as_raw().iter().map(|&p| p as f32).collect();

    // Ink relative to the local paper brightness.
    let background = box_mean(&a, h, w, 4.max(h / 4));
    let ink: Vec<f32> = a.iter().zip(&background).map(|(&p, &b)| ((b - p) / (0.5 * b).max(1.0)).clamp(0.0, 1.0)).collect();
    let strongest = percentile(&ink, 99.5);
    if strongest < 0.08 {
        return None;
    }
    let threshold = 0.06f32.max(0.35 * strongest);
    let mut mask: Vec<bool> = ink.iter().map(|&v| v > threshold).collect();

    // Ruled and printed lines: long horizontal runs of a permissive mask, removed with one pixel of margin.
    let faint: Vec<bool> = ink.iter().map(|&v| v > 0.5 * threshold).collect();
    let min_run = 24.max(w / 4);
    let mut long = vec![false; h * w];
    for y in 0..h {
        let mut x = 0;
        while x < w {
            if !faint[y * w + x] {
                x += 1;
                continue;
            }
            let start = x;
            while x < w && faint[y * w + x] {
                x += 1;
            }
            if x - start >= min_run {
                long[y * w + start..y * w + x].iter_mut().for_each(|l| *l = true);
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let near = (y > 0 && long[(y - 1) * w + x]) || long[y * w + x] || (y + 1 < h && long[(y + 1) * w + x]);
            if near {
                mask[y * w + x] = false;
            }
        }
    }

    let (y0, y1) = text_rows(&mask, h, w)?;
    let height = y1 - y0;
    // preprocess.word_columns: inked columns in groups split by gaps wider than the line height; groups with
    // less than 3 % of the ink dropped.
    let per_column: Vec<usize> = (0..w).map(|x| (y0..y1).filter(|&y| mask[y * w + x]).count()).collect();
    let columns: Vec<usize> = (0..w).filter(|&x| per_column[x] > 0).collect();
    let total: usize = per_column.iter().sum();
    let mut kept: Vec<usize> = Vec::new();
    for group in columns.chunk_by(|a, b| b - a <= height) {
        if group.iter().map(|&x| per_column[x]).sum::<usize>() as f32 >= 0.03 * total as f32 {
            kept.extend(group);
        }
    }
    let (&first, &last) = (kept.first()?, kept.last()?);
    let (my, mx) = ((0.15 * height as f32) as usize, (0.2 * height as f32) as usize);
    let (y0, y1) = (y0.saturating_sub(my), h.min(y1 + my + 1));
    let (x0, x1) = (first.saturating_sub(mx), w.min(last + mx + 1));

    let word = GrayImage::from_fn((x1 - x0) as u32, (y1 - y0) as u32, |x, y| {
        let i = (y as usize + y0) * w + x as usize + x0;
        image::Luma([if mask[i] { (ink[i] * 255.0) as u8 } else { 0 }])
    });
    let width = ((word.width() as f32 * INPUT_HEIGHT as f32 / word.height() as f32).round() as usize).clamp(8, MAX_INPUT_WIDTH);
    let resized = image::imageops::resize(&word, width as u32, INPUT_HEIGHT as u32, image::imageops::FilterType::Triangle);
    Some((resized.into_raw(), width))
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use base64::Engine;
    use sha2::{Digest, Sha256};

    use super::*;

    fn vectors(name: &str) -> serde_json::Value {
        let path = format!("{}/vendor/haller-1/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    fn unpack(b64: &serde_json::Value) -> Vec<u8> {
        let packed = base64::engine::general_purpose::STANDARD.decode(b64.as_str().unwrap()).unwrap();
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(&packed[..]).read_to_end(&mut out).unwrap();
        out
    }

    fn sha(floats: &[f32]) -> String {
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn weights_are_the_published_haller_1() {
        let hex = |b: &[u8]| Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(CAPITALS), "2e9275f1acd0d347437e856160430e96a283ec484a48ab96a2ea1ca91531fe14");
        assert_eq!(hex(DETECTOR), "b33f6d02f1af87a4aff1cecc73368cc2230c2fa68d0eda977a112df437d501cc");
    }

    #[test]
    fn word_reader_reproduces_haller_vectors() {
        let haller = Haller::new().unwrap();
        let v = vectors("haller-1-capitals-vectors.json");
        assert_eq!(v["beam"].as_f64().unwrap() as f32, BEAM);
        let strips = v["strips"].as_array().unwrap();
        assert_eq!(strips.len(), 62);
        for strip in strips {
            let width = strip["width"].as_u64().unwrap() as usize;
            let ink = unpack(&strip["ink"]);
            let logits = haller.logits(&ink, width);
            assert_eq!(sha(&logits), strip["logits_sha256"], "{}", strip["label"]);
            let scores = haller.scores(logits);
            assert_eq!(sha(&scores), strip["scores_sha256"], "{}", strip["label"]);
            let words: Vec<&str> = strip["words"].as_array().unwrap().iter().map(|w| w.as_str().unwrap()).collect();
            assert_eq!(haller.read_ink(&ink, width).word, words[0], "{}", strip["label"]);
        }
    }

    #[test]
    fn detector_reproduces_haller_vectors() {
        let haller = Haller::new().unwrap();
        for image in vectors("haller-1-detector-vectors.json")["images"].as_array().unwrap() {
            assert_eq!(sha(&haller.maps(&unpack(&image["image"]))), image["maps_sha256"], "{}", image["label"]);
        }
    }

    #[test]
    fn reads_the_vector_page() {
        // The detector vectors' "page" image, read end to end. Prints what it reads: the vectors don't say
        // which words it holds.
        let haller = Haller::new().unwrap();
        let v = vectors("haller-1-detector-vectors.json");
        let page = v["images"].as_array().unwrap().iter().find(|i| i["label"] == "page").unwrap();
        let photo = GrayImage::from_raw(DET_W as u32, DET_H as u32, unpack(&page["image"])).unwrap();
        let (words, stages) = haller.read(&photo);
        println!("{words:?} ({stages})");
        assert!(!words.is_empty());
    }

    /// Reads your own photo on the host: HALLER_PHOTO=page.jpg cargo test --bin my-app reads_a_photo -- --nocapture
    #[test]
    fn reads_a_photo() {
        let Ok(path) = std::env::var("HALLER_PHOTO") else { return };
        let photo = image::open(&path).unwrap().into_luma8();
        let started = std::time::Instant::now();
        let (words, stages) = Haller::new().unwrap().read(&photo);
        let phrase: Vec<&str> = words.iter().map(|w| w.word).collect();
        let checksum = bip39::Mnemonic::parse_in_normalized(bip39::Language::English, &phrase.join(" ")).is_ok();
        println!("{} words in {:?} ({stages}), checksum {checksum}: {}", words.len(), started.elapsed(), phrase.join(" "));
        println!("margins: {:?}", words.iter().map(|w| w.margin.round()).collect::<Vec<_>>());
    }
}
