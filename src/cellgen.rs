//! Host-only bridge for the synthetic cell generator in tools/cellgen (see its README). The Python side
//! makes the photos; these tests supply the blank strips it writes on, and read its photos back through
//! penlock-scan's own locating and cell cutting, so every training cell is cut exactly as on the device.

use std::collections::BTreeMap;
use std::sync::Mutex;

use bitcoin_vision_forms::render::Font;
use image::GrayImage;
use penlock::word::WORD_LEN;
use penlock::Distribution;
use penlock_scan::cells::CellImage;
use penlock_scan::model::{CellReadings, Model, ModelError};
use penlock_scan::sheet::{cut_strip, front_png, Fill, Layout};
use penlock_scan::{ScanOptions, Scanner};

use crate::backup::{check_phrase, split, PhraseCheck};

const DPI: f64 = 220.0;

fn dir() -> Option<String> { std::env::var("CELLGEN_DIR").ok() }

/// Writes strip-N.png (a blank strip of share slot N) and strip-N.json (each box as [x, y, w, h] pixels,
/// row by row) for N = 1..3.
/// CELLGEN_DIR=tools/cellgen/data cargo test --release --bin my-app cellgen_template -- --nocapture
#[test]
fn cellgen_template() {
    let Some(dir) = dir() else { return };
    let PhraseCheck::Valid(words) =
        check_phrase("legal winner thank year wave sausage worth useful legal winner thank yellow")
    else {
        panic!()
    };
    let shares = split(&words).unwrap();
    let blank_page = front_png(None, DPI).unwrap();
    let ppm = DPI / 25.4;
    for share in &shares {
        let n = usize::from(share.index().number());
        let blank = image::DynamicImage::ImageRgb8(cut_strip(&blank_page, DPI, n)).into_luma8();
        let fill = Fill::new(None, &[share], Font::PatrickHand).unwrap();
        let filled = image::DynamicImage::ImageRgb8(cut_strip(&front_png(Some(&fill), DPI).unwrap(), DPI, n)).into_luma8();
        let mut boxes = Vec::new();
        for row in 0..12 {
            for pos in 0..WORD_LEN {
                let r = Layout::Aided.cell_rect(row, pos);
                let b = [r.x * ppm, r.y * ppm, r.w * ppm, r.h * ppm];
                // The mapping check: the filled strip has a written symbol inside every box, the blank none.
                assert!(ink_difference(&blank, &filled, b) > 0.0, "slot {n} row {row} box {pos}: no symbol at {b:?}");
                boxes.push(b);
            }
        }
        blank.save(format!("{dir}/strip-{n}.png")).unwrap();
        let json = serde_json::json!({ "px_per_mm": ppm, "boxes": boxes });
        std::fs::write(format!("{dir}/strip-{n}.json"), json.to_string()).unwrap();
    }
}

/// Share of pixels inside `b` that differ by more than a quarter of full scale.
fn ink_difference(a: &GrayImage, b_img: &GrayImage, b: [f64; 4]) -> f64 {
    let (x0, y0, x1, y1) = (b[0] as u32, b[1] as u32, (b[0] + b[2]) as u32, (b[1] + b[3]) as u32);
    let mut n = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            n += (a.get_pixel(x, y).0[0].abs_diff(b_img.get_pixel(x, y).0[0]) > 64) as usize;
        }
    }
    n as f64 / ((x1 - x0) * (y1 - y0)) as f64
}

/// A model that keeps the cells it is shown and reads nothing.
struct Keep(Mutex<Vec<[CellImage; WORD_LEN]>>);

impl Model for Keep {
    fn read_cells(&self, cells: &[[CellImage; WORD_LEN]], _: &GrayImage) -> Result<CellReadings, ModelError> {
        *self.0.lock().unwrap() = cells.to_vec();
        Ok(CellReadings { cells: vec![[Distribution::uniform(); WORD_LEN]; cells.len()], unread: vec![] })
    }

    fn spec(&self) -> String { "keep".into() }
}

/// Reads every photo in CELLGEN_DIR/labels.tsv (file, then 72 symbols row by row, '.' for an empty box)
/// with the shipped cell model, prints its accuracy, and writes each cut cell to cells/ with cells.tsv.
/// CELLGEN_SKIP_CELLS=1 only grades.
#[test]
fn cellgen_eval() {
    let Some(dir) = dir() else { return };
    let labels = std::fs::read_to_string(format!("{dir}/labels.tsv")).unwrap();
    // CELLGEN_MODEL grades another cell model (an .onnx with the same contract) instead of the shipped one.
    let reader = match std::env::var("CELLGEN_MODEL") {
        Ok(path) => Scanner::new(penlock_scan::ModelBytes { cells: &std::fs::read(path).unwrap() }).unwrap(),
        Err(_) => Scanner::bundled().unwrap(),
    };
    let keep = std::sync::Arc::new(Keep(Mutex::new(Vec::new())));
    let cutter = Scanner::from_model(Box::new(Shared(keep.clone())));
    std::fs::create_dir_all(format!("{dir}/cells")).unwrap();
    let mut out = String::new();
    let (mut photos, mut missed, mut right, mut written, mut empty_found, mut empty) = (0, 0, 0, 0, 0, 0);
    let mut confusions: BTreeMap<(char, char), usize> = BTreeMap::new();
    for line in labels.lines() {
        let (file, want) = line.split_once('\t').unwrap();
        let want: Vec<char> = want.chars().collect();
        let photo = std::fs::read(format!("{dir}/{file}")).unwrap();
        photos += 1;
        let options = || ScanOptions::default();
        let read = reader.scan(&photo, options()).ok().and_then(|r| r.shares.into_iter().next());
        let (Some(read), Ok(_)) = (read, cutter.scan(&photo, options())) else {
            missed += 1;
            continue;
        };
        let got = read.symbols();
        let cells = keep.0.lock().unwrap().clone();
        let stem = file.trim_end_matches(".png").replace('/', "_");
        for (row, (got_row, cell_row)) in got.iter().zip(&cells).enumerate() {
            for pos in 0..WORD_LEN {
                let label = want[row * WORD_LEN + pos];
                let unread = read.unread.contains(&(row, pos));
                if label == '.' {
                    empty += 1;
                    empty_found += unread as usize;
                } else {
                    written += 1;
                    let g = if unread { '.' } else { got_row[pos].to_char() };
                    if g == label {
                        right += 1;
                    } else {
                        *confusions.entry((label, g)).or_default() += 1;
                    }
                }
                if std::env::var("CELLGEN_SKIP_CELLS").is_err() {
                    let path = format!("cells/{stem}-{row:02}{pos}.png");
                    cell_row[pos].pixels.save(format!("{dir}/{path}")).unwrap();
                    out += &format!("{path}\t{label}\n");
                }
            }
        }
    }
    if std::env::var("CELLGEN_SKIP_CELLS").is_err() {
        std::fs::write(format!("{dir}/cells.tsv"), out).unwrap();
    }
    let mut worst: Vec<_> = confusions.into_iter().collect();
    worst.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    println!(
        "cellgen: {photos} photos, {missed} strips not found; written cells {right}/{written} right ({:.1}%), \
         empty boxes seen as empty {empty_found}/{empty}; top confusions (wanted, read): {:?}",
        100.0 * right as f64 / written.max(1) as f64,
        &worst[..worst.len().min(12)]
    );
}

struct Shared(std::sync::Arc<Keep>);

impl Model for Shared {
    fn read_cells(&self, cells: &[[CellImage; WORD_LEN]], r: &GrayImage) -> Result<CellReadings, ModelError> {
        self.0.read_cells(cells, r)
    }

    fn spec(&self) -> String { self.0.spec() }
}
