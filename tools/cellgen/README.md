# cellgen: synthetic Penlock cells

Training and test data for a smaller cell model, made without anyone's real handwriting photos. Random
symbols are written into blank share strips in synthetic hands, the strip is "photographed", and
penlock-scan's own code cuts the cells, so each 128×128 cell matches what the device's model sees and comes
with its true label.

| Part | What it does |
|---|---|
| `src/cellgen.rs` `cellgen_template` | Writes the blank strips `data/strip-{1,2,3}.png` and their box positions `strip-N.json` (checked against a filled render) |
| `generate.py` | Writes symbols into the strips: EMNIST capitals for A–Z, the worksheet's handwriting fonts (Caveat, Patrick Hand) for all 29, drawn strokes for `= # -`; each glyph is slanted, stretched, elastically wobbled, given a pen width and pressure. Then photographs the strip: desk, perspective, light gradient, shadow, blur, lower resolution, noise, JPEG |
| `src/cellgen.rs` `cellgen_eval` | Scans every photo with the shipped scanner, scores the shipped cell model against the labels, and saves each cut cell to `cells/` with `cells.tsv` (path, symbol; `.` for an empty box) |

## Run

The EMNIST archive comes from NIST, not this repository (about 560 MB; only the by_class files are kept,
because the letters split mixes capitals with lowercase):

```sh
mkdir -p tools/cellgen/data && cd tools/cellgen/data
curl -LO https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip
unzip gzip.zip 'gzip/emnist-byclass-*' && rm gzip.zip && cd -
```

Then, inside `foundation develop`, with `FOUNDATION_THEMES_RUST_DIR=$PWD/target/foundation/themes/rust`:

```sh
CELLGEN_DIR=$PWD/tools/cellgen/data cargo test --release --bin my-app cellgen_template
python3 -I tools/cellgen/generate.py --out tools/cellgen/data/sanity --strips 99   # numpy, Pillow, scipy
CELLGEN_DIR=$PWD/tools/cellgen/data/sanity cargo test --release --bin my-app cellgen_eval -- --nocapture
```

`--emnist test` (the default) takes letters from EMNIST's test writers, for evaluation; use `--emnist train`
for training data, so the two never share a writer.

## Train

How `models/cell-student.onnx` was made: four 400-strip training sets from EMNIST's training writers, their
cells cut by `cellgen_eval`, then `train.py` (PyTorch, CPU wheels) scored against the 99-strip test set above.

```sh
for s in 0 1 2 3; do python3 -I tools/cellgen/generate.py --out tools/cellgen/data/train-$s --strips 400 --seed $((100+s)) --emnist train; done
for s in 0 1 2 3; do CELLGEN_DIR=$PWD/tools/cellgen/data/train-$s cargo test --release --bin my-app cellgen_eval; done   # in foundation develop
python3 -m venv tools/cellgen/.venv && tools/cellgen/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
tools/cellgen/.venv/bin/pip install numpy pillow onnx onnxscript
tools/cellgen/.venv/bin/python -I tools/cellgen/train.py --train 'tools/cellgen/data/train-?' \
    --val tools/cellgen/data/sanity --out tools/cellgen/data/student.onnx
CELLGEN_MODEL=$PWD/tools/cellgen/data/student.onnx CELLGEN_SKIP_CELLS=1 \
    CELLGEN_DIR=$PWD/tools/cellgen/data/sanity cargo test --release --bin my-app cellgen_eval -- --nocapture
```

Training isn't bit-reproducible across machines; the committed model's SHA-256 is in `models/README.md`.

## Licences

Nothing generated is committed: `data/` is ignored. EMNIST (Cohen et al., 2017, from NIST Special Database
19) states no licence; cite it and acknowledge NIST, as Haller-1 does (`vendor/haller-1/NOTICE.md`). The
fonts are under the SIL Open Font License, as shipped by bitcoin-vision.

## Limits

Synthetic accuracy proves nothing on its own: a model trained here must still be scored on real
photographed strips written by hand.
