# Penlock's cell model

`cell-student.onnx` reads each box of a Penlock share strip. It replaces bitcoin-vision's
`cell-reference.onnx` behind the same contract: a 1×1×128×128 cell from penlock-scan, ink high in 0..1, in;
29 logits in symbol order (`=`, `#`, `A`…`Z`, `-`) out. penlock-scan loads it with `Scanner::new`
(`src/scan.rs`, `share_scanner`).

| | cell-reference.onnx | cell-student.onnx |
|---|---|---|
| Network | 5 conv blocks at 128×128 | 4×4 average pool, 4 conv blocks at 32×32, global pool, dense |
| Multiply-adds a cell | 203 M | 3.1 M |
| Parameters | 392 K | 62 K |
| Synthetic test strips (99, unseen EMNIST writers): cells right | 94.6% | 96.6% |

Trained by `tools/cellgen/train.py` on 111 K synthetic cells from `tools/cellgen/generate.py`; see
`tools/cellgen/README.md` to rebuild it. SHA-256 `9ba584957dfd943a8124734ec0a50e86e5a49274608f00cfbb54a025827a59ca`.

Not yet measured on real handwritten strips: the synthetic score favours it, since it was trained on the
generator the test strips come from.

## Training data

- EMNIST capitals, training writers only (Cohen, Afshar, Tapson, van Schaik, "EMNIST: an extension of MNIST
  to handwritten letters", 2017), from NIST Special Database 19. No EMNIST image is distributed here.
- Caveat and Patrick Hand, SIL Open Font License, as shipped by bitcoin-vision's `forms/fonts`.
- Strokes for `= # -` drawn by the generator.
- Blank strips rendered by penlock-scan.
