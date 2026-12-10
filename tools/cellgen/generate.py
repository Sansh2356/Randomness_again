"""Synthetic photos of handwritten Penlock share strips, with the true symbol of every box.

Writes random symbols into the blank strips that `cargo test cellgen_template` exported, in hands taken from
EMNIST (A-Z), handwriting fonts (all 29) and drawn strokes (= # -), each glyph distorted as a writer would,
then "photographs" the strip: perspective, lighting, shadow, blur, noise, JPEG. See README.md.

    python3 -I tools/cellgen/generate.py --out tools/cellgen/data/sanity --strips 100
"""

import argparse
import glob
import gzip
import io
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

SYMBOLS = "=#ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FONTS = os.path.expanduser("~/.cargo/git/checkouts/bitcoin-vision-*/167815b/forms/fonts/")
HAND_FONTS = ["Caveat-Variable.ttf", "PatrickHand-Regular.ttf"]
EMPTY = 0.03  # share of boxes left empty
CANVAS = 128  # glyphs are drawn and distorted on a square this size, then fitted to the box


def load_emnist(split):
    """EMNIST by_class capitals (classes 10..35 are A..Z), as {letter: [28x28 uint8, ink high]}."""
    base = os.path.join(DATA, "gzip", f"emnist-byclass-{split}")
    with gzip.open(base + "-labels-idx1-ubyte.gz") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    with gzip.open(base + "-images-idx3-ubyte.gz") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    keep = (labels >= 10) & (labels <= 35)
    out = {chr(ord("A") + i): [] for i in range(26)}
    for img, lab in zip(images[keep], labels[keep]):
        out[chr(ord("A") + lab - 10)].append(img.T)  # stored transposed
    return out


def mask_of(img):
    return np.asarray(img, np.float32) / 255.0


def emnist_glyph(rng, emnist, ch):
    img = Image.fromarray(emnist[ch][rng.integers(len(emnist[ch]))])
    big = img.resize((84, 84), Image.BICUBIC)
    canvas = Image.new("L", (CANVAS, CANVAS))
    canvas.paste(big, ((CANVAS - 84) // 2, (CANVAS - 84) // 2))
    return mask_of(canvas)


def font_glyph(rng, fonts, ch):
    font = fonts[rng.integers(len(fonts))]
    canvas = Image.new("L", (CANVAS, CANVAS))
    ImageDraw.Draw(canvas).text((CANVAS / 2, CANVAS / 2), ch, fill=255, font=font, anchor="mm")
    return mask_of(canvas)


def wobbly_line(draw, rng, p0, p1, width):
    """A pen stroke from p0 to p1 that is not quite straight."""
    t = np.linspace(0, 1, 8)[:, None]
    pts = (1 - t) * np.array(p0) + t * np.array(p1)
    d = np.array(p1) - np.array(p0)
    normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
    pts += normal * np.cumsum(rng.normal(0, 0.8, (8, 1)), axis=0)
    draw.line([tuple(p) for p in pts], fill=255, width=width, joint="curve")


def stroke_glyph(rng, ch):
    """= # - drawn as the hand draws them: a few roughly straight strokes."""
    canvas = Image.new("L", (CANVAS, CANVAS))
    draw = ImageDraw.Draw(canvas)
    w = int(rng.integers(4, 9))
    c = CANVAS / 2
    j = lambda s: rng.normal(0, s)

    def bar(y, half=28):
        slope = j(0.08)
        wobbly_line(draw, rng, (c - half + j(4), y - half * slope), (c + half + j(4), y + half * slope), w)

    if ch == "-":
        bar(c + j(6), half=rng.uniform(16, 30))
    elif ch == "=":
        gap = rng.uniform(9, 16)
        bar(c - gap + j(2))
        bar(c + gap + j(2))
    else:  # '#'
        gap, lean = rng.uniform(10, 16), j(0.25)
        for s in (-1, 1):
            x = c + s * gap
            wobbly_line(draw, rng, (x + 30 * lean + j(3), c - 32 + j(4)), (x - 30 * lean + j(3), c + 32 + j(4)), w)
            bar(c + s * gap + j(2), half=30)
    return mask_of(canvas)


def distort(rng, m):
    """One writer's version of a glyph: slant, shape, elastic wobble, pen width and pressure."""
    rot, shear = np.radians(rng.normal(0, 6)), rng.normal(0, 0.15)
    sx, sy = rng.uniform(0.85, 1.15, 2)
    a = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]]) @ np.array([[1, shear], [0, 1]])
    a = a @ np.diag([1 / sy, 1 / sx])
    centre = np.array([CANVAS / 2, CANVAS / 2])
    m = ndimage.affine_transform(m, a, offset=centre - a @ centre, order=1)
    # Elastic: a smooth random displacement field.
    alpha, sigma = rng.uniform(2, 6), rng.uniform(5, 9)
    dy, dx = (ndimage.gaussian_filter(rng.uniform(-1, 1, m.shape), sigma) * alpha * sigma for _ in range(2))
    yy, xx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
    m = ndimage.map_coordinates(m, [yy + dy, xx + dx], order=1)
    k = int(rng.integers(-1, 3))
    if k > 0:
        m = ndimage.grey_dilation(m, size=(k + 1, k + 1))
    elif k < 0:
        m = ndimage.grey_erosion(m, size=(2, 2))
    pressure = ndimage.gaussian_filter(rng.uniform(0, 1, m.shape), 12)
    pressure = 0.65 + 0.35 * (pressure - pressure.min()) / (np.ptp(pressure) + 1e-6)
    return np.clip(m * pressure, 0, 1)


def glyph(rng, emnist, fonts, ch):
    for _ in range(10):
        r = rng.random()
        if ch.isalpha():
            m = emnist_glyph(rng, emnist, ch) if r < 0.7 else font_glyph(rng, fonts, ch)
        else:
            m = stroke_glyph(rng, ch) if r < 0.7 else font_glyph(rng, fonts, ch)
        m = distort(rng, m)
        ys, xs = np.nonzero(m > 0.15)
        if len(ys):
            return m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    raise RuntimeError(f"no glyph for {ch}")


def write(rng, strip, box, m, ink, opacity):
    """Writes glyph mask `m` into box [x, y, w, h] of RGB float `strip`, as a hand fills a box."""
    x, y, w, h = box
    gh, gw = m.shape
    if gh < 0.35 * gw:  # a dash or bar: sized by its width
        tw = w * rng.uniform(0.45, 0.8)
        th = max(2.0, gh * tw / gw)
    else:
        th = h * rng.uniform(0.5, 0.85)
        tw = gw * th / gh
        if tw > 0.92 * w:
            th, tw = th * 0.92 * w / tw, 0.92 * w
    g = np.asarray(Image.fromarray(m).resize((max(1, round(tw)), max(1, round(th))), Image.BILINEAR))
    cx = x + w / 2 + rng.normal(0, 0.06) * w
    cy = y + h / 2 + rng.normal(0, 0.06) * h
    x0, y0 = int(round(cx - g.shape[1] / 2)), int(round(cy - g.shape[0] / 2))
    region = strip[y0 : y0 + g.shape[0], x0 : x0 + g.shape[1]]
    a = (g[: region.shape[0], : region.shape[1]] * opacity)[..., None]
    region[:] = region * (1 - a) + ink * a


def perspective_coeffs(dst, src):
    """PIL PERSPECTIVE coefficients mapping output points `dst` back to input points `src`."""
    rows, rhs = [], []
    for (u, v), (x, y) in zip(dst, src):
        rows += [[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]]
        rhs += [x, y]
    return np.linalg.solve(np.array(rows, float), np.array(rhs, float))


def photograph(rng, strip):
    """The written strip as a phone would see it: on a desk, at an angle, in uneven light."""
    sh, sw = strip.shape[:2]
    H = int(rng.integers(900, 1300))
    W = int(H * rng.uniform(0.6, 0.8))
    desk = np.ones((H, W, 3), np.float32) * rng.uniform(40, 200, 3)
    desk *= 1 + 0.15 * ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 20)[..., None]
    scale = H * rng.uniform(0.72, 0.92) / sh
    centre = np.array([W / 2, H / 2]) + rng.normal(0, 0.03, 2) * [W, H]
    theta = np.radians(rng.normal(0, 3))
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    corners = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], float)
    dst = (corners - [sw / 2, sh / 2]) * scale @ rot.T + centre
    dst += rng.normal(0, 0.015, dst.shape) * [W, H]  # perspective
    coeffs = perspective_coeffs(dst, corners)
    img = Image.fromarray(strip.clip(0, 255).astype(np.uint8))
    warped = np.asarray(img.transform((W, H), Image.PERSPECTIVE, coeffs, Image.BICUBIC), np.float32)
    inside = np.asarray(
        Image.new("L", (sw, sh), 255).transform((W, H), Image.PERSPECTIVE, coeffs, Image.BILINEAR), np.float32
    )[..., None] / 255
    photo = desk * (1 - inside) + warped * inside
    yy, xx = np.mgrid[0:H, 0:W] / max(H, W)
    light = rng.uniform(0.75, 1.05) + rng.normal(0, 0.15) * (xx - 0.5) + rng.normal(0, 0.15) * (yy - 0.5)
    if rng.random() < 0.35:  # a shadow, from a hand or the phone
        sy, sx, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.15, 0.4)
        light *= 1 - rng.uniform(0.15, 0.4) * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * r * r))
    photo *= light[..., None]
    photo = ndimage.gaussian_filter(photo, (rng.uniform(0, 1.4),) * 2 + (0,))
    if rng.random() < 0.5:  # a smaller sensor's resolution
        f = rng.uniform(0.5, 0.8)
        small = Image.fromarray(photo.clip(0, 255).astype(np.uint8)).resize((int(W * f), int(H * f)), Image.BILINEAR)
        photo = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)
    photo += rng.normal(0, rng.uniform(1, 7), photo.shape)
    buf = io.BytesIO()
    Image.fromarray(photo.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(45, 93)))
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--strips", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--emnist", choices=["train", "test"], default="test",
                    help="EMNIST split the letters come from; keep test for evaluation, train for training")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    emnist = load_emnist(args.emnist)
    fonts = [ImageFont.truetype(p, 96) for name in HAND_FONTS for p in glob.glob(FONTS + name)]
    assert fonts, f"handwriting fonts not found under {FONTS}"
    templates = []
    for n in (1, 2, 3):
        boxes = json.load(open(os.path.join(DATA, f"strip-{n}.json")))["boxes"]
        templates.append((np.asarray(Image.open(os.path.join(DATA, f"strip-{n}.png")).convert("RGB"), np.float32), boxes))
    os.makedirs(os.path.join(args.out, "photos"), exist_ok=True)
    with open(os.path.join(args.out, "labels.tsv"), "w") as labels:
        for i in range(args.strips):
            blank, boxes = templates[i % 3]
            strip = blank.copy()
            dark = rng.uniform(10, 60)
            ink = np.array([dark, dark, dark + rng.uniform(40, 110)]) if rng.random() < 0.4 else np.full(3, dark)  # blue or black pen
            opacity = rng.uniform(0.75, 1.0)
            want = []
            for box in boxes:
                if rng.random() < EMPTY:
                    want.append(".")
                    continue
                ch = SYMBOLS[rng.integers(len(SYMBOLS))]
                write(rng, strip, box, glyph(rng, emnist, fonts, ch), ink, opacity)
                want.append(ch)
            name = f"photos/photo-{i:05d}.png"
            photograph(rng, strip).save(os.path.join(args.out, name))
            labels.write(f"{name}\t{''.join(want)}\n")
            if i % 20 == 0:
                print(f"{i}/{args.strips}", flush=True)


if __name__ == "__main__":
    main()
