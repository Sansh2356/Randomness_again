"""Trains a small Penlock cell model on cellgen's cells and exports it with cell-reference.onnx's contract
(1x1x128x128 input, ink high in 0..1; 29 logits in symbol order), so penlock-scan can load it unchanged.

    tools/cellgen/.venv/bin/python -I tools/cellgen/train.py --train 'tools/cellgen/data/train-*' \
        --val tools/cellgen/data/sanity --out tools/cellgen/data/student.onnx
"""

import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image
from torch import nn

SYMBOLS = "=#ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
POOL = 4  # 128 -> 32 inside the exported graph


def load(dirs):
    """Written cells as 32x32 float16 (the 4x4 average the exported model takes first) and labels."""
    xs, ys = [], []
    for d in dirs:
        for line in open(os.path.join(d, "cells.tsv")):
            path, label = line.rstrip("\n").split("\t")
            if label == ".":  # the scanner skips empty boxes before the model
                continue
            ink = 1.0 - np.asarray(Image.open(os.path.join(d, path)).convert("L"), np.float32) / 255.0
            xs.append(ink.reshape(32, POOL, 32, POOL).mean((1, 3)).astype(np.float16))
            ys.append(SYMBOLS.index(label))
    return torch.from_numpy(np.stack(xs)[:, None]), torch.tensor(ys)


def block(i, o, pool=True):
    layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return layers + [nn.MaxPool2d(2)] if pool else layers


class Net(nn.Module):
    """32x32 in: about 3 M multiply-adds a cell, against 203 M for cell-reference.onnx."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*block(1, 16), *block(16, 32), *block(32, 64), *block(64, 64, pool=False))
        self.head = nn.Linear(64, len(SYMBOLS))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


class Exported(nn.Module):
    """The contract's 128x128 input, pooled to the 32x32 the net was trained on."""

    def __init__(self, net):
        super().__init__()
        self.pool, self.net = nn.AvgPool2d(POOL), net

    def forward(self, x):
        return self.net(self.pool(x))


def shift(x, most=2):
    """Each cell moved by up to `most` pixels: the cutter's centring is not exact."""
    pad = nn.functional.pad(x, (most,) * 4)
    dy, dx = np.random.randint(0, 2 * most + 1, 2)
    return pad[:, :, dy : dy + 32, dx : dx + 32]


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(x[i : i + 4096].float()).argmax(1) for i in range(0, len(x), 4096)])
    return (pred == y).float().mean().item(), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="glob of cellgen directories with cells.tsv")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    xt, yt = load(sorted(glob.glob(args.train)))
    xv, yv = load([args.val])
    print(f"train {len(yt)} cells, val {len(yv)} cells", flush=True)
    net = Net()
    macs = sum(m.weight.numel() * s * s for m, s in zip([m for m in net.modules() if isinstance(m, nn.Conv2d)], [32, 16, 8, 4]))
    print(f"{sum(p.numel() for p in net.parameters())} parameters, {macs / 1e6:.1f} M multiply-adds a cell")
    batch = 256
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=args.epochs * (len(yt) // batch + 1))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for epoch in range(args.epochs):
        net.train()
        order = torch.randperm(len(yt))
        for i in range(0, len(yt), batch):
            idx = order[i : i + batch]
            loss = loss_fn(net(shift(xt[idx].float())), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc, _ = accuracy(net, xv, yv)
        print(f"epoch {epoch + 1}: loss {loss.item():.3f}, val {100 * acc:.2f}%", flush=True)
    acc, pred = accuracy(net, xv, yv)
    wrong = {}
    for w, p in zip(yv.tolist(), pred.tolist()):
        if w != p:
            wrong[(SYMBOLS[w], SYMBOLS[p])] = wrong.get((SYMBOLS[w], SYMBOLS[p]), 0) + 1
    print("top confusions (wanted, read):", sorted(wrong.items(), key=lambda kv: -kv[1])[:12])
    exported = Exported(net).eval()
    torch.onnx.export(exported, torch.zeros(1, 1, 128, 128), args.out, opset_version=13,
                      input_names=["cell"], output_names=["logits"], dynamo=False)
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
