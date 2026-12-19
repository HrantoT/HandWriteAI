"""CRNN + BiLSTM + CTC for IAM lines — TRAINED FROM SCRATCH by us (no pretrained weights).

Model, dataset, width-bucketed batching, collate and greedy CTC decoding. Training loop: training.py.

Input: Part I processed lines (dataset/processed/iam/<split>/*.png): grayscale, height 64,
width <= 1,600 px; scaled to [-1, 1] here with preprocessing.normalize. Padding is white (+1).
Classes: 79 train-vocabulary characters + CTC blank at index 0 (preprocessing.build_charmap).
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import build_charmap, ctc_greedy_decode, encode_text, normalize  # noqa: E402

PROC_DIR = ROOT / "dataset" / "processed"
HEIGHT = 64
MAX_W = 1600
PAD_VALUE = 1.0                      # white after scaling to [-1, 1]

# (out_channels, pool) per conv-BN-ReLU block; pool None = no pooling. Height 64 -> 1, width / 4.
DEFAULT_CNN = [(64, (2, 2)), (128, (2, 2)), (256, None), (256, (2, 1)),
               (512, None), (512, (2, 1)), (512, (2, 1)), (512, (2, 1))]

# Light TRAIN-only augmentation (documented in the results JSON).
DEFAULT_AUG = {"p": 0.8,                       # probability that a line is augmented at all
               "rotate_deg": 2.0,              # uniform in [-2, 2] degrees
               "scale": (0.9, 1.05),           # isotropic, inside the 64 px frame
               "shear": 0.15,                  # horizontal shear factor in [-0.15, 0.15]
               "stretch": (0.85, 1.15),        # horizontal width factor (clamped: time steps, max width)
               "brightness": 20.0,             # paper darkened by 0..20 grey levels (0-255)
               "contrast": (0.8, 1.2)}


# ---------------------------------------------------------------- model
class CRNN(nn.Module):
    def __init__(self, n_classes=80, cnn=None, hidden=256, layers=2, dropout=0.3, height=HEIGHT):
        super().__init__()
        cnn = cnn or DEFAULT_CNN
        blocks, c_in, h, self.downsample = [], 1, height, 1
        for c_out, pool in cnn:
            blocks += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                       nn.ReLU(inplace=True)]
            if pool:
                blocks.append(nn.MaxPool2d(pool, pool))
                h //= pool[0]
                self.downsample *= pool[1]
            c_in = c_out
        if h != 1:
            raise ValueError(f"CNN pooling leaves height {h}, expected 1")
        self.cnn = nn.Sequential(*blocks)
        self.rnn = nn.LSTM(c_in, hidden, num_layers=layers, bidirectional=True, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def output_lengths(self, widths):
        """Time steps per image for input widths (tensor or int)."""
        return widths // self.downsample

    def forward(self, x, widths=None):
        """x: (B, 1, 64, W). Returns logits (T, B, C) and output lengths (B,)."""
        f = self.cnn(x).squeeze(2).permute(0, 2, 1)          # (B, T, C)
        T = f.size(1)
        if widths is None:
            lengths = torch.full((x.size(0),), T, dtype=torch.long)
        else:
            lengths = self.output_lengths(widths.cpu().long()).clamp(1, T)
        packed = pack_padded_sequence(f, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return self.fc(self.drop(out)).permute(1, 0, 2), lengths


def ctc_steps_needed(ids):
    """Minimum CTC time steps for a label: its length + number of adjacent repeats."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def check_time_steps(widths, labels, downsample=4):
    """Assert every line has enough time steps (width // downsample >= len + repeats)."""
    bad = [(i, w // downsample, ctc_steps_needed(y)) for i, (w, y) in enumerate(zip(widths, labels))
           if w // downsample < ctc_steps_needed(y)]
    assert not bad, f"{len(bad)} lines have too few time steps (index, T, needed): {bad[:5]}"


def greedy_decode(logits, lengths, i2c):
    """logits (T, B, C), lengths (B,) -> list of strings (collapse repeats, drop blanks)."""
    best = logits.argmax(-1).cpu().T.tolist()
    return [ctc_greedy_decode(seq[:int(n)], i2c) for seq, n in zip(best, lengths.tolist())]


# ---------------------------------------------------------------- data
def load_vocab(path=None):
    import json
    return json.loads(Path(path or PROC_DIR / "vocab.json").read_text(encoding="utf-8"))


def augment(gray, rng, aug, min_w=1):
    """uint8 (64, W) -> augmented uint8 (64, W'). min_w keeps enough CTC time steps."""
    h, w = gray.shape
    lo, hi = aug["stretch"]
    lo, hi = max(lo, min_w / w), min(hi, MAX_W / w)
    nw = int(round(w * rng.uniform(lo, hi))) if hi >= lo else w
    nw = int(min(max(nw, min_w), MAX_W))
    img = cv2.resize(gray, (nw, h), interpolation=cv2.INTER_AREA if nw < w else cv2.INTER_LINEAR)
    ang = np.deg2rad(rng.uniform(-aug["rotate_deg"], aug["rotate_deg"]))
    s = rng.uniform(*aug["scale"])
    sh = rng.uniform(-aug["shear"], aug["shear"])
    a = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.array([[1, sh], [0, 1]]) * s
    c = np.array([nw / 2, h / 2])
    M = np.hstack([a, (c - a @ c)[:, None]]).astype(np.float32)
    img = cv2.warpAffine(img, M, (nw, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=255)
    # contrast: ink darkness scaled relative to white paper; brightness: paper darkened by 0..b levels
    img = 255 - (255 - img.astype(np.float32)) * rng.uniform(*aug["contrast"]) - rng.uniform(0, aug["brightness"])
    return np.clip(img, 0, 255).astype(np.uint8)


class LineDataset(torch.utils.data.Dataset):
    """Rows of labels_processed.csv for one split. Items: (tensor (1, 64, W), ids, text, file)."""

    def __init__(self, split, c2i, proc_dir=None, limit=None, augment_cfg=None, seed=0, downsample=4):
        self.proc_dir = Path(proc_dir or PROC_DIR)
        df = pd.read_csv(self.proc_dir / "labels_processed.csv", keep_default_na=False)
        df = df[df["split"] == split].reset_index(drop=True)
        if limit:
            df = df.iloc[:limit]
        self.paths = df["image_path"].tolist()
        self.texts = df["transcription"].tolist()
        self.widths = df["width"].astype(int).tolist()
        self.labels = [encode_text(t, c2i) for t in self.texts]
        self.aug, self.seed, self.epoch, self.downsample = augment_cfg, seed, 0, downsample

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.paths)

    def load_gray(self, i):
        img = cv2.imread(str(self.proc_dir / self.paths[i]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.proc_dir / self.paths[i])
        return img

    def __getitem__(self, i):
        img = self.load_gray(i)
        if self.aug:
            # RNG from (seed, epoch, index): same augmentation for any worker count, and after resume
            rng = np.random.default_rng([self.seed, self.epoch, i])
            if rng.random() < self.aug["p"]:
                img = augment(img, rng, self.aug, min_w=self.downsample * ctc_steps_needed(self.labels[i]))
        x = torch.from_numpy(normalize(img))[None]
        return x, self.labels[i], self.texts[i], Path(self.paths[i]).name


def collate(batch):
    """Pad to the widest image (white), concatenate targets for CTC.
    Returns images (B,1,64,Wmax), widths (B,), targets (sum L,), target_lengths (B,), texts, files."""
    xs, ys, texts, files = zip(*batch)
    widths = torch.tensor([x.shape[-1] for x in xs], dtype=torch.long)
    out = torch.full((len(xs), 1, xs[0].shape[1], int(widths.max())), PAD_VALUE, dtype=torch.float32)
    for k, x in enumerate(xs):
        out[k, :, :, :x.shape[-1]] = x
    targets = torch.tensor([c for y in ys for c in y], dtype=torch.long)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return out, widths, targets, target_lengths, list(texts), list(files)


class BucketBatchSampler(torch.utils.data.Sampler):
    """Batches of similar width (less padding). shuffle=True: widths jittered, batch order shuffled,
    both from (seed, epoch) so the order is reproducible and survives a resume."""

    def __init__(self, widths, batch_size, shuffle=True, seed=0):
        self.widths, self.bs, self.shuffle, self.seed, self.epoch = list(widths), batch_size, shuffle, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        idx = list(range(len(self.widths)))
        if self.shuffle:
            rnd = random.Random(self.seed * 100003 + self.epoch)
            keys = {i: self.widths[i] * rnd.uniform(0.9, 1.1) for i in idx}
            idx.sort(key=keys.get)
            batches = [idx[k:k + self.bs] for k in range(0, len(idx), self.bs)]
            rnd.shuffle(batches)
        else:
            idx.sort(key=lambda i: self.widths[i])
            batches = [idx[k:k + self.bs] for k in range(0, len(idx), self.bs)]
        return iter(batches)

    def __len__(self):
        return (len(self.widths) + self.bs - 1) // self.bs


def charmap(vocab=None):
    """(c2i, i2c) with blank = 0."""
    return build_charmap(vocab if vocab is not None else load_vocab())
