"""Line segmentation for the app: photo / scan of handwritten text -> text-line crops in reading order.

A simple heuristic (NOT evaluated on full pages; report scores come from IAM line images only):
1. grayscale; light denoise (median blur);
2. threshold: adaptive (default, copes with uneven phone lighting) or Otsu; ink = True;
3. remove specks (connected components smaller than `min_component` px);
4. optional deskew (projection-profile angle search from preprocessing.py);
5. horizontal projection profile (ink fraction per row, smoothed); rows above a threshold are text;
   gaps shorter than `min_gap` px are bridged, bands lower than `min_line_h` px are dropped, and
   bands much lower than the median line (descenders / ascenders split off by a small gap) are
   merged into the nearer neighbouring line;
6. each band is padded by a few px (never past the middle of the gap to its neighbour) and trimmed
   to its ink columns; boxes are returned top to bottom.
If only one band is found, the whole image is used as the line. A blank image gives no lines.

Model inputs for a crop: `crnn_input` (CRNN: Part I pipeline without denoise -> height 64,
width cap 1,600, [-1, 1]) and `trocr_input` (RGB PIL image for the TrOCR processor, like the IAM runs).
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import preprocessing as pp  # noqa: E402


@dataclass
class Segmentation:
    image: np.ndarray                      # grayscale image the boxes refer to (deskewed if deskew=True)
    boxes: list = field(default_factory=list)   # [(x0, y0, x1, y1)], top to bottom, x1/y1 exclusive
    angle: float = 0.0                     # deskew angle applied (degrees)
    note: str = ""                         # "blank", "single line", "whole image (forced)", "N lines"

    @property
    def crops(self):
        return [self.image[y0:y1, x0:x1] for x0, y0, x1, y1 in self.boxes]


def to_gray(image):
    """PIL image or numpy array (gray, RGB or RGBA) -> uint8 grayscale array."""
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            bg = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(bg, image)               # transparent -> white paper
        return np.asarray(image.convert("L"), dtype=np.uint8).copy()
    a = np.asarray(image)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGBA2GRAY if a.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
    return a.astype(np.uint8)


def ink_mask(gray, method="adaptive", min_component=None):
    """Binary ink mask (True = ink) after light denoise and speck removal."""
    blur = cv2.medianBlur(gray, 3)
    if int(blur.max()) - int(blur.min()) < 30:                   # flat image: no ink at all
        return np.zeros(gray.shape, bool)
    if method == "otsu":
        _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    elif method == "adaptive":
        block = max(15, (min(gray.shape) // 20) | 1)
        ink = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15)
    else:
        raise ValueError(f"unknown threshold method {method!r}")
    if min_component is None:
        min_component = max(4, round(gray.size * 2e-6))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component
    return keep[labels]


def _runs(mask):
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def find_bands(ink, rel_thresh=0.05, min_gap=None, min_line_h=None):
    """[(y0, y1)] row bands of text from the horizontal projection profile."""
    H = ink.shape[0]
    profile = ink.mean(axis=1)
    if profile.max() <= 0:
        return []
    k = max(3, (H // 200) | 1)
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    min_gap = max(2, round(0.004 * H)) if min_gap is None else min_gap
    min_line_h = max(6, round(0.012 * H)) if min_line_h is None else min_line_h
    runs = _runs(profile > rel_thresh * profile.max())
    merged = []
    for s, e in runs:                                   # bridge gaps shorter than min_gap
        if merged and s - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merge_thin_bands([(s, e) for s, e in merged if e - s >= min_line_h])


def merge_thin_bands(bands, rel_h=0.5, max_gap_rel=1.0):
    """Bands lower than rel_h x the median band height are usually descenders / ascenders cut off by a
    small gap: merge each into the nearer neighbour if that gap is below max_gap_rel x median, else drop
    it (an isolated speck row). Repeats until no thin band is left."""
    bands = list(bands)
    while len(bands) > 1:
        med = float(np.median([e - s for s, e in bands]))
        thin = [i for i, (s, e) in enumerate(bands) if e - s < rel_h * med]
        if not thin:
            break
        i = min(thin, key=lambda j: bands[j][1] - bands[j][0])              # thinnest first
        gaps = []
        if i > 0:
            gaps.append((bands[i][0] - bands[i - 1][1], i - 1))
        if i < len(bands) - 1:
            gaps.append((bands[i + 1][0] - bands[i][1], i + 1))
        gap, j = min(gaps)
        if gap <= max_gap_rel * med:
            a, b = sorted((i, j))
            bands[a:b + 1] = [(bands[a][0], bands[b][1])]
        else:
            del bands[i]
    return bands


def segment(image, *, method="adaptive", deskew=False, single_line=False, pad=None,
            rel_thresh=0.05, min_gap=None, min_line_h=None):
    """Image -> Segmentation (boxes top to bottom). Never raises on blank input."""
    gray = to_gray(image)
    H, W = gray.shape
    if single_line:
        return Segmentation(gray, [(0, 0, W, H)], 0.0, "whole image (forced)")
    angle = 0.0
    if deskew and ink_mask(gray, method).any():
        angle = pp.estimate_skew(gray, max_angle=5.0, step=0.25)
        if angle:
            gray = pp.rotate(gray, angle)
    ink = ink_mask(gray, method)
    bands = find_bands(ink, rel_thresh, min_gap, min_line_h)
    if not bands:
        return Segmentation(gray, [], angle, "blank")
    if len(bands) == 1:
        return Segmentation(gray, [(0, 0, W, H)], angle, "single line")
    boxes = []
    for i, (s, e) in enumerate(bands):
        p = max(4, round(0.25 * (e - s))) if pad is None else pad
        lo = (bands[i - 1][1] + s) // 2 if i else 0             # never past the middle of a gap
        hi = (e + bands[i + 1][0]) // 2 if i < len(bands) - 1 else H
        y0, y1 = max(lo, s - p), min(hi, e + p)
        cols = np.where(ink[y0:y1].any(axis=0))[0]
        x0, x1 = (max(0, cols[0] - p), min(W, cols[-1] + 1 + p)) if len(cols) else (0, W)
        boxes.append((int(x0), int(y0), int(x1), int(y1)))
    return Segmentation(gray, boxes, angle, f"{len(boxes)} lines")


def draw_boxes(seg, color=(220, 30, 30), width=None):
    """RGB PIL image of seg.image with numbered line boxes."""
    rgb = cv2.cvtColor(seg.image, cv2.COLOR_GRAY2RGB)
    width = width or max(2, round(max(rgb.shape[:2]) / 400))
    for i, (x0, y0, x1, y1) in enumerate(seg.boxes, 1):
        cv2.rectangle(rgb, (x0, y0), (x1 - 1, y1 - 1), color, width)
        cv2.putText(rgb, str(i), (x0 + 3, y0 + max(12, 6 * width)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.25 * width + 0.3, color, max(1, width // 2), cv2.LINE_AA)
    return Image.fromarray(rgb)


# ---------------------------------------------------------------- model inputs
def crnn_input(crop):
    """Crop -> float32 (64, W) in [-1, 1]: Part I pipeline (margin crop, height 64, width cap 1,600,
    denoise OFF as agreed), then preprocessing.normalize."""
    line = pp.preprocess_line(to_gray(crop), denoise_strength=None)
    return pp.normalize(line)


def trocr_input(crop):
    """Crop -> RGB PIL image (grayscale -> RGB, as in the IAM runs); the TrOCR processor does the rest."""
    return Image.fromarray(to_gray(crop)).convert("RGB")
