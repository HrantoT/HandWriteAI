"""Phase 2B: reusable preprocessing for handwriting line and page images.

Design rules:
- never change the transcription characters;
- keep every operation gentle, because strokes are thin and lines are only 128 px high;
- every step is a separate function with its own justification (see the report).
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IAM_DIR = ROOT / "dataset" / "iam"
PROC_DIR = ROOT / "dataset" / "processed"

TARGET_H = 64      # CRNN input height (TrOCR uses its own processor later)
MAX_W = 1600       # about the 97.5th percentile of widths at this height


# ---------------------------------------------------------------- I/O
def load_gray(path) -> np.ndarray:
    """Load any image as 8-bit grayscale (works with non-ASCII Windows paths)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def save_gray(path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError(f"Cannot encode image for {path}")
    buf.tofile(str(path))


# ---------------------------------------------------------- basic ops
def binarize_ink(gray: np.ndarray) -> np.ndarray:
    """Otsu threshold; ink = 255, paper = 0. Used only for measuring, never as model input."""
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Remove uneven lighting (shadows on phone photos). Not needed for IAM scans."""
    k = max(15, (min(gray.shape) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)   # removes thin ink strokes
    bg = cv2.GaussianBlur(bg, (0, 0), k / 2)
    return cv2.divide(gray, bg, scale=255)


def enhance_contrast(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: local contrast without blowing out the background."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def denoise(gray: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Light non-local-means denoising; low strength so thin strokes survive."""
    return cv2.fastNlMeansDenoising(gray, None, strength, 7, 21)


def estimate_skew(gray: np.ndarray, max_angle: float = 5.0, step: float = 0.5) -> float:
    """Angle (degrees) that makes text rows most 'peaky' (projection-profile method)."""
    ink = binarize_ink(gray)
    longest = max(ink.shape)
    if longest > 600:
        s = 600 / longest
        ink = cv2.resize(ink, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = ink.shape
    best_angle, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + step / 2, step):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), float(a), 1.0)
        rot = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
        score = float(np.var(rot.sum(axis=1, dtype=np.float64)))
        if score > best_score:
            best_angle, best_score = float(a), score
    return best_angle


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def crop_horizontal_margins(gray: np.ndarray, pad: int = 8) -> np.ndarray:
    """Cut empty space left/right of the text. Height is left untouched so letter
    scale is not changed by a speck of dust at the top or bottom."""
    ink = binarize_ink(gray)
    cols = np.where((ink > 0).sum(axis=0) >= 2)[0]
    if len(cols) == 0:
        return gray
    x0, x1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, gray.shape[1])
    return gray[:, x0:x1]


def resize_to_height(gray: np.ndarray, height: int = TARGET_H, max_w: int = MAX_W) -> np.ndarray:
    """Keep aspect ratio. If the line would exceed max_w, shrink it uniformly and pad
    top/bottom with white (so very wide lines are not squeezed out of proportion)."""
    h, w = gray.shape
    scale = min(height / h, max_w / w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    out = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    if nh < height:
        top = (height - nh) // 2
        out = cv2.copyMakeBorder(out, top, height - nh - top, 0, 0,
                                 cv2.BORDER_CONSTANT, value=255)
    return out


def normalize(gray: np.ndarray) -> np.ndarray:
    """uint8 -> float32 in [-1, 1]."""
    return (gray.astype(np.float32) / 255.0 - 0.5) / 0.5


# ------------------------------------------------------------ pipeline
def preprocess_line(gray: np.ndarray, *, flatten=False, deskew=False, contrast=False,
                    denoise_strength: float | None = 5.0, crop=True,
                    height: int = TARGET_H, max_w: int = MAX_W) -> np.ndarray:
    """One text-line image -> uint8 image of fixed height (call normalize() after)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if flatten:
        gray = flatten_background(gray)
    if deskew:
        angle = estimate_skew(gray, max_angle=2.0)
        if angle != 0:
            gray = rotate(gray, angle)
    if contrast:
        gray = enhance_contrast(gray)
    if denoise_strength:
        gray = denoise(gray, denoise_strength)
    if crop:
        gray = crop_horizontal_margins(gray)
    return resize_to_height(gray, height, max_w)


# --------------------------------------------------- line segmentation
def _runs(mask: np.ndarray):
    """Start/end indices of consecutive True values."""
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    return list(zip(np.where(diff == 1)[0], np.where(diff == -1)[0]))


def segment_lines(page: np.ndarray, *, deskew_page=True, min_line_h: int = 15,
                  merge_gap: int = 6, thresh: float = 0.03):
    """Split a page into text lines with a horizontal projection profile.
    Each line's boundary is extended to the midpoint of the gap to its neighbour,
    so ascenders and descenders are not cut. Returns (lines, skew_angle);
    lines = [(y0, y1, crop), ...] from top to bottom."""
    gray = page if page.ndim == 2 else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    angle = 0.0
    if deskew_page:
        angle = estimate_skew(gray, max_angle=5.0, step=0.25)
        if angle != 0:
            gray = rotate(gray, angle)
    ink = binarize_ink(gray) > 0
    profile = ink.sum(axis=1).astype(np.float32)
    k = max(5, (gray.shape[0] // 150) | 1)
    profile = np.convolve(profile, np.ones(k) / k, mode="same")
    runs = _runs(profile > thresh * profile.max())

    merged = []
    for s, e in runs:                       # merge runs separated by tiny gaps
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    cores = [(s, e) for s, e in merged if e - s >= min_line_h]

    H = gray.shape[0]
    lines = []
    for i, (s, e) in enumerate(cores):
        y0 = (cores[i - 1][1] + s) // 2 if i > 0 else max(s - 10, 0)
        y1 = (e + cores[i + 1][0]) // 2 if i < len(cores) - 1 else min(e + 10, H)
        lines.append((int(y0), int(y1), gray[y0:y1]))
    return lines, angle

# ------------------------------------------------------ text / vocabulary
def build_charmap(vocab: list[str]):
    """CTC: index 0 is the blank; characters start at 1."""
    c2i = {c: i + 1 for i, c in enumerate(vocab)}
    i2c = {i: c for c, i in c2i.items()}
    return c2i, i2c


def encode_text(text: str, c2i: dict) -> list[int]:
    return [c2i[c] for c in text if c in c2i]


def ctc_greedy_decode(ids, i2c: dict) -> str:
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0:
            out.append(i2c.get(int(i), ""))
        prev = i
    return "".join(out)


# ------------------------------------------------------------- scripts
def _load_clean():
    return pd.read_csv(IAM_DIR / "labels_clean.csv")


def demo_before_after():
    import matplotlib.pyplot as plt
    df = _load_clean()
    picks = [
        df[df["transcription"] == "Sentence Database"].iloc[0],
        df.nlargest(1, "width").iloc[0],
        df[df["split"] == "test"].sample(1, random_state=1).iloc[0],
        df[df["split"] == "train"].sample(1, random_state=7).iloc[0],
    ]
    fig, axes = plt.subplots(len(picks), 2, figsize=(14, 2.4 * len(picks)))
    for row, r in zip(axes, picks):
        raw = load_gray(IAM_DIR / r["image_path"])
        out = preprocess_line(raw)
        row[0].imshow(raw, cmap="gray", aspect="equal")
        row[0].set_title(f"original {raw.shape[1]}x{raw.shape[0]} | {r['transcription'][:45]}", fontsize=8)
        row[1].imshow(out, cmap="gray", aspect="equal")
        row[1].set_title(f"processed {out.shape[1]}x{out.shape[0]}", fontsize=8)
        for a in row:
            a.axis("off")
    plt.tight_layout()
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    p = PROC_DIR / "preprocessing_demo.png"
    plt.savefig(p, dpi=110)
    print("Saved", p)


def skew_stats(n: int = 300):
    import matplotlib.pyplot as plt
    df = _load_clean()
    sample = df[df["split"] == "train"].sample(n, random_state=42)
    t0 = time.time()
    angles = [estimate_skew(load_gray(IAM_DIR / p), max_angle=5.0, step=0.5)
              for p in sample["image_path"]]
    print(f"Estimated skew on {n} train lines in {time.time() - t0:.1f}s")
    s = pd.Series(angles)
    print(s.describe())
    print("Share with |angle| >= 1 degree:", float((s.abs() >= 1).mean()))
    print("Angle counts:\n", s.value_counts().sort_index().to_string())
    plt.hist(angles, bins=np.arange(-5.25, 5.75, 0.5), edgecolor="black")
    plt.xlabel("estimated skew angle (degrees)")
    plt.ylabel("lines")
    plt.title(f"Skew estimate on {n} IAM train lines")
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    p = PROC_DIR / "skew_hist.png"
    plt.savefig(p, dpi=110)
    print("Saved", p)


def demo_page():
    """Synthetic test: stack 6 test lines into a page, tilt it, and segment it again."""
    import matplotlib.pyplot as plt
    df = _load_clean()
    lines = [load_gray(IAM_DIR / p)
             for p in df[df["split"] == "test"].sample(6, random_state=3)["image_path"]]
    W = max(l.shape[1] for l in lines) + 100
    gap = np.full((50, W), 255, np.uint8)
    parts = []
    for l in lines:
        row = np.full((l.shape[0], W), 255, np.uint8)
        row[:, 50:50 + l.shape[1]] = l
        parts += [row, gap]
    page = np.vstack(parts)
    tilted = rotate(page, 1.5)
    found, angle = segment_lines(tilted)
    print(f"Lines placed: 6 | lines found: {len(found)} | estimated skew: {angle} deg (true tilt applied: 1.5)")
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.imshow(rotate(tilted, angle), cmap="gray")
    for y0, y1, _ in found:
        ax.axhline(y0, color="red", lw=0.8)
        ax.axhline(y1, color="blue", lw=0.8)
    ax.set_title("Synthetic page after deskew: red = line top, blue = line bottom")
    ax.axis("off")
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    p = PROC_DIR / "segmentation_demo.png"
    plt.savefig(p, dpi=110)
    print("Saved", p)


def run_all(denoise_strength: float | None = 5.0, deskew: bool = False):
    from tqdm import tqdm
    df = _load_clean()
    out_dir = PROC_DIR / "iam"
    rows, t0 = [], time.time()
    for r in tqdm(df.itertuples(index=False), total=len(df)):
        img = preprocess_line(load_gray(IAM_DIR / r.image_path),
                              deskew=deskew, denoise_strength=denoise_strength)
        rel = Path("iam") / r.split / Path(r.image_path).name
        save_gray(PROC_DIR / rel, img)
        rows.append({"image_path": rel.as_posix(), "transcription": r.transcription,
                     "writer_id": r.writer_id, "split": r.split,
                     "width": img.shape[1], "height": img.shape[0]})
    pd.DataFrame(rows).to_csv(PROC_DIR / "labels_processed.csv", index=False)
    print(f"Processed {len(rows)} images in {time.time() - t0:.0f}s -> {out_dir}")

def contrast_stats(n: int = 300):
    """Compare background noise and ink contrast for each preprocessing variant.
    Ink/background masks come from the RAW image so variants are compared fairly.
    Caveat: stroke-edge pixels count as background, which inflates all std values
    equally; use the numbers to compare variants, not as absolute noise levels."""
    df = _load_clean()
    sample = df[df["split"] == "train"].sample(n, random_state=42)
    rec = {k: [] for k in ["raw", "clahe", "denoise", "clahe+denoise"]}
    for p in sample["image_path"]:
        g = load_gray(IAM_DIR / p)
        ink = binarize_ink(g) > 0
        if ink.sum() == 0 or (~ink).sum() == 0:
            continue
        variants = {"raw": g, "clahe": enhance_contrast(g), "denoise": denoise(g),
                    "clahe+denoise": denoise(enhance_contrast(g))}
        for k, v in variants.items():
            bg, fg = v[~ink].astype(np.float32), v[ink].astype(np.float32)
            rec[k].append((bg.std(), bg.mean() - fg.mean()))
    rows = []
    for k, vals in rec.items():
        a = np.array(vals)
        rows.append({"variant": k, "background_std": a[:, 0].mean(),
                     "ink_contrast": a[:, 1].mean(),
                     "contrast_to_noise": (a[:, 1] / np.maximum(a[:, 0], 1e-6)).mean()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="before/after figure")
    ap.add_argument("--skew-stats", action="store_true", help="measure skew on 300 lines")
    ap.add_argument("--demo-page", action="store_true", help="synthetic page segmentation test")
    ap.add_argument("--contrast-stats", action="store_true", help="compare CLAHE / denoise variants")
    ap.add_argument("--run", action="store_true", help="process every cleaned line")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--deskew", action="store_true")
    a = ap.parse_args()
    if a.demo:
        demo_before_after()
    if a.skew_stats:
        skew_stats()
    if a.demo_page:
        demo_page()
    if a.contrast_stats:
        contrast_stats()
    if a.run:
        run_all(None if a.no_denoise else 5.0, a.deskew)