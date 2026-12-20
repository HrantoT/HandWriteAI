"""Line segmentation for the app: photo / scan of handwritten text -> text-line crops in reading order.

A simple heuristic (NOT evaluated on full pages; report scores come from IAM line images only):
0. optional manual crop (fractions of the image, from the app's sliders);
1. paper detection: the largest bright region (Otsu on a blurred, downscaled copy, holes filled) is
   cropped out of a darker table / border and used as a mask; if there is no clear paper region
   (or it fills the frame), the whole image is used;
2. background normalisation: grayscale divided by a heavily blurred copy of itself (ink first erased
   by a grey closing), so shadows and paper texture become flat;
3. threshold on the normalised image: Otsu (default) or adaptive, and in both cases only pixels clearly
   darker than the paper (`dark_max`) count as ink;
4. ink colour filter (option): light-coloured pixels (saturated but not dark, e.g. a light-blue grid)
   are not ink; black and dark-blue pen stay;
5. long thin horizontal and vertical lines (ruling, grid, table edges) are removed with morphological
   opening (kernel length relative to image width / height), then small specks are removed;
6. optional deskew (projection-profile angle search from preprocessing.py, run on the ink mask);
7. horizontal projection profile (ink fraction per row, smoothed); rows above a fraction of the peak
   row are text; gaps shorter than `min_gap` px are bridged, bands lower than `min_line_h` px are
   dropped, and bands much lower than the median line (descenders / ascenders split off by a small
   gap) are merged into the nearer neighbouring line;
8. each band is padded by a few px (never past the middle of the gap to its neighbour) and trimmed
   to its ink columns; boxes are returned top to bottom.
If only one band is found, the whole (cropped) image is used as the line. A blank image gives no lines.
`suspicious(seg)` returns a warning when one band covers most of the image (segmentation probably failed).

Model inputs for a crop: `crnn_input` (CRNN: Part I pipeline without denoise -> height 64,
width cap 1,600, [-1, 1]) and `trocr_input` (RGB PIL image for the TrOCR processor, like the IAM runs).
Crops are cut from the original grayscale (not the normalised image).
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

DARK_MAX = 200            # normalised paper = 255; ink must be at most this (about 22% darker than paper)
LIGHT_COLOUR_S = 35       # HSV saturation above which a not-dark pixel is coloured (grid / ruling)
LIGHT_COLOUR_V = 140      # ... "not dark": normalised grey above this
SUSPICIOUS_BAND = 0.6     # one band taller than this fraction of the image -> warn


@dataclass
class Segmentation:
    image: np.ndarray                      # grayscale working region (crop -> paper -> deskew); boxes refer to it
    boxes: list = field(default_factory=list)   # [(x0, y0, x1, y1)], top to bottom, x1/y1 exclusive
    angle: float = 0.0                     # deskew angle applied (degrees)
    note: str = ""                         # "blank", "single line", "whole image (forced)", "N lines"
    bands: list = field(default_factory=list)   # raw text bands [(y0, y1)] before padding / fallback
    region: tuple = None                   # (x0, y0, x1, y1) of the working region in the input image
    paper: bool = False                    # a paper region was detected and cropped
    ink: np.ndarray = None                 # final ink mask (same size as image), for display

    @property
    def raw_crops(self):
        return [self.image[y0:y1, x0:x1] for x0, y0, x1, y1 in self.boxes]

    @property
    def crops(self):
        """Line crops for the recogniser: raw crops with edge bars and dark border columns removed."""
        return [clean_line_crop(c) for c in self.raw_crops]


def to_rgb(image):
    """PIL image or numpy array (gray, RGB or RGBA) -> uint8 RGB array; transparency -> white."""
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    a = np.asarray(image).astype(np.uint8)
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    if a.shape[2] == 4:
        alpha = a[..., 3:4].astype(np.float32) / 255
        return (a[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return a[..., :3].copy()


def to_gray(image):
    """PIL image or numpy array (gray, RGB or RGBA) -> uint8 grayscale array."""
    a = np.asarray(image) if not isinstance(image, Image.Image) else None
    if a is not None and a.ndim == 2:
        return a.astype(np.uint8)
    return cv2.cvtColor(to_rgb(image), cv2.COLOR_RGB2GRAY)


def _odd(n):
    return int(n) | 1


def _is_flat(gray):
    return int(np.percentile(gray, 99.5)) - int(np.percentile(gray, 0.5)) < 30


def crop_region(shape, crop):
    """crop = (left, top, right, bottom) as fractions 0-1 of width / height (None = whole image)."""
    H, W = shape[:2]
    if not crop:
        return 0, 0, W, H
    l, t, r, b = crop
    x0, x1 = sorted((int(round(l * W)), int(round(r * W))))
    y0, y1 = sorted((int(round(t * H)), int(round(b * H))))
    x0, y0 = min(max(x0, 0), W - 1), min(max(y0, 0), H - 1)
    return x0, y0, max(x0 + 1, min(x1, W)), max(y0 + 1, min(y1, H))


def find_paper(gray, min_area=0.2, fills_frame=0.95):
    """((x0, y0, x1, y1), mask) of the largest bright region (the paper), mask eroded a little so the
    paper's edge shadow is excluded; None if there is no clear paper region or it fills the frame."""
    H, W = gray.shape
    s = min(1.0, 800 / max(H, W))
    small = cv2.resize(gray, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (7, 7), 0)
    if _is_flat(small):
        return None
    _, bright = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=4)
    if n < 2:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (labels == big).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)           # text holes filled
    if filled.sum() < min_area * filled.size:
        return None
    x, y, w, h = cv2.boundingRect(filled)
    if w >= fills_frame * filled.shape[1] and h >= fills_frame * filled.shape[0]:
        return None                                                          # no table visible
    k = _odd(max(3, 0.012 * min(filled.shape)))
    filled = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    if not filled.any():
        return None
    x, y, w, h = cv2.boundingRect(filled)
    box = (int(x / s), int(y / s), min(W, int(np.ceil((x + w) / s))), min(H, int(np.ceil((y + h) / s))))
    mask = cv2.resize(filled, (W, H), interpolation=cv2.INTER_NEAREST)[box[1]:box[3], box[0]:box[2]] > 0
    return box, mask


def normalise_background(gray):
    """gray / heavily blurred copy (ink erased first by a grey closing) -> uint8, paper ~ 255."""
    H, W = gray.shape
    s = min(1.0, 1000 / max(H, W))
    small = cv2.resize(gray, (max(1, round(W * s)), max(1, round(H * s))), interpolation=cv2.INTER_AREA)
    k = _odd(max(15, min(small.shape) // 25))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), max(small.shape) / 30)
    bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(gray.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)


def light_colour_mask(rgb, norm):
    """True where a pixel is coloured (saturation) but not dark: light-blue grid, coloured ruling."""
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    return (sat > LIGHT_COLOUR_S) & (norm > LIGHT_COLOUR_V)


def remove_long_lines(ink, rel_len=8, min_len=25):
    """Remove horizontal / vertical runs longer than width/rel_len or height/rel_len (ruling, grid,
    table edges) by morphological opening; the found lines are widened by 1 px before removal."""
    H, W = ink.shape
    m = ink.astype(np.uint8)
    hor = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(min_len, W // rel_len), 1)))
    ver = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(min_len, H // rel_len))))
    lines = cv2.dilate(hor | ver, np.ones((3, 3), np.uint8)) > 0
    return ink & ~lines


def remove_specks(ink, min_component=None):
    """Drop connected components smaller than min_component px (default scales with image size)."""
    if min_component is None:
        min_component = max(4, round(ink.size * 5e-6))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_component
    return keep[labels]


def ink_mask(gray, method="otsu", rgb=None, normalize=True, ignore_light_colour=True,
             remove_lines=True, min_component=None, dark_max=DARK_MAX):
    """Binary ink mask (True = ink): steps 2-5 of the module docstring."""
    if _is_flat(gray):
        return np.zeros(gray.shape, bool)
    norm = normalise_background(gray) if normalize else gray
    blur = cv2.medianBlur(norm, 3)
    if method == "otsu":
        t, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = blur <= min(t, dark_max)
    elif method == "adaptive":
        block = _odd(max(15, min(gray.shape) // 20))
        ink = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15) > 0
        ink &= blur <= dark_max
    else:
        raise ValueError(f"unknown threshold method {method!r}")
    if ignore_light_colour and rgb is not None:
        ink &= ~light_colour_mask(rgb, norm)
    if remove_lines:
        ink = remove_long_lines(ink)
    return remove_specks(ink, min_component)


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


def segment(image, *, method="otsu", deskew=False, single_line=False, crop=None, detect_paper=True,
            normalize=True, ignore_light_colour=True, remove_lines=True, pad=None,
            rel_thresh=0.05, min_gap=None, min_line_h=None):
    """Image -> Segmentation (boxes top to bottom, in seg.image coordinates). Never raises on blank
    input. crop = (left, top, right, bottom) fractions; the other flags switch pipeline steps."""
    rgb = to_rgb(image)
    x0, y0, x1, y1 = crop_region(rgb.shape, crop)
    rgb = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape
    region = (x0, y0, x1, y1)
    if single_line:
        return Segmentation(gray, [(0, 0, W, H)], 0.0, "whole image (forced)", [(0, H)], region)
    if _is_flat(gray):
        return Segmentation(gray, [], 0.0, "blank", [], region, ink=np.zeros(gray.shape, bool))
    paper_mask, paper = None, False
    if detect_paper:
        found = find_paper(gray)
        if found:
            (px0, py0, px1, py1), paper_mask = found
            rgb, gray = rgb[py0:py1, px0:px1], gray[py0:py1, px0:px1]
            region, paper = (x0 + px0, y0 + py0, x0 + px1, y0 + py1), True
    H, W = gray.shape
    ink = ink_mask(gray, method, rgb, normalize, ignore_light_colour, remove_lines=False)
    if paper_mask is not None:
        ink &= paper_mask
    if remove_lines:
        ink = remove_specks(remove_long_lines(ink))
    angle = 0.0
    if deskew and ink.any():
        angle = pp.estimate_skew(np.where(ink, 0, 255).astype(np.uint8), max_angle=5.0, step=0.25)
        if angle:
            gray = pp.rotate(gray, angle)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, 1.0)
            ink = cv2.warpAffine(ink.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
    bands = find_bands(ink, rel_thresh, min_gap, min_line_h)
    if not bands:
        return Segmentation(gray, [], angle, "blank", [], region, paper, ink)
    if len(bands) == 1:
        return Segmentation(gray, [(0, 0, W, H)], angle, "single line", bands, region, paper, ink)
    boxes = []
    for i, (s, e) in enumerate(bands):
        p = max(4, round(0.25 * (e - s))) if pad is None else pad
        lo = (bands[i - 1][1] + s) // 2 if i else 0             # never past the middle of a gap
        hi = (e + bands[i + 1][0]) // 2 if i < len(bands) - 1 else H
        by0, by1 = max(lo, s - p), min(hi, e + p)
        cols = np.where(ink[by0:by1].any(axis=0))[0]
        bx0, bx1 = (max(0, cols[0] - p), min(W, cols[-1] + 1 + p)) if len(cols) else (0, W)
        boxes.append((int(bx0), int(by0), int(bx1), int(by1)))
    return Segmentation(gray, boxes, angle, f"{len(boxes)} lines", bands, region, paper, ink)


def suspicious(seg, max_frac=SUSPICIOUS_BAND):
    """Warning text when the result looks wrong (one text band covering most of the image), else None."""
    if seg.note == "whole image (forced)" or len(seg.bands) != 1 or seg.image is None:
        return None
    s, e = seg.bands[0]
    H = seg.image.shape[0]
    if (e - s) > max_frac * H:
        return (f"Only one text line was found and it covers {100 * (e - s) / H:.0f}% of the image height; "
                "the line splitting probably failed (shadows, grid, table edge?). Try a manual crop around "
                "the writing in the sidebar.")
    return None


def clean_line_crop(crop, min_height=0.75, max_aspect=0.25, dark_col=0.6, max_trim=0.25):
    """Remove what a table / paper edge leaves at the side of a line crop, so it is not read as a letter:
    1. connected dark components that touch the left or right edge and are tall (height >= min_height x
       crop height) and thin (width <= max_aspect x their height) are painted with the paper colour;
    2. remaining border columns that are mostly dark (> dark_col of their pixels) are trimmed off,
       at most max_trim of the width per side.
    Returns a new grayscale array (the input is not changed)."""
    gray = to_gray(crop).copy()
    H, W = gray.shape
    if H < 4 or W < 4 or _is_flat(gray):
        return gray
    t, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    paper = int(np.percentile(gray, 90))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    bars = np.zeros(n, bool)
    for i in range(1, n):
        x, _, w, h, _ = stats[i]
        touches = x == 0 or x + w == W
        bars[i] = touches and h >= min_height * H and w <= max_aspect * h
    if bars.any():
        mask = cv2.dilate(bars[labels].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        gray[mask] = paper
    dark = (gray <= t).mean(axis=0)
    x0, x1, limit = 0, W, max(1, int(max_trim * W))
    while x0 < limit and dark[x0] > dark_col:
        x0 += 1
    while W - x1 < limit and dark[x1 - 1] > dark_col:
        x1 -= 1
    return gray[:, x0:x1]


def draw_region(image, seg, crop=None):
    """RGB PIL image of the input with the manual crop (blue) and the region used (green, paper)."""
    rgb = to_rgb(image)
    w = max(2, round(max(rgb.shape[:2]) / 300))
    if crop:
        cx0, cy0, cx1, cy1 = crop_region(rgb.shape, crop)
        cv2.rectangle(rgb, (cx0, cy0), (cx1 - 1, cy1 - 1), (40, 90, 230), w)
    if seg.region:
        x0, y0, x1, y1 = seg.region
        cv2.rectangle(rgb, (x0, y0), (x1 - 1, y1 - 1), (20, 170, 60), w)
    return Image.fromarray(rgb)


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
# Stroke width of IAM lines after the Part I pipeline (height 64), measured on 500 random train lines
# with stroke_width(): median 2.85 px, 10th pct 1.92, 90th 4.46, 99th 5.87.
IAM_STROKE_PX = 2.85
THICK_STROKE_PX = 5.0          # "much thicker than IAM": above about the 95th percentile


def stroke_width(gray):
    """Average stroke width in px: 2 x ink area / ink outline length (Otsu ink). 0 for a blank image."""
    gray = to_gray(gray)
    if _is_flat(gray):
        return 0.0
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    outline = sum(cv2.arcLength(c, True) for c in contours)
    return float(2 * (ink > 0).sum() / outline) if outline else 0.0


def stretch_contrast(gray, lo_pct=1, hi_pct=95):
    """Linear stretch: the lo_pct percentile (darkest ink) -> 0, the hi_pct percentile (paper) -> 255."""
    gray = to_gray(gray)
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    if _is_flat(gray) or hi - lo < 10:
        return gray.copy()
    return np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def enhance_line(line, target=IAM_STROKE_PX, thick=THICK_STROKE_PX, max_steps=3):
    """App option for the CRNN (off by default; not used in any evaluation): stretch the contrast of a
    height-64 line and, if its average stroke is much thicker than IAM (> thick px), thin it with a
    3x3 erosion of the ink (each step makes strokes about 2 px thinner), aiming at the IAM median.
    Returns (line, info) with the stroke width before and the number of erosion steps."""
    out = stretch_contrast(line)
    width, steps = stroke_width(out), 0
    if width > thick:
        steps = int(min(max_steps, max(1, round((width - target) / 2))))
        out = cv2.dilate(out, np.ones((3, 3), np.uint8), iterations=steps)  # grey dilation = thinner dark ink
    return out, {"stroke_px": round(width, 2), "thinning_steps": steps}


def crnn_input(crop, enhance=False):
    """Crop -> float32 (64, W) in [-1, 1]: Part I pipeline (margin crop, height 64, width cap 1,600,
    denoise OFF as agreed), then preprocessing.normalize. enhance=True adds enhance_line (app option)."""
    line = pp.preprocess_line(to_gray(crop), denoise_strength=None)
    if enhance:
        line, _ = enhance_line(line)
    return pp.normalize(line)


def trocr_input(crop):
    """Crop -> RGB PIL image (grayscale -> RGB, as in the IAM runs); the TrOCR processor does the rest."""
    return Image.fromarray(to_gray(crop)).convert("RGB")
