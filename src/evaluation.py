"""Evaluation helpers: CER / WER (raw and normalised), micro averages, bootstrap CIs, timing,
and saving results. No model code: models are passed in as a predict(image) callable.

Approved rules (see CLAUDE.md):
- CER = char-level Levenshtein / reference chars; WER = word-level Levenshtein / reference words
  (words split on whitespace).
- RAW text: Unicode NFC, strip, collapse whitespace runs to one space. NORMALISED: RAW + lowercase +
  remove every character that is not a letter, digit or space + collapse whitespace.
- Wikisource references only: ’ ‘ -> ' ; “ ” -> " ; – — ― -> - ; ſ -> s (both versions).
  Other out-of-vocabulary characters ($, ¢, ...) are NOT folded; they count as errors and are counted.
- Whole-page scoring (Wikisource): predicted lines joined with newline, end-of-line hyphen joined
  when a lowercase letter follows (same rule as the label cleaner), then newlines -> spaces.
- Micro averages (sum of distances / sum of reference lengths), overall and per work; 95% bootstrap
  CI (1,000 resamples over items, fixed seed).
"""
import csv
import datetime as dt
import json
import platform
import re
import statistics
import time
import unicodedata
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
VOCAB_PATH = ROOT / "dataset" / "processed" / "vocab.json"
WIKISOURCE_LABELS = ROOT / "dataset" / "wikisource" / "labels_clean.csv"

KINDS = ("pretrained", "trained from scratch", "fine-tuned")
FLAGS_EXCLUDED = ("uncertain_reading", "contains_illegible", "has_strikethrough")
SUMMARY_FIELDS = ["model", "pretrained_or_trained", "dataset", "n", "cer_raw", "wer_raw", "cer_norm",
                  "wer_norm", "ci", "time_median_s", "time_mean_s", "hardware", "date"]
FOLD_TABLE = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                            "–": "-", "—": "-", "―": "-", "ſ": "s"})
HYPHEN_JOIN_RE = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")      # same rule as scrape_wikisource.py


# ---------------------------------------------------------------- text normalisation
def normalize_raw(text):
    """NFC, collapse whitespace runs (including newlines) to one space, strip."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def normalize_norm(text):
    """RAW + lowercase + keep only letters, digits and spaces + collapse whitespace."""
    t = normalize_raw(text).lower()
    t = "".join(c for c in t if c.isalnum() or c.isspace())
    return re.sub(r"\s+", " ", t).strip()


def fold_reference(text):
    """Wikisource reference folding: curly quotes, dashes and long s to what models can output."""
    return unicodedata.normalize("NFC", text or "").translate(FOLD_TABLE)


def join_page(lines):
    """Predicted lines of one page -> one string: hyphen join at line ends, newlines -> spaces."""
    if isinstance(lines, str):
        lines = lines.split("\n")
    t = "\n".join(line.strip() for line in lines)
    t = HYPHEN_JOIN_RE.sub("", t)
    return t.replace("\n", " ")


def load_vocab(path=None):
    """Set of characters of the 79-char IAM train vocabulary, or None if the file is missing."""
    path = Path(path or VOCAB_PATH)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    chars = data.get("chars", data.get("vocab", data)) if isinstance(data, dict) else data
    if isinstance(chars, dict):
        chars = chars.keys()
    return set(chars)


def oov_count(text, vocab):
    """Number of non-space characters of text outside vocab (None if vocab is None)."""
    if vocab is None:
        return None
    return sum(1 for c in text if not c.isspace() and c not in vocab)


# ---------------------------------------------------------------- scoring
def distances(ref, pred):
    """(char_distance, ref_chars, word_distance, ref_words) for already-normalised strings."""
    rw, pw = ref.split(), pred.split()
    return Levenshtein.distance(ref, pred), len(ref), Levenshtein.distance(rw, pw), len(rw)


def score_pair(ref, pred, wikisource=False):
    """Distances of one item in both versions. For Wikisource, ref is folded and pred may be a list
    of predicted lines (joined with join_page)."""
    if wikisource:
        ref = fold_reference(ref)
        pred = join_page(pred)
    elif not isinstance(pred, str):
        pred = " ".join(pred)
    raw_ref, raw_pred = normalize_raw(ref), normalize_raw(pred)
    return {"raw": distances(raw_ref, raw_pred),
            "norm": distances(normalize_norm(raw_ref), normalize_norm(raw_pred)),
            "ref_raw": raw_ref}


def micro(rows, version, kind):
    """Micro average over rows: sum of distances / sum of reference lengths (None if empty ref)."""
    i = 0 if kind == "cer" else 2
    num = sum(r[version][i] for r in rows)
    den = sum(r[version][i + 1] for r in rows)
    return num / den if den else None


def bootstrap_ci(dists, lens, n_resamples=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of sum(dists)/sum(lens), resampling items with replacement."""
    d, n = np.asarray(dists, float), np.asarray(lens, float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    den = n[idx].sum(axis=1)
    ratios = np.divide(d[idx].sum(axis=1), den, out=np.full(n_resamples, np.nan), where=den > 0)
    lo, hi = np.nanpercentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [float(lo), float(hi)]


def aggregate(rows, n_resamples=1000, seed=0):
    """Scores of a list of scored rows: micro CER/WER raw and norm, CIs, n."""
    out = {"n": len(rows)}
    for version in ("raw", "norm"):
        for kind, i in (("cer", 0), ("wer", 2)):
            key = f"{kind}_{version}"
            out[key] = micro(rows, version, kind)
            out[f"{key}_ci"] = bootstrap_ci([r[version][i] for r in rows],
                                            [r[version][i + 1] for r in rows], n_resamples, seed)
    return out


def is_flagged(flags):
    """True if a flags string (';'-separated) or iterable has any of FLAGS_EXCLUDED."""
    if isinstance(flags, str):
        flags = [f for f in flags.split(";") if f]
    return any(f in FLAGS_EXCLUDED for f in (flags or []))


def load_wikisource_flags(path=None):
    """{(work, page_no): flags string} from labels_clean.csv."""
    csv.field_size_limit(10**8)
    with open(Path(path or WIKISOURCE_LABELS), encoding="utf-8", newline="") as f:
        return {(r["work"], str(r["page_no"])): r["flags"] for r in csv.DictReader(f)}


def evaluate(items, wikisource=False, vocab=None, n_resamples=1000, seed=0):
    """items: dicts with 'ref', 'pred' and optional 'work', 'id', 'flags' (Wikisource flags string
    from labels_clean.csv). Returns overall and per-work scores; for Wikisource also the scores
    without flagged pages. OOV reference characters (after folding) are counted, not removed."""
    rows = []
    for it in items:
        r = score_pair(it["ref"], it["pred"], wikisource)
        r["work"] = it.get("work", "all")
        r["flagged"] = is_flagged(it.get("flags", ""))
        rows.append(r)
    res = aggregate(rows, n_resamples, seed)
    works = sorted({r["work"] for r in rows})
    res["per_work"] = {w: aggregate([r for r in rows if r["work"] == w], n_resamples, seed) for w in works}
    oov = [oov_count(r["ref_raw"], vocab) for r in rows]
    res["oov_ref_chars"] = None if vocab is None else sum(oov)
    if wikisource:
        clean = [r for r in rows if not r["flagged"]]
        res["without_flagged"] = aggregate(clean, n_resamples, seed)
        res["without_flagged"]["per_work"] = {
            w: aggregate([r for r in clean if r["work"] == w], n_resamples, seed)
            for w in works if any(r["work"] == w for r in clean)}
        res["flags_excluded"] = list(FLAGS_EXCLUDED)
    return res


# ---------------------------------------------------------------- timing
def hardware_string():
    """CPU (and CUDA GPU if torch sees one) as a short string."""
    cpu = platform.processor() or platform.machine()
    s = f"{platform.system()} {platform.release()}, CPU: {cpu}"
    try:
        import torch
        if torch.cuda.is_available():
            s += f", GPU: {torch.cuda.get_device_name(0)}"
    except ImportError:
        pass
    return s


def time_predictions(predict, images):
    """Run predict(image) on each image, batch size 1, after one warm-up call on the first image
    (not timed, not returned). Model loading must happen before this call.
    Returns (predictions, timing dict with median/mean seconds per item, hardware, date)."""
    images = list(images)
    if not images:
        raise ValueError("no images to time")
    predict(images[0])                                        # warm-up
    preds, secs = [], []
    for img in images:
        t0 = time.perf_counter()
        preds.append(predict(img))
        secs.append(time.perf_counter() - t0)
    return preds, {"time_median_s": statistics.median(secs), "time_mean_s": statistics.mean(secs),
                   "n_timed": len(secs), "batch_size": 1, "warmup_calls": 1,
                   "hardware": hardware_string(), "date": dt.date.today().isoformat()}


# ---------------------------------------------------------------- saving
def _fmt_ci(ci):
    return "NA" if ci is None else f"[{ci[0]:.4f},{ci[1]:.4f}]"


def valid_kind(label):
    """True if label is one of KINDS, optionally followed by a note in parentheses,
    e.g. 'pretrained (released checkpoint, already fine-tuned on IAM by Microsoft)'."""
    m = re.fullmatch(r"(.+?)(?: \((.+)\))?", label or "")
    return bool(m) and m.group(1) in KINDS


def save_results(scores, model, dataset, pretrained_or_trained, timing=None, results_dir=None, extra=None):
    """Write results/<model>_<dataset>.json and append one row to results/summary.csv.
    extra: optional dict merged into the JSON (e.g. training settings and per-epoch log)."""
    if not valid_kind(pretrained_or_trained):
        raise ValueError(f"pretrained_or_trained must be one of {KINDS} (optionally followed by ' (note)'), "
                         f"got {pretrained_or_trained!r}")
    results_dir = Path(results_dir or RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    timing = timing or {}
    date = timing.get("date", dt.date.today().isoformat())
    payload = {"model": model, "pretrained_or_trained": pretrained_or_trained, "dataset": dataset,
               "scores": scores, "timing": timing, "date": date, **(extra or {})}
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s)
    json_path = results_dir / f"{safe(model)}_{safe(dataset)}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ci = "; ".join(f"{k} {_fmt_ci(scores.get(k + '_ci'))}" for k in ("cer_raw", "wer_raw", "cer_norm", "wer_norm"))
    row = {"model": model, "pretrained_or_trained": pretrained_or_trained, "dataset": dataset,
           "n": scores["n"], "cer_raw": scores["cer_raw"], "wer_raw": scores["wer_raw"],
           "cer_norm": scores["cer_norm"], "wer_norm": scores["wer_norm"], "ci": ci,
           "time_median_s": timing.get("time_median_s", ""), "time_mean_s": timing.get("time_mean_s", ""),
           "hardware": timing.get("hardware", ""), "date": date}
    summary = results_dir / "summary.csv"
    new = not summary.exists()
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)
    return json_path
