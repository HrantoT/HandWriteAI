"""Tesseract baseline on IAM-line (PRETRAINED, off-the-shelf OCR engine; not trained by us).

Settings (fixed, recorded in the result file): --oem 1 (LSTM), --psm 7 (single text line), -l eng.
Input: original line images at native height (128 px), grayscale only, no other preprocessing.

    python src/tesseract_baseline.py --split test [--limit N]

Writes results/tesseract_iam_line_<split>.json, appends to results/summary.csv and saves every
prediction to results/predictions/tesseract_iam_line_<split>.csv. Only --split test is evaluated
for final numbers (CLAUDE.md: IAM test is for final numbers only).
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytesseract
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation as ev  # noqa: E402

IAM_DIR = ROOT / "dataset" / "iam"
LABELS = IAM_DIR / "labels_clean.csv"
DEFAULT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
LANG = "eng"
CONFIG = "--oem 1 --psm 7"
MODEL = "tesseract"
KIND = "pretrained"


def configure_tesseract():
    """Use tesseract on PATH; otherwise TESSERACT_CMD (default: the standard Windows install)."""
    if shutil.which("tesseract") is None:
        pytesseract.pytesseract.tesseract_cmd = os.environ.get("TESSERACT_CMD", DEFAULT_CMD)
    return pytesseract.pytesseract.tesseract_cmd


def tesseract_version():
    """First line of `tesseract --version`, e.g. 'tesseract v5.5.3.20260724'."""
    out = subprocess.run([pytesseract.pytesseract.tesseract_cmd, "--version"],
                         capture_output=True, text=True, check=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def predict_line(image):
    """PIL image or path -> text (grayscale only, leading/trailing whitespace stripped)."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    text = pytesseract.image_to_string(image.convert("L"), lang=LANG, config=CONFIG)
    return text.strip()


def load_split(split, limit=None):
    """[(image file name, reference)] of the cleaned labels for one split, in file order."""
    with open(LABELS, encoding="utf-8", newline="") as f:
        rows = [(r["image_path"], r["transcription"]) for r in csv.DictReader(f) if r["split"] == split]
    return rows[:limit] if limit else rows


def run(split="test", limit=None, results_dir=None):
    configure_tesseract()
    version = tesseract_version()
    results_dir = Path(results_dir or ev.RESULTS_DIR)
    rows = load_split(split, limit)
    images = [Image.open(IAM_DIR / p).convert("L") for p, _ in rows]   # loading excluded from timing
    preds, timing = ev.time_predictions(predict_line, images)
    items = [{"ref": ref, "pred": pred, "id": p} for (p, ref), pred in zip(rows, preds)]
    scores = ev.evaluate(items, vocab=ev.load_vocab())
    dataset = f"iam_line_{split}"
    timing.update({"tesseract_version": version, "settings": {"oem": 1, "psm": 7, "lang": LANG,
                   "config": f"{CONFIG} -l {LANG}"},
                   "input": "original line images, native height 128 px, grayscale only, no other preprocessing",
                   "limit": limit})
    json_path = ev.save_results(scores, MODEL, dataset, KIND, timing, results_dir)
    pred_dir = results_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"{MODEL}_{dataset}.csv"
    with open(pred_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "reference", "prediction"])
        w.writerows((Path(p).name, ref, pred) for (p, ref), pred in zip(rows, preds))
    return scores, timing, items, json_path, pred_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    scores, timing, items, json_path, pred_path = run(a.split, a.limit)
    print(f"n={scores['n']}  CER raw {scores['cer_raw']:.4f}  WER raw {scores['wer_raw']:.4f}  "
          f"median {timing['time_median_s']:.3f} s/line")
    print(f"-> {json_path}, {pred_path}")


if __name__ == "__main__":
    main()
