"""Tests for src/merge_results.py (temp files only)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import merge_results as mr  # noqa: E402
from evaluation import SUMMARY_FIELDS  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SUMMARY_FIELDS})


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


TESS = {"model": "tesseract", "dataset": "iam_line_test", "cer_raw": "0.56", "ci": "cer_raw [0.55,0.57]; wer_raw [0.9,0.92]"}
TROCR = {"model": "trocr_base_handwritten", "dataset": "iam_line_test", "cer_raw": "0.05",
         "pretrained_or_trained": "pretrained (released checkpoint, already fine-tuned on IAM by Microsoft)"}


class Merge(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.tmp = Path(self.d.name)
        self.target, self.src = self.tmp / "summary.csv", self.tmp / "downloaded.csv"

    def tearDown(self):
        self.d.cleanup()

    def test_no_duplicates_and_new_rows_appended(self):
        write(self.target, [TESS])
        write(self.src, [dict(TESS, cer_raw="0.99"), TROCR])       # Colab copy also holds tesseract
        self.assertEqual(mr.merge(self.src, self.target), (1, 0, 1))
        rows = read(self.target)
        self.assertEqual([(r["model"], r["cer_raw"]) for r in rows],
                         [("tesseract", "0.56"), ("trocr_base_handwritten", "0.05")])
        self.assertEqual(rows[1]["pretrained_or_trained"], TROCR["pretrained_or_trained"])
        self.assertEqual(rows[0]["ci"], TESS["ci"])
        self.assertEqual(mr.merge(self.src, self.target), (0, 0, 2))  # idempotent
        self.assertEqual(len(read(self.target)), 2)

    def test_same_model_other_dataset_is_new(self):
        write(self.target, [TESS])
        write(self.src, [dict(TESS, dataset="wikisource")])
        self.assertEqual(mr.merge(self.src, self.target), (1, 0, 0))

    def test_replace(self):
        write(self.target, [TESS, TROCR])
        write(self.src, [dict(TESS, cer_raw="0.50")])
        self.assertEqual(mr.merge(self.src, self.target, replace=True), (0, 1, 0))
        self.assertEqual([r["cer_raw"] for r in read(self.target)], ["0.50", "0.05"])

    def test_missing_target_is_created(self):
        write(self.src, [TROCR])
        mr.main([str(self.src), "--target", str(self.tmp / "new" / "summary.csv")])
        self.assertEqual(len(read(self.tmp / "new" / "summary.csv")), 1)


if __name__ == "__main__":
    unittest.main()
