"""Tests for src/tesseract_baseline.py. pytesseract is mocked: Tesseract is never called."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tesseract_baseline as tb  # noqa: E402


class PredictLine(unittest.TestCase):
    def test_strips_and_uses_fixed_settings(self):
        img = Image.new("RGB", (40, 128), "white")
        with mock.patch.object(tb.pytesseract, "image_to_string", return_value="  hello world \n\x0c") as m:
            self.assertEqual(tb.predict_line(img), "hello world")
        (arg,), kw = m.call_args
        self.assertEqual(arg.mode, "L")                         # grayscale only
        self.assertEqual(arg.size, (40, 128))                   # native size, no resize
        self.assertEqual(kw, {"lang": "eng", "config": "--oem 1 --psm 7"})

    def test_empty_output(self):
        with mock.patch.object(tb.pytesseract, "image_to_string", return_value=" \n"):
            self.assertEqual(tb.predict_line(Image.new("L", (10, 10))), "")


class Configure(unittest.TestCase):
    def test_env_var_used_when_not_on_path(self):
        with mock.patch.object(tb.shutil, "which", return_value=None), \
             mock.patch.dict(tb.os.environ, {"TESSERACT_CMD": r"D:\t\tesseract.exe"}), \
             mock.patch.object(tb.pytesseract.pytesseract, "tesseract_cmd", "tesseract"):
            self.assertEqual(tb.configure_tesseract(), r"D:\t\tesseract.exe")

    def test_default_when_not_on_path_and_no_env(self):
        env = {k: v for k, v in tb.os.environ.items() if k != "TESSERACT_CMD"}
        with mock.patch.object(tb.shutil, "which", return_value=None), \
             mock.patch.dict(tb.os.environ, env, clear=True), \
             mock.patch.object(tb.pytesseract.pytesseract, "tesseract_cmd", "tesseract"):
            self.assertEqual(tb.configure_tesseract(), tb.DEFAULT_CMD)


class CliWiring(unittest.TestCase):
    def test_cli_writes_json_summary_and_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "images").mkdir()
            labels = tmp / "labels_clean.csv"
            rows = [("images/test_00000.png", "the cat", "test"), ("images/test_00001.png", "a dog", "test"),
                    ("images/test_00002.png", "x y", "test"), ("images/train_00000.png", "no", "train")]
            with open(labels, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["image_path", "transcription", "split"])
                w.writerows(rows)
            for p, _, _ in rows:
                Image.new("L", (30, 128), 255).save(tmp / p)
            outputs = iter(["warm-up\n", "the cat ", " a dig\n"])  # warm-up, then 2 timed calls
            fake_version = mock.Mock(stdout="tesseract v5.5.3.20260724\n leptonica\n", stderr="")
            with mock.patch.object(tb, "IAM_DIR", tmp), mock.patch.object(tb, "LABELS", labels), \
                 mock.patch.object(tb.ev, "RESULTS_DIR", tmp / "results"), \
                 mock.patch.object(tb.shutil, "which", return_value="tesseract"), \
                 mock.patch.object(tb.subprocess, "run", return_value=fake_version), \
                 mock.patch.object(tb.pytesseract, "image_to_string", side_effect=lambda *a, **k: next(outputs)) as m, \
                 mock.patch("builtins.print"):
                tb.main(["--split", "test", "--limit", "2"])
            self.assertEqual(m.call_count, 3)                    # 1 warm-up + 2 timed
            res = json.loads((tmp / "results" / "tesseract_iam_line_test.json").read_text(encoding="utf-8"))
            self.assertEqual((res["model"], res["pretrained_or_trained"], res["dataset"]),
                             ("tesseract", "pretrained", "iam_line_test"))
            self.assertEqual(res["scores"]["n"], 2)
            self.assertAlmostEqual(res["scores"]["cer_raw"], 1 / 12)   # 'a dig' vs 'a dog'
            self.assertEqual(res["timing"]["tesseract_version"], "tesseract v5.5.3.20260724")
            self.assertEqual(res["timing"]["settings"], {"oem": 1, "psm": 7, "lang": "eng",
                                                         "config": "--oem 1 --psm 7 -l eng"})
            with open(tmp / "results" / "summary.csv", encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 1)
            with open(tmp / "results" / "predictions" / "tesseract_iam_line_test.csv", encoding="utf-8") as f:
                preds = list(csv.reader(f))
            self.assertEqual(preds, [["image_file", "reference", "prediction"],
                                     ["test_00000.png", "the cat", "the cat"],
                                     ["test_00001.png", "a dog", "a dig"]])


if __name__ == "__main__":
    unittest.main()
