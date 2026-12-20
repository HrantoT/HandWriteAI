"""Tests for the app pipeline: src/segmentation.py, src/export.py, src/prediction.py.
CPU only, no network, no model downloads, temp folders only."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import export  # noqa: E402
import prediction as pr  # noqa: E402
import segmentation as sg  # noqa: E402

WORDS = ["the quick brown fox", "jumps over the lazy", "dog and runs away"]


def page(n_lines, h=420, w=760, rows=None, noise=False, seed=0):
    """White page with n_lines of text-like ink (Hershey script font), dark grey ink."""
    img = np.full((h, w), 235, np.uint8)
    rows = rows or [90 + 130 * i for i in range(n_lines)]
    for i, y in enumerate(rows[:n_lines]):
        cv2.putText(img, WORDS[i % 3], (40, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 40, 3, cv2.LINE_AA)
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(int) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        for y, x in rng.integers(0, [h, w], (25, 2)):          # isolated specks
            img[y, x] = 30
    return img, rows[:n_lines]


class Segmentation(unittest.TestCase):
    def test_three_lines_in_reading_order(self):
        for method in ("adaptive", "otsu"):
            for noise in (False, True):
                img, rows = page(3, noise=noise)
                seg = sg.segment(img, method=method)
                self.assertEqual(len(seg.boxes), 3, (method, noise, seg.boxes))
                ys = [y0 for _, y0, _, _ in seg.boxes]
                self.assertEqual(ys, sorted(ys))
                for (x0, y0, x1, y1), base in zip(seg.boxes, rows):     # baseline row inside its box
                    self.assertLess(y0, base - 15)
                    self.assertGreater(y1, base)
                    self.assertLess(x0, 45)
                for a, b in zip(seg.boxes, seg.boxes[1:]):              # no overlap between lines
                    self.assertLessEqual(a[3], b[1])
                self.assertEqual(len(seg.crops), 3)
                self.assertEqual(seg.note, "3 lines")

    def test_detached_descenders_merge_into_their_line(self):
        img, rows = page(3)
        for base in rows:                                    # thin tail marks with a gap below each line
            for x in range(60, 600, 90):
                cv2.line(img, (x, base + 9), (x + 6, base + 16), 40, 3)
        seg = sg.segment(img)
        self.assertEqual(len(seg.boxes), 3, seg.boxes)
        for (_, y0, _, y1), base in zip(seg.boxes, rows):
            self.assertLess(y0, base - 15)
            self.assertGreaterEqual(y1, base + 16)

    def test_merge_thin_bands(self):
        self.assertEqual(sg.merge_thin_bands([(10, 50), (53, 60), (100, 140), (300, 304)]),
                         [(10, 60), (100, 140)])            # tail merged, far speck row dropped
        self.assertEqual(sg.merge_thin_bands([(0, 5)]), [(0, 5)])

    def test_single_band_is_whole_image(self):
        img, _ = page(1, h=160, rows=[100])
        seg = sg.segment(img)
        self.assertEqual(seg.boxes, [(0, 0, img.shape[1], img.shape[0])])
        self.assertEqual(seg.note, "single line")

    def test_blank_image_is_clean(self):
        for img in (np.full((300, 500), 255, np.uint8), np.full((300, 500), 128, np.uint8),
                    Image.new("RGB", (64, 32), "white")):
            seg = sg.segment(img, deskew=True)
            self.assertEqual(seg.boxes, [])
            self.assertEqual(seg.crops, [])
            self.assertEqual(seg.note, "blank")
            sg.draw_boxes(seg)                                         # still drawable

    def test_forced_single_line_and_input_types(self):
        img, _ = page(3)
        seg = sg.segment(Image.fromarray(img).convert("RGBA"), single_line=True)
        self.assertEqual(seg.boxes, [(0, 0, img.shape[1], img.shape[0])])
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        self.assertEqual(len(sg.segment(rgb).boxes), 3)

    def test_deskew_keeps_three_lines(self):
        img, _ = page(3)
        h, w = img.shape
        rot = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 3, 1.0), (w, h),
                             borderValue=235)
        seg = sg.segment(rot, deskew=True)
        self.assertAlmostEqual(abs(seg.angle), 3, delta=0.6)
        self.assertEqual(len(seg.boxes), 3)

    def test_model_inputs(self):
        img, _ = page(3)
        crop = sg.segment(img).crops[0]
        x = sg.crnn_input(crop)
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.shape[0], 64)
        self.assertLessEqual(x.shape[1], 1600)
        self.assertGreaterEqual(x.min(), -1.0)
        self.assertLessEqual(x.max(), 1.0)
        wide = np.full((40, 6000), 235, np.uint8)
        wide[15:25, 100:5900] = 30
        self.assertEqual(sg.crnn_input(wide).shape, (64, 1600))        # width cap, height kept
        t = sg.trocr_input(crop)
        self.assertEqual(t.mode, "RGB")
        self.assertEqual(t.size, (crop.shape[1], crop.shape[0]))
        draw = sg.draw_boxes(sg.segment(img))
        self.assertEqual(draw.size, (img.shape[1], img.shape[0]))


class Export(unittest.TestCase):
    def test_pdf_bytes(self):
        pdf, replaced = export.make_pdf("Hello world .\n\nA second line, “quoted” – with a dash.\n" + "word " * 400)
        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertEqual(replaced, 0)

    def test_pdf_empty_and_unsupported_characters(self):
        self.assertTrue(export.make_pdf("")[0].startswith(b"%PDF"))
        text, missing = export.fit_to_font("a\u2019b\U0001F600", {ord(c) for c in "ab'"})
        self.assertEqual((text, missing), ("a'b?", 1))
        self.assertTrue(export.make_pdf("<b>not markup</b> & \U0001F600")[0].startswith(b"%PDF"))

    def test_txt_utf8(self):
        self.assertEqual(export.text_bytes("caf\u00e9"), "caf\u00e9\n".encode("utf-8"))
        self.assertEqual(export.text_bytes(""), b"")


class Recognizers(unittest.TestCase):
    def test_crnn_missing_checkpoint_message(self):
        with self.assertRaises(pr.RecognizerUnavailable) as e:
            pr.CRNNRecognizer(checkpoint=Path(tempfile.gettempdir()) / "no_such_dir" / "best.pt")
        self.assertIn("models/crnn/best.pt", str(e.exception))

    def test_crnn_tiny_checkpoint_predicts(self):
        import crnn
        import training
        vocab = list(" abc")
        cfg = {"cnn": [(8, (2, 2)), (8, (2, 2)), (8, (2, 1)), (8, (2, 1)), (8, (2, 1)), (8, (2, 1))],
               "hidden": 8, "layers": 1, "dropout": 0.0, "limit": None}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save({"model": training.make_model(cfg, len(vocab) + 1).state_dict(), "config": cfg,
                        "epoch": 3, "best_cer": 0.5}, tmp / "best.pt")
            (tmp / "vocab.json").write_text('[" ", "a", "b", "c"]', encoding="utf-8")
            rec = pr.CRNNRecognizer(tmp / "best.pt", tmp / "vocab.json", device="cpu")
            img, _ = page(1, h=160, rows=[100])
            out = rec.predict(img)
            self.assertIsInstance(out, str)
            self.assertTrue(set(out) <= set(vocab))
            self.assertIsInstance(rec.predict(np.full((10, 3), 255, np.uint8)), str)   # tiny crop
            self.assertEqual(rec.info["epoch"], 3)
        self.assertTrue(crnn)

    def test_tesseract_missing_binary_message(self):
        import tesseract_baseline as tb
        with mock.patch.object(tb, "configure_tesseract", return_value="no_such_tesseract.exe"), \
             mock.patch.object(tb, "tesseract_version", side_effect=FileNotFoundError("missing")):
            with self.assertRaises(pr.RecognizerUnavailable) as e:
                pr.TesseractRecognizer()
        self.assertIn("Tesseract binary not found", str(e.exception))


if __name__ == "__main__":
    unittest.main()
