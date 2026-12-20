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


def write_lines(img, rows, color, x=60):
    words = ["the quick brown fox jumps", "over the lazy dog today"]
    for i, y in enumerate(rows):
        cv2.putText(img, words[i % 2], (x, y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, color, 3, cv2.LINE_AA)


def textured_photo(seed=0, H=1400, W=1000):
    """Like failing photo (a): white paper with texture, a soft hand shadow over the lower page, a darker
    right side, a dark table edge along the top (25 px) and left (20 px), 2 lines near the top."""
    rng = np.random.default_rng(seed)
    paper = 226 + cv2.GaussianBlur(rng.normal(0, 22, (H, W)), (0, 0), 1.5)
    yy, xx = np.mgrid[0:H, 0:W]
    shade = 1 - 0.30 * np.clip((xx / W - 0.5) / 0.5, 0, 1)
    blob = ((xx - 0.65 * W) / (0.45 * W)) ** 2 + ((yy - 0.8 * H) / (0.35 * H)) ** 2
    shade *= 1 - 0.40 * (1 / (1 + np.exp((blob - 1) * 12)))
    img = np.clip(paper * shade, 0, 255).astype(np.uint8)
    img[:25, :] = 40
    img[:, :20] = 40
    rows = [190, 310]
    write_lines(img, rows, 55)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), rows


def grid_photo(seed=0, H=1200, W=900):
    """Like failing photo (b): squared paper (light-blue grid) on a dark wood-grain table, 2 lines of
    dark-blue pen near the top. Returns (RGB image, text baselines in image rows, paper box)."""
    rng = np.random.default_rng(seed)
    grain = 55 + 30 * np.sin(np.arange(H)[:, None] / 3.0 + rng.normal(0, 1.5, (H, 1))) + rng.normal(0, 18, (H, W))
    grain = cv2.GaussianBlur(grain, (0, 0), 1.0)
    img = np.clip(np.stack([grain * 1.1, grain, grain * 0.85], -1), 0, 255).astype(np.uint8)
    px0, py0, px1, py1 = 70, 60, W - 60, H - 50
    page = np.full((py1 - py0, px1 - px0, 3), (242, 241, 236), np.uint8)
    for x in range(10, page.shape[1], 26):
        cv2.line(page, (x, 0), (x, page.shape[0]), (165, 198, 236), 2)
    for y in range(10, page.shape[0], 26):
        cv2.line(page, (0, y), (page.shape[1], y), (165, 198, 236), 2)
    img[py0:py1, px0:px1] = np.clip(page.astype(int) + rng.normal(0, 4, page.shape), 0, 255).astype(np.uint8)
    rows = [py0 + 120, py0 + 230]
    write_lines(img, rows, (35, 40, 95), x=px0 + 40)
    return img, rows, (px0, py0, px1, py1)


class PhotoSegmentation(unittest.TestCase):
    """Synthetic versions of the two failing phone photos."""

    def assert_two_lines(self, seg, rows, offset_y=0):
        self.assertEqual(len(seg.boxes), 2, (seg.note, seg.bands))
        self.assertLess(seg.boxes[0][1], seg.boxes[1][1])                    # reading order
        for (_, y0, _, y1), base in zip(seg.boxes, rows):
            self.assertLess(y0 + offset_y, base - 15)                         # box holds its line
            self.assertGreater(y1 + offset_y, base)
            self.assertLess(y1 - y0, 150)                                     # a line, not the page

    def test_textured_white_page_two_lines(self):
        img, rows = textured_photo()
        seg = sg.segment(img)
        self.assert_two_lines(seg, rows, seg.region[1])
        self.assertIsNone(sg.suspicious(seg))

    def test_textured_page_needs_background_normalisation(self):
        img, _ = textured_photo()
        self.assertNotEqual(len(sg.segment(img, normalize=False).boxes), 2)

    def test_table_edge_removed_as_long_line_without_paper_crop(self):
        img, rows = textured_photo()
        self.assert_two_lines(sg.segment(img, detect_paper=False), rows)
        self.assertEqual(len(sg.segment(img, detect_paper=False, remove_lines=False).boxes), 3)

    def test_grid_paper_on_dark_table_two_lines(self):
        img, rows, (px0, py0, px1, py1) = grid_photo()
        seg = sg.segment(img)
        self.assertTrue(seg.paper)
        x0, y0, x1, y1 = seg.region
        self.assertTrue(px0 <= x0 < px0 + 30 and py0 <= y0 < py0 + 30 and px1 - 30 < x1 <= px1
                        and py1 - 30 < y1 <= py1, seg.region)                 # table cropped away
        self.assert_two_lines(seg, rows, y0)

    def test_grid_needs_colour_filter_and_paper_detection(self):
        img, _, _ = grid_photo()
        no_colour = sg.segment(img, ignore_light_colour=False)
        self.assertNotEqual(len(no_colour.boxes), 2)
        self.assertIsNotNone(sg.suspicious(no_colour))                         # one band over the page
        self.assertNotEqual(len(sg.segment(img, detect_paper=False).boxes), 2)

    def test_colour_filter_keeps_dark_blue_and_black_pen(self):
        rgb = np.full((60, 300, 3), 242, np.uint8)
        rgb[:, 20:30] = (165, 198, 236)                                       # light-blue grid
        rgb[:, 100:110] = (35, 40, 95)                                         # dark-blue pen
        rgb[:, 200:210] = (30, 30, 30)                                         # black pen
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ink = sg.ink_mask(gray, rgb=rgb, remove_lines=False)
        self.assertFalse(ink[:, 20:30].any())
        self.assertTrue(ink[:, 100:110].all() and ink[:, 200:210].all())
        light = sg.light_colour_mask(rgb, sg.normalise_background(gray))
        self.assertTrue(light[:, 20:30].all())                                # grid: coloured, not dark
        self.assertFalse(light[:, 100:110].any() or light[:, 200:210].any() or light[:, 150:190].any())

    def test_manual_crop(self):
        img, rows = textured_photo()
        H, W = img.shape[:2]
        seg = sg.segment(img, crop=(0.0, 0.0, 1.0, 0.4), detect_paper=False)
        self.assertEqual(seg.region, (0, 0, W, round(0.4 * H)))
        self.assert_two_lines(seg, rows)
        bottom = sg.segment(img, crop=(0.1, 0.5, 0.9, 1.0))                    # blank, shadowed part
        self.assertEqual((bottom.boxes, bottom.note), ([], "blank"))
        self.assertEqual(bottom.region[:2], (round(0.1 * W), round(0.5 * H)))
        self.assertEqual(sg.draw_region(img, seg, (0.0, 0.0, 1.0, 0.4)).size, (W, H))

    def test_suspicious_warning_for_one_huge_box(self):
        gray = np.full((1000, 600), 255, np.uint8)
        huge = sg.Segmentation(gray, [(0, 0, 600, 1000)], note="single line", bands=[(50, 900)])
        self.assertIn("manual crop", sg.suspicious(huge))
        small = sg.Segmentation(gray, [(0, 0, 600, 1000)], note="single line", bands=[(400, 480)])
        self.assertIsNone(sg.suspicious(small))                               # a real single line
        forced = sg.Segmentation(gray, [(0, 0, 600, 1000)], note="whole image (forced)", bands=[(0, 1000)])
        self.assertIsNone(sg.suspicious(forced))
        two = sg.Segmentation(gray, [(0, 0, 600, 500), (0, 500, 600, 1000)], note="2 lines",
                              bands=[(0, 480), (520, 1000)])
        self.assertIsNone(sg.suspicious(two))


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


def line_crop(bar=None, bar_w=8, border=0):
    """Synthetic line crop: 'Hello world .' on paper, optional dark bar touching an edge."""
    img = np.full((80, 420), 238, np.uint8)
    cv2.putText(img, "Hello world .", (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 35, 3, cv2.LINE_AA)
    if bar == "left":
        img[:, :bar_w] = 25
    elif bar == "right":
        img[:, -bar_w:] = 25
    if border:
        img[:, :border] = 20
        img[:, -border:] = 20
    return img


class CropCleanup(unittest.TestCase):
    def text_ink(self, img, x0=30, x1=400):
        return int((img[:, x0:x1] < 128).sum())

    def test_left_edge_bar_removed_text_kept(self):
        clean_ref = line_crop()
        out = sg.clean_line_crop(line_crop("left"))
        self.assertEqual(out.shape, clean_ref.shape)                          # painted, nothing trimmed
        self.assertEqual(int((out[:, :12] < 128).sum()), 0)                   # bar gone
        self.assertEqual(self.text_ink(out), self.text_ink(clean_ref))        # text unchanged
        np.testing.assert_array_equal(out[:, 14:], clean_ref[:, 14:])

    def test_right_edge_bar_removed(self):
        out = sg.clean_line_crop(line_crop("right"))
        self.assertEqual(int((out[:, -12:] < 128).sum()), 0)
        self.assertEqual(self.text_ink(out), self.text_ink(line_crop()))

    def test_wide_dark_border_trimmed(self):
        out = sg.clean_line_crop(line_crop(border=30))                       # too wide for a "bar"
        self.assertLess(out.shape[1], 420)
        self.assertLess((out[:, :3] < 128).mean(), 0.6)
        self.assertLess((out[:, -3:] < 128).mean(), 0.6)
        self.assertEqual(int((out < 128).sum()), self.text_ink(line_crop()))  # all text ink still there

    def test_letters_and_short_marks_kept(self):
        clean = line_crop()
        np.testing.assert_array_equal(sg.clean_line_crop(clean), clean)      # nothing to remove
        img = clean.copy()
        img[30:50, :6] = 25                                                   # short mark at the edge
        np.testing.assert_array_equal(sg.clean_line_crop(img), img)           # not tall enough: kept
        blank = np.full((40, 100), 240, np.uint8)
        np.testing.assert_array_equal(sg.clean_line_crop(blank), blank)

    def test_segmentation_crops_are_cleaned(self):
        img, _ = page(3)
        img[:, :10] = 25                                                      # table edge down the side
        seg = sg.segment(img, detect_paper=False, remove_lines=False, single_line=True)
        self.assertTrue((seg.raw_crops[0][:, :5] < 128).all())
        self.assertFalse((seg.crops[0][:, :12] < 128).any())


class TidySpacing(unittest.TestCase):
    def test_space_before_punctuation_removed(self):
        self.assertEqual(export.tidy_spacing("Hello world . It is , as you say ; fine : yes ! no ?"),
                         "Hello world. It is, as you say; fine: yes! no?")
        self.assertEqual(export.tidy_spacing("a  .\nb\t,"), "a.\nb,")                # tabs, line breaks kept
        self.assertEqual(export.tidy_spacing("don't stop - ( yes ) \" q \""), "don't stop - ( yes ) \" q \"")
        self.assertEqual(export.tidy_spacing(""), "")
        self.assertEqual(export.tidy_spacing(None), "")


def stroke_line(k=0, faded=True):
    """Synthetic line: thin text, thickened with a k x k min filter (OpenCV 5 putText ignores thickness),
    optionally faded to low contrast (ink ~156, paper ~234)."""
    img = np.full((90, 700), 235, np.uint8)
    cv2.putText(img, "minimum hello", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 40, 2, cv2.LINE_AA)
    if k:
        img = cv2.erode(img, np.ones((k, k), np.uint8))
    return (img * 0.4 + 140).astype(np.uint8) if faded else img


class EnhanceLine(unittest.TestCase):
    def line(self, k):
        import preprocessing as pp
        return pp.preprocess_line(stroke_line(k), denoise_strength=None)

    def test_contrast_stretched_normal_strokes_not_thinned(self):
        line = self.line(0)
        self.assertGreater(line.min(), 120)                                   # faded input
        out, info = sg.enhance_line(line)
        self.assertEqual((out.min(), out.max()), (0, 255))                    # full range after stretch
        self.assertEqual(info["thinning_steps"], 0)
        self.assertLess(info["stroke_px"], sg.THICK_STROKE_PX)
        self.assertEqual(out.shape, line.shape)

    def test_thick_strokes_thinned_towards_iam(self):
        line = self.line(5)
        before = sg.stroke_width(line)
        self.assertGreater(before, sg.THICK_STROKE_PX)
        out, info = sg.enhance_line(line)
        self.assertGreater(info["thinning_steps"], 0)
        after = sg.stroke_width(out)
        self.assertLess(after, sg.THICK_STROKE_PX)
        self.assertLess(abs(after - sg.IAM_STROKE_PX), abs(before - sg.IAM_STROKE_PX))
        self.assertGreater(int((out < 128).sum()), 500)                       # text still there

    def test_blank_and_flat_lines_unchanged(self):
        blank = np.full((64, 200), 240, np.uint8)
        out, info = sg.enhance_line(blank)
        np.testing.assert_array_equal(out, blank)
        self.assertEqual(info, {"stroke_px": 0.0, "thinning_steps": 0})

    def test_crnn_input_off_by_default(self):
        crop = stroke_line(5)
        import preprocessing as pp
        np.testing.assert_array_equal(sg.crnn_input(crop),
                                      pp.normalize(pp.preprocess_line(crop, denoise_strength=None)))
        self.assertFalse(np.array_equal(sg.crnn_input(crop), sg.crnn_input(crop, enhance=True)))


class AppOptions(unittest.TestCase):
    def test_options_caption(self):
        self.assertEqual(export.options_on(), ["otsu threshold"])
        on = export.options_on(beam=True, tidy=True, ignore_colour=True, detect_paper=True,
                               method="adaptive", crop=(0, 0, 0.5, 1))
        self.assertEqual(on, ["beam search (4 beams)", "tidy spacing before punctuation (display only)",
                              "ignore light-coloured grid/ruling", "find the paper", "manual crop",
                              "adaptive threshold"])
        self.assertEqual(export.options_on(single_line=True, ignore_colour=True, deskew=True),
                         ["whole image as one line"])                          # page options do not apply
        self.assertIn("enhance contrast / thin thick strokes", export.options_on(enhance=True))

    def test_trocr_is_default_model(self):
        import ast
        tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"))
        models = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                      and getattr(n.targets[0], "id", "") == "MODELS")
        first_label, first_value = models.keys[0].value, models.values[0].elts[0].value
        self.assertEqual(first_label, "TrOCR base handwritten (pretrained)")
        self.assertEqual(first_value, "trocr")

    def test_trocr_beam_search_app_only(self):
        rec = pr.TrOCRRecognizer.__new__(pr.TrOCRRecognizer)
        rec.device = torch.device("cpu")
        rec.processor = mock.Mock()
        rec.processor.return_value.pixel_values = torch.zeros(1, 3, 8, 8)
        rec.processor.batch_decode.return_value = [" hi "]
        rec.model = mock.Mock()
        rec.model.generate.return_value = torch.zeros(1, 2, dtype=torch.long)
        img = np.full((20, 60), 255, np.uint8)
        self.assertEqual(rec.predict(img), "hi")
        self.assertEqual(rec.model.generate.call_args.kwargs["num_beams"], 1)     # default = greedy
        rec.predict(img, num_beams=4)
        self.assertEqual(rec.model.generate.call_args.kwargs["num_beams"], 4)
        self.assertEqual(pr.TROCR_GEN["num_beams"], 1)                            # shared constant untouched
        import trocr_finetune as tf
        self.assertEqual(tf.GEN.get("num_beams", 1), 1)                           # evaluation stays greedy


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
