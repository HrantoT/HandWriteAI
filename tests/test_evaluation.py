"""Tests for src/evaluation.py with hand-computed examples (no models, no network)."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluation as ev  # noqa: E402


def one(ref, pred, wikisource=False):
    return ev.evaluate([{"ref": ref, "pred": pred}], wikisource=wikisource)


class Scores(unittest.TestCase):
    def test_empty_prediction(self):
        r = one("the cat", "")                      # 7 deletions / 7 chars, 2 deletions / 2 words
        self.assertEqual((r["cer_raw"], r["wer_raw"], r["cer_norm"], r["wer_norm"]), (1.0, 1.0, 1.0, 1.0))

    def test_perfect_prediction(self):
        r = one("Hello, World!", "Hello, World!")
        self.assertEqual((r["cer_raw"], r["wer_raw"], r["cer_norm"], r["wer_norm"]), (0.0, 0.0, 0.0, 0.0))

    def test_one_substitution(self):
        r = one("the cat sat", "the bat sat")      # 1 char of 11, 1 word of 3
        self.assertAlmostEqual(r["cer_raw"], 1 / 11)
        self.assertAlmostEqual(r["wer_raw"], 1 / 3)

    def test_raw_vs_normalised(self):
        # raw: "Hello, world" vs "hello world": H->h and deleted "," = 2 of 12; "Hello," vs "hello" = 1 word of 2
        r = one("Hello,  world\n", "hello world")
        self.assertAlmostEqual(r["cer_raw"], 2 / 12)
        self.assertEqual(r["wer_raw"], 0.5)
        self.assertEqual((r["cer_norm"], r["wer_norm"]), (0.0, 0.0))

    def test_micro_average(self):
        # distances 1 and 2 over reference lengths 10 and 2 -> 3/12, not mean(0.1, 1.0)
        r = ev.evaluate([{"ref": "abcdefghij", "pred": "abcdefghiX", "work": "A"},
                         {"ref": "ab", "pred": "", "work": "B"}])
        self.assertAlmostEqual(r["cer_raw"], 3 / 12)
        self.assertAlmostEqual(r["per_work"]["A"]["cer_raw"], 0.1)
        self.assertEqual(r["per_work"]["B"]["cer_raw"], 1.0)
        self.assertEqual(r["n"], 2)


class Wikisource(unittest.TestCase):
    def test_hyphen_join(self):
        self.assertEqual(ev.join_page(["a long sen-", "tence here"]), "a long sentence here")
        self.assertEqual(ev.join_page(["Anglo-", "Saxon king"]), "Anglo- Saxon king")   # capital: no join
        r = one("a long sentence here", ["a long sen-", "tence here"], wikisource=True)
        self.assertEqual(r["cer_raw"], 0.0)

    def test_folding(self):
        self.assertEqual(ev.fold_reference("‘Tis “paſs” – it’s—so―"),
                         "'Tis \"pass\" - it's-so-")
        r = one("it’s paſs", ["it's pass"], wikisource=True)
        self.assertEqual(r["cer_raw"], 0.0)

    def test_folding_only_for_wikisource(self):
        r = one("paſs", "pass")                         # IAM-style item: no folding -> 1 of 4
        self.assertAlmostEqual(r["cer_raw"], 1 / 4)

    def test_dollar_not_folded_and_counted(self):
        vocab = set("0123456789 ")
        r = ev.evaluate([{"ref": "$5", "pred": ["5"]}], wikisource=True, vocab=vocab)
        self.assertAlmostEqual(r["cer_raw"], 1 / 2)
        self.assertEqual(r["oov_ref_chars"], 1)

    def test_flagged_page_filtering(self):
        items = [{"ref": "abcd", "pred": ["abcd"], "work": "W", "flags": ""},
                 {"ref": "abcd", "pred": ["abXd"], "work": "W", "flags": "uncertain_reading"},
                 {"ref": "abcd", "pred": ["XXcd"], "work": "W", "flags": "glued_words;has_strikethrough"},
                 {"ref": "abcd", "pred": ["abcd"], "work": "V", "flags": "glued_words"}]
        r = ev.evaluate(items, wikisource=True)
        self.assertEqual(r["n"], 4)
        self.assertAlmostEqual(r["cer_raw"], 3 / 16)
        self.assertEqual(r["without_flagged"]["n"], 2)
        self.assertEqual(r["without_flagged"]["cer_raw"], 0.0)
        self.assertEqual(set(r["without_flagged"]["per_work"]), {"W", "V"})

    def test_load_flags(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "labels_clean.csv"
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["work", "page_no", "text", "flags"])
                w.writerow(["W", "3", "x", "contains_illegible"])
            flags = ev.load_wikisource_flags(p)
        self.assertTrue(ev.is_flagged(flags[("W", "3")]))
        self.assertFalse(ev.is_flagged("glued_words;many_non_ascii"))


class Bootstrap(unittest.TestCase):
    def test_ci_fixed_seed(self):
        dists, lens = [0, 1, 2, 3, 0, 5], [10, 10, 10, 10, 10, 10]
        a = ev.bootstrap_ci(dists, lens, seed=0)
        b = ev.bootstrap_ci(dists, lens, seed=0)
        self.assertEqual(a, b)                          # reproducible
        self.assertLessEqual(a[0], 11 / 60)
        self.assertGreaterEqual(a[1], 11 / 60)          # contains the point estimate
        self.assertNotEqual(a, ev.bootstrap_ci(dists, lens, seed=1))

    def test_ci_constant_rate(self):
        self.assertEqual(ev.bootstrap_ci([1, 2, 3], [10, 20, 30], seed=0), [0.1, 0.1])


class TimingAndSaving(unittest.TestCase):
    def test_timing_warmup_once(self):
        calls = []
        preds, t = ev.time_predictions(lambda img: calls.append(img) or img.upper(), ["a", "b", "c"])
        self.assertEqual(calls, ["a", "a", "b", "c"])  # one warm-up call first
        self.assertEqual(preds, ["A", "B", "C"])
        self.assertEqual((t["n_timed"], t["batch_size"]), (3, 1))
        self.assertTrue(t["hardware"] and t["date"])

    def test_save_results(self):
        scores = one("the cat sat", "the bat sat")
        with tempfile.TemporaryDirectory() as d:
            ev.save_results(scores, "crnn", "iam_test", "trained from scratch",
                            timing={"time_median_s": 0.1, "time_mean_s": 0.2, "hardware": "cpu", "date": "2026-12-19"},
                            results_dir=d)
            ev.save_results(scores, "trocr", "iam_test", "pretrained", results_dir=d)
            with self.assertRaises(ValueError):
                ev.save_results(scores, "x", "iam_test", "pre-trained", results_dir=d)
            data = json.loads((Path(d) / "crnn_iam_test.json").read_text(encoding="utf-8"))
            with open(Path(d) / "summary.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(data["pretrained_or_trained"], "trained from scratch")
        self.assertEqual(list(rows[0]), ev.SUMMARY_FIELDS)
        self.assertEqual([r["model"] for r in rows], ["crnn", "trocr"])
        self.assertEqual(rows[0]["n"], "1")


class Kinds(unittest.TestCase):
    def test_kind_with_note(self):
        self.assertTrue(ev.valid_kind("pretrained"))
        self.assertTrue(ev.valid_kind("pretrained (released checkpoint, already fine-tuned on IAM by Microsoft)"))
        self.assertTrue(ev.valid_kind("fine-tuned (from microsoft/trocr-base-stage1)"))
        for bad in ("pre-trained", "pretrained (", "pretrained note", "pretrained ()", "", None):
            self.assertFalse(ev.valid_kind(bad), bad)


if __name__ == "__main__":
    unittest.main()
