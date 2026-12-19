"""Tests for src/crnn.py and src/training.py: CPU only, no network, temp folders only."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import crnn  # noqa: E402
import training as tr  # noqa: E402

VOCAB = list(" abc")                      # ids: blank 0, ' ' 1, a 2, b 3, c 4
SMALL_CNN = [(8, (2, 2)), (8, (2, 2)), (16, (2, 1)), (16, (2, 1)), (16, (2, 1)), (16, (2, 1))]


def small_cfg():
    return {"cnn": SMALL_CNN, "hidden": 16, "layers": 2, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-2,
            "epochs": 3, "scheduler": "onecycle", "pct_start": 0.1}


def fake_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = [torch.rand(1, 64, w, generator=g) * 2 - 1 for w in (40, 64, 52)]
    ys = [[2, 3], [4, 1, 2, 2], [3]]
    return crnn.collate([(x, y, "t", f"f{k}.png") for k, (x, y) in enumerate(zip(xs, ys))])


class Model(unittest.TestCase):
    def test_default_output_shape(self):
        m = crnn.CRNN(80).eval()
        x = torch.zeros(2, 1, 64, 400)
        logits, lens = m(x, torch.tensor([400, 200]))
        self.assertEqual(m.downsample, 4)
        self.assertEqual(tuple(logits.shape), (100, 2, 80))         # (T, B, classes)
        self.assertEqual(lens.tolist(), [100, 50])

    def test_bad_pooling_rejected(self):
        with self.assertRaises(ValueError):
            crnn.CRNN(80, cnn=[(8, (2, 2))])

    def test_no_pretrained_weights_two_inits_differ(self):
        torch.manual_seed(0)
        a = crnn.CRNN(80).fc.weight.clone()
        torch.manual_seed(1)
        self.assertFalse(torch.equal(a, crnn.CRNN(80).fc.weight))


class Decode(unittest.TestCase):
    def test_greedy_collapse_and_blank(self):
        _, i2c = crnn.charmap(VOCAB)
        # best path per frame: a a _ a b b _ _ c | (padding frames beyond length ignored)
        path = [2, 2, 0, 2, 3, 3, 0, 0, 4, 1, 1]
        logits = torch.full((len(path), 1, 5), -10.0)
        for t, c in enumerate(path):
            logits[t, 0, c] = 10.0
        self.assertEqual(crnn.greedy_decode(logits, torch.tensor([9]), i2c), ["aabc"])
        self.assertEqual(crnn.greedy_decode(logits, torch.tensor([11]), i2c), ["aabc "])


class Collate(unittest.TestCase):
    def test_padding_and_lengths(self):
        x, widths, targets, tlen, texts, files = fake_batch()
        self.assertEqual(tuple(x.shape), (3, 1, 64, 64))
        self.assertEqual(widths.tolist(), [40, 64, 52])
        self.assertTrue(torch.all(x[0, :, :, 40:] == crnn.PAD_VALUE))   # white padding
        self.assertEqual(targets.tolist(), [2, 3, 4, 1, 2, 2, 3])
        self.assertEqual(tlen.tolist(), [2, 4, 1])
        self.assertEqual(files, ["f0.png", "f1.png", "f2.png"])

    def test_bucket_sampler_covers_all_and_groups_widths(self):
        widths = [100, 900, 120, 880, 110, 910]
        s = crnn.BucketBatchSampler(widths, 3, shuffle=True, seed=3)
        batches = list(s)
        self.assertEqual(sorted(i for b in batches for i in b), list(range(6)))
        for b in batches:
            self.assertLess(max(widths[i] for i in b) - min(widths[i] for i in b), 100)
        s2 = crnn.BucketBatchSampler(widths, 3, shuffle=True, seed=3)
        self.assertEqual(list(s2), batches)                         # reproducible for (seed, epoch)


class TimeSteps(unittest.TestCase):
    def test_steps_needed_counts_repeats(self):
        self.assertEqual(crnn.ctc_steps_needed([2, 2, 3, 3, 3]), 8)

    def test_assertion(self):
        crnn.check_time_steps([40], [[2, 3, 3]], 4)                  # T = 10 >= 4
        with self.assertRaises(AssertionError):
            crnn.check_time_steps([40, 16], [[2, 3], [2, 2, 2]], 4)  # T = 4 < 5

    def test_augment_keeps_height_and_min_width(self):
        rng = np.random.default_rng(0)
        img = np.full((64, 100), 255, np.uint8)
        img[20:40, 10:90] = 0
        for _ in range(20):
            out = crnn.augment(img, rng, crnn.DEFAULT_AUG, min_w=96)
            self.assertEqual(out.shape[0], 64)
            self.assertGreaterEqual(out.shape[1], 96)
            self.assertEqual(out.dtype, np.uint8)


class Training(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = small_cfg()
        self.model = tr.make_model(self.cfg, 5)
        self.opt, self.sched = tr.make_optim(self.model, self.cfg, steps_per_epoch=4)
        self.scaler = torch.amp.GradScaler("cpu", enabled=False)
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.dev = torch.device("cpu")

    def step(self, model=None, opt=None, sched=None, scaler=None, seed=0):
        return tr.train_step(model or self.model, fake_batch(seed), opt or self.opt, sched or self.sched,
                             scaler or self.scaler, self.ctc, self.dev, clip=5.0)

    def test_one_step_changes_weights_and_finite_loss(self):
        before = [p.clone() for p in self.model.parameters()]
        loss = self.step()
        self.assertTrue(np.isfinite(loss) and loss > 0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, self.model.parameters())))

    def test_resume_gives_same_next_step_loss(self):
        self.step(seed=0)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "last.pt"
            tr.save_checkpoint(path, self.model, self.opt, self.sched, self.scaler, 1, self.cfg,
                               0.5, 0, False, [{"epoch": 1}])
            expected = self.step(seed=1)                             # continue without interruption
            torch.manual_seed(123)                                   # disturb RNG, fresh objects
            ck = tr.load_checkpoint(path)
            m = tr.make_model(ck["config"], 5)
            opt, sched = tr.make_optim(m, ck["config"], steps_per_epoch=4)
            scaler = torch.amp.GradScaler("cpu", enabled=False)
            m.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            scaler.load_state_dict(ck["scaler"])
            tr.set_rng_state(ck["rng"])
            got = self.step(m, opt, sched, scaler, seed=1)
        self.assertEqual((ck["epoch"], ck["best_cer"], ck["log"]), (1, 0.5, [{"epoch": 1}]))
        self.assertAlmostEqual(got, expected, places=6)
        self.assertAlmostEqual(sched.get_last_lr()[0], self.sched.get_last_lr()[0])


if __name__ == "__main__":
    unittest.main()
