"""Tests for src/trocr_finetune.py: CPU only, no network, no model download, temp folders only.
A tiny randomly initialised VisionEncoderDecoder (ViT + TrOCR decoder) and a tiny character-level
byte-BPE tokenizer stand in for microsoft/trocr-base-stage1."""
import contextlib
import csv
import io
import os
import re
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import trocr_finetune as ft  # noqa: E402

from transformers import (RobertaTokenizer, TrOCRConfig, TrOCRProcessor, ViTConfig,  # noqa: E402
                          ViTImageProcessor, VisionEncoderDecoderConfig, VisionEncoderDecoderModel)

SPECIAL = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
CHARS = ["\u0120"] + list("abcdefghijklmnopqrstuvwxyz.")        # \u0120 = byte-level space


def tiny_processor(folder):
    folder = Path(folder)
    vocab = {t: i for i, t in enumerate(SPECIAL + CHARS)}
    (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (folder / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tok = RobertaTokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"))
    return TrOCRProcessor(image_processor=ViTImageProcessor(size={"height": 32, "width": 32}), tokenizer=tok)


def tiny_model(vocab_size, dropout=0.1):
    enc = ViTConfig(image_size=32, patch_size=16, num_channels=3, hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64)
    dec = TrOCRConfig(vocab_size=vocab_size, d_model=32, decoder_layers=1, decoder_attention_heads=2,
                      decoder_ffn_dim=64, max_position_embeddings=160, use_learned_position_embeddings=False,
                      dropout=dropout, attention_dropout=dropout, activation_dropout=dropout,
                      pad_token_id=1, bos_token_id=0,
                      eos_token_id=2)
    return VisionEncoderDecoderModel(VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec))


def make_data(folder, n=(5, 3, 3)):
    """Tiny labels CSV + random grayscale images; returns labels_csv path."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    texts = ["a cat .", "the dog", "ab", "hello world .", "x", "zz top", "no"]
    rows = []
    for split, k in zip(("train", "validation", "test"), n):
        for i in range(k):
            name = f"images/{split}_{i:05d}.png"
            w = int(rng.integers(40, 90))
            Image.fromarray(rng.integers(0, 256, (20, w), dtype=np.uint8), "L").save(folder / name)
            rows.append({"image_path": name, "transcription": texts[(i + len(rows)) % len(texts)], "split": split})
    path = folder / "labels_clean.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "transcription", "split"])
        w.writeheader()
        w.writerows(rows)
    return path


def make_cfg(tmp, out, **kw):
    a = ft.parse_args(["--out", str(out), "--epochs", "2", "--batch-size", "2", "--num-workers", "0",
                       "--eval-batch-size", "2", "--no-fp16", "--results-dir", str(Path(tmp) / "results"),
                       "--labels-csv", str(Path(tmp) / "data" / "labels_clean.csv"),
                       "--image-dir", str(Path(tmp) / "data")])
    cfg = ft.build_config(a)
    cfg.update(kw)
    return cfg


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "tok").mkdir()
        self.processor = tiny_processor(self.tmp / "tok")
        self.vocab_size = len(self.processor.tokenizer)

    def tearDown(self):
        self._tmp.cleanup()

    def loader_fn(self, _ckpt):
        torch.manual_seed(0)
        return ft.configure_model(tiny_model(self.vocab_size), self.processor.tokenizer), self.processor


class Labels(Base):
    def test_padding_masked_with_minus_100(self):
        tok = self.processor.tokenizer
        labels, n_trunc = ft.encode_labels(tok, ["ab", "a cat ."], max_len=128)
        self.assertEqual(n_trunc, 0)
        self.assertEqual(labels.shape, (2, 9))                # <s> a Ġ c a t Ġ . </s>
        short = labels[0].tolist()
        self.assertEqual(short[:4], [tok.cls_token_id, tok.convert_tokens_to_ids("a"),
                                     tok.convert_tokens_to_ids("b"), tok.sep_token_id])
        self.assertEqual(short[4:], [-100] * 5)
        self.assertNotIn(-100, labels[1].tolist())
        self.assertNotIn(tok.pad_token_id, labels.flatten().tolist())

    def test_truncation_counted(self):
        labels, n_trunc = ft.encode_labels(self.processor.tokenizer, ["abcdefgh", "ab"], max_len=5)
        self.assertEqual(n_trunc, 1)
        self.assertEqual(labels.shape[1], 5)


class ModelStep(Base):
    def test_config_tokens(self):
        model, _ = self.loader_fn(None)
        tok = self.processor.tokenizer
        self.assertEqual(model.config.decoder_start_token_id, tok.cls_token_id)
        self.assertEqual(model.config.pad_token_id, tok.pad_token_id)
        self.assertEqual(model.config.eos_token_id, tok.sep_token_id)
        self.assertEqual(model.config.vocab_size, model.config.decoder.vocab_size)
        self.assertEqual(model.generation_config.decoder_start_token_id, tok.cls_token_id)

    def test_forward_loss_ignores_padding_and_backprops(self):
        model, proc = self.loader_fn(None)
        model.eval()                                          # no dropout: compare two forward passes
        imgs = [Image.new("L", (60, 20), 255), Image.new("L", (40, 20), 0)]
        batch = ft.Collate(proc, 128)(list(zip(imgs, ["ab", "a cat ."], ["f0.png", "f1.png"])))
        self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 32, 32))
        labels = batch["labels"]
        dec_in = ft.decoder_inputs(model, labels)
        tok = proc.tokenizer
        self.assertEqual(dec_in[:, 0].tolist(), [tok.cls_token_id] * 2)           # decoder start
        self.assertEqual(dec_in[:, 1:].tolist(),                                   # shifted, -100 -> pad
                         labels[:, :-1].masked_fill(labels[:, :-1] == -100, tok.pad_token_id).tolist())
        loss = ft.loss_on_batch(model, batch, torch.device("cpu"))
        logits = model(pixel_values=batch["pixel_values"], labels=labels).logits   # model's own shift
        real = labels != -100
        manual = torch.nn.functional.cross_entropy(logits[real], labels[real])     # aligned, no extra shift
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss), float(manual), places=5)
        loss.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters()))

    def test_warmup_then_linear_decay(self):
        model, _ = self.loader_fn(None)
        cfg = {"lr": 3e-5, "weight_decay": 0.01, "epochs": 4, "grad_accum": 2, "warmup_ratio": 0.05}
        opt, sched = ft.make_optim(model, cfg, n_batches=50)      # 25 steps/epoch -> 100 steps, 5 warm-up
        lrs = []
        for _ in range(100):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        self.assertEqual(lrs[0], 0.0)
        self.assertAlmostEqual(max(lrs), 3e-5)
        self.assertEqual(int(np.argmax(lrs)), 5)
        self.assertTrue(all(a >= b for a, b in zip(lrs[5:], lrs[6:])))
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.01)


class MicroBatchFlags(unittest.TestCase):
    def test_defaults_and_flags(self):
        cfg = ft.build_config(ft.parse_args([]))
        self.assertEqual((cfg["batch_size"], cfg["grad_accum"], cfg["effective_batch"]), (8, 2, 16))
        cfg = ft.build_config(ft.parse_args(["--micro-batch", "4", "--accum", "4"]))
        self.assertEqual((cfg["batch_size"], cfg["grad_accum"], cfg["effective_batch"]), (4, 4, 16))
        a = ft.parse_args(["--batch-size", "2", "--grad-accum", "8"])        # old names still work
        self.assertEqual((a.batch_size, a.grad_accum), (2, 8))

    def test_allocator_setting(self):
        self.assertTrue(os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF"))

    def test_progress_line_format(self):
        line = ft.progress_line(50, 405, [1.0, 2.0], 0.61, 30.5)
        self.assertEqual(line, "  step 50/405  loss 1.5000  0.61 s/step  ETA 3m36s")   # 355 * 0.61 s


class Accumulation(Base):
    """Same 16 lines, same order: 8 x 2 and 4 x 4 give the same update (equal label lengths)."""

    def batches(self, micro):
        rng = np.random.default_rng(1)
        imgs = [Image.fromarray(rng.integers(0, 256, (20, 50), dtype=np.uint8), "L") for _ in range(16)]
        letters = "abcdefghijklmnopqrstuvwxyz"
        texts = ["".join(rng.choice(list(letters), 3)) for _ in range(16)]       # 5 tokens each
        items = list(zip(imgs, texts, [f"f{i}.png" for i in range(16)]))
        col = ft.Collate(self.processor, 128)
        return [col(items[i:i + micro]) for i in range(0, 16, micro)]

    def run_split(self, micro, accum, progress_every=0):
        torch.manual_seed(0)
        model = ft.configure_model(tiny_model(self.vocab_size, dropout=0.0), self.processor.tokenizer)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)      # update = -lr * clipped gradient
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            loss, _ = ft.train_epoch(model, self.batches(micro), opt, sched, scaler, torch.device("cpu"),
                                     {"grad_accum": accum, "clip": 1.0}, progress_every=progress_every)
        return model, loss, out.getvalue()

    def test_4x4_equals_8x2(self):
        a, loss_a, _ = self.run_split(8, 2)
        b, loss_b, _ = self.run_split(4, 4)
        torch.manual_seed(0)
        init = tiny_model(self.vocab_size, dropout=0.0)
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(a.parameters(), init.parameters())))
        for (name, p), q in zip(a.named_parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6, msg=name)
        self.assertAlmostEqual(loss_a, loss_b, places=5)

    def test_progress_lines_every_n_steps(self):
        _, _, printed = self.run_split(2, 2, progress_every=1)     # 8 micro-batches -> 4 steps
        lines = printed.rstrip("\n").splitlines()
        self.assertEqual(len(lines), 3)                           # steps 1-3; the epoch line covers 4
        for i, line in enumerate(lines, 1):
            self.assertRegex(line, rf"^  step {i}/4  loss \d+\.\d{{4}}  \d+\.\d{{2}} s/step  ETA \d+m\d{{2}}s$")


class ValidationDecode(Base):
    def setUp(self):
        super().setUp()
        self.labels = make_data(self.tmp / "data", n=(0, 5, 0))

    def test_flag_and_worker_cap(self):
        self.assertEqual(ft.parse_args([]).eval_batch_size, 32)
        self.assertEqual(ft.parse_args(["--val-batch-size", "16"]).eval_batch_size, 16)
        self.assertEqual(ft.parse_args(["--eval-batch-size", "8"]).eval_batch_size, 8)   # old name
        cpus = os.cpu_count() or 1
        self.assertEqual(ft.capped_workers(10_000), cpus)
        self.assertEqual(ft.capped_workers(0), 0)
        ds = ft.LineDataset(ft.read_split(self.labels, "validation"), self.tmp / "data")
        cfg = {"seed": 42, "num_workers": 10_000, "max_target_tokens": 128, "batch_size": 8}
        dl = ft.make_loader(ds, self.processor, cfg, False, batch_size=16)
        self.assertEqual(dl.num_workers, cpus)
        self.assertEqual(dl.batch_size, 16)
        self.assertIsInstance(dl.sampler, torch.utils.data.SequentialSampler)              # no shuffle

    def test_progress_lines_eval_mode_and_order(self):
        model, proc = self.loader_fn(None)
        model.train()
        rows = ft.read_split(self.labels, "validation")
        ds = ft.LineDataset(rows, self.tmp / "data")
        dl = ft.make_loader(ds, proc, {"seed": 42, "num_workers": 0, "max_target_tokens": 128, "batch_size": 8},
                            False, batch_size=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            triples = ft.predict_loader(model, proc, dl, torch.device("cpu"), progress_every=2)
        self.assertFalse(model.training)
        self.assertEqual([t[0] for t in triples], [Path(p).name for p, _ in rows])
        lines = out.getvalue().rstrip("\n").splitlines()
        self.assertEqual(lines[0], "  validation: 5 lines, batch size 2, device cpu, greedy max_new_tokens 128")
        self.assertEqual(len(lines), 3)                                # after 2 and 4 lines; not at 5/5
        self.assertRegex(lines[1], r"^  validation 2/5 lines  \d+s elapsed  \(batch size 2\)$")
        self.assertRegex(lines[2], r"^  validation 4/5 lines  \d+s elapsed  \(batch size 2\)$")

    def test_generate_uses_cache_and_no_grad(self):
        model, proc = self.loader_fn(None)
        model.eval()
        seen = {}
        original = model.generate

        def spy(*args, **kwargs):
            seen["use_cache"] = kwargs.get("use_cache")
            seen["grad"] = torch.is_grad_enabled()
            return original(*args, **kwargs)

        with mock.patch.object(model, "generate", spy):
            ft.generate_texts(model, proc, torch.zeros(1, 3, 32, 32), torch.device("cpu"))
        self.assertEqual(seen, {"use_cache": True, "grad": False})


class ValidationDiagnostics(Base):
    def setUp(self):
        super().setUp()
        make_data(self.tmp / "data")

    def test_token_counts_and_length_stats(self):
        ids = torch.tensor([[0, 5, 6, 2, 1, 1], [0, 5, 5, 5, 5, 5], [0, 2, 1, 1, 1, 1]])
        self.assertEqual(ft.token_counts(ids, eos_id=2), [(3, True), (5, False), (1, True)])
        triples = [("a", "abcd", "abcd"), ("b", "ab", "abababab"), ("c", "xy", "")]
        st = ft.length_stats(triples, {"tokens": ft.token_counts(ids, 2)})
        self.assertEqual(st, {"val_len_ratio": 12 / 8, "val_no_eos": 1, "val_empty": 1})

    def test_teacher_forced_loss_is_token_weighted_training_loss(self):
        model, proc = self.loader_fn(None)
        ds = ft.LineDataset(ft.read_split(self.tmp / "data" / "labels_clean.csv", "validation"), self.tmp / "data")
        cfg = {"seed": 42, "num_workers": 0, "max_target_tokens": 128, "batch_size": 8}
        whole = ft.make_loader(ds, proc, cfg, False, batch_size=8)       # one batch
        split = ft.make_loader(ds, proc, cfg, False, batch_size=1)
        model.train()                                                   # must switch to eval itself
        ref = float(ft.loss_on_batch(model.eval(), next(iter(whole)), torch.device("cpu")))
        model.train()
        self.assertAlmostEqual(ft.teacher_forced_loss(model, split, torch.device("cpu")), ref, places=5)
        self.assertFalse(model.training)

    def test_debug_output_log_and_predictions_csv(self):
        out = self.tmp / "dbg"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _, log = ft.train(make_cfg(self.tmp, out, epochs=1, debug_val=2), loader_fn=self.loader_fn)
        text = buf.getvalue()
        self.assertIn("[debug-val] generation settings:", text)
        self.assertIn("learned positions: False", text)
        self.assertRegex(text, r"decoding check on \d+ lines: cache vs no cache differ in 0, "
                               r"generated vs teacher-forced argmax differ in 0")
        self.assertEqual(text.count("      REF : "), 2)
        self.assertEqual(text.count("      PRED: "), 2)
        self.assertIn("validation diagnostics: loss ", text)
        for k in ("val_loss", "val_len_ratio", "val_no_eos", "val_empty"):
            self.assertIn(k, log[0])
        with open(out / "val_predictions_epoch1.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(r["eos"] == "False" for r in rows), log[0]["val_no_eos"])
        with open(out / "training_log.csv", encoding="utf-8") as f:
            self.assertIn("val_loss", next(csv.reader(f)))

    def test_no_debug_output_by_default(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ft.train(make_cfg(self.tmp, self.tmp / "quiet", epochs=1), loader_fn=self.loader_fn)
        self.assertNotIn("[debug-val]", buf.getvalue())
        self.assertEqual(ft.parse_args([]).debug_val, 0)

    def test_no_eos_flagged_when_max_new_tokens_reached(self):
        model, proc = self.loader_fn(None)
        ds = ft.LineDataset(ft.read_split(self.tmp / "data" / "labels_clean.csv", "validation"), self.tmp / "data")
        dl = ft.make_loader(ds, proc, {"seed": 42, "num_workers": 0, "max_target_tokens": 128, "batch_size": 8},
                            False, batch_size=3)
        with mock.patch.dict(ft.GEN, max_new_tokens=1), mock.patch.object(model.generation_config, "eos_token_id", 4):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                s = ft.run_validation(model, proc, dl, torch.device("cpu"), debug_n=3)
        self.assertEqual(s["val_no_eos"], 3)                   # token 4 (<mask>) never generated
        self.assertEqual(buf.getvalue().count("NO EOS (stopped at max_new_tokens 1)"), 3)

    def test_val_only_best_and_last_never_test(self):
        out = self.tmp / "vo"
        ft.train(make_cfg(self.tmp, out), loader_fn=self.loader_fn)
        for which in ("best", "last"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                loader = self.loader_fn if which == "last" else ft.load_pretrained   # best/ is a local folder
                s = ft.validate_checkpoint(out, which, debug_n=1, loader_fn=loader)
            self.assertIn("val_cer", s)
            self.assertTrue((out / f"val_predictions_{which}.csv").is_file())
            self.assertIn("[debug-val]", buf.getvalue())
        self.assertFalse((self.tmp / "results").exists())       # no test results written
        self.assertEqual(ft.parse_args(["--val-only", "last"]).val_only, "last")

    def test_old_log_header_kept(self):
        path = self.tmp / "old_log.csv"
        old = ["epoch", "train_loss", "val_cer", "val_wer", "val_cer_norm", "val_wer_norm", "lr", "seconds",
               "improved"]
        path.write_text(",".join(old) + "\n1,1.0,0.5,0.6,0.5,0.6,1e-5,10,True\n", encoding="utf-8")
        ft.append_log(path, {**dict.fromkeys(ft.LOG_FIELDS, 0), "epoch": 2})
        with open(path, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(rows[0], old)
        self.assertEqual([r[0] for r in rows[1:]], ["1", "2"])
        self.assertTrue(all(len(r) == len(old) for r in rows))


class TrainResumeEvaluate(Base):
    def setUp(self):
        super().setUp()
        make_data(self.tmp / "data")

    def test_checkpoints_resume_and_test_row(self):
        out_a, out_b = self.tmp / "full", self.tmp / "split"
        _, log_a = ft.train(make_cfg(self.tmp, out_a), loader_fn=self.loader_fn)
        self.assertEqual([r["epoch"] for r in log_a], [1, 2])

        ft.train(make_cfg(self.tmp, out_b), loader_fn=self.loader_fn, stop_after=1)
        self.assertEqual(ft.load_last(out_b / "last.pt")["epoch"], 1)
        with self.assertRaises(SystemExit):                       # never overwrite without --resume
            ft.train(make_cfg(self.tmp, out_b), loader_fn=self.loader_fn)
        _, log_b = ft.train(make_cfg(self.tmp, out_b), resume=True, loader_fn=self.loader_fn)
        self.assertEqual([r["epoch"] for r in log_b], [1, 2])

        a, b = ft.load_last(out_a / "last.pt"), ft.load_last(out_b / "last.pt")
        self.assertEqual(set(a), {"model", "optimizer", "scheduler", "scaler", "epoch", "config",
                                  "best_cer", "log", "rng"})
        for k in a["model"]:
            if k.endswith("embed_positions._float_tensor"):   # torch.FloatTensor(1): uninitialised memory,
                continue                                      # only its device/dtype is used (transformers 4.x)
            torch.testing.assert_close(a["model"][k], b["model"][k], msg=k)
        self.assertEqual(a["scheduler"]["last_epoch"], b["scheduler"]["last_epoch"])
        self.assertEqual(a["scheduler"]["last_epoch"], 2 * 2)     # 5 lines, batch 2 -> 3 batches -> 2 steps/epoch
        with open(out_b / "training_log.csv", encoding="utf-8") as f:
            self.assertEqual([r["epoch"] for r in csv.DictReader(f)], ["1", "2"])
        for name in ("model.safetensors", "config.json", "best_info.json", "preprocessor_config.json"):
            self.assertTrue((out_a / "best" / name).is_file(), name)
        self.assertFalse(any(p.suffix in (".pt", ".bin") for p in (out_a / "best").iterdir()))

        # test evaluation from best/ (real loader: local folder, no network)
        scores, timing, json_path = ft.evaluate_test(out_a, self.tmp / "results")
        with open(self.tmp / "results" / "summary.csv", encoding="utf-8") as f:
            row = list(csv.DictReader(f))[-1]
        self.assertEqual(row["model"], "trocr_base_finetuned")
        self.assertEqual(row["pretrained_or_trained"],
                         "fine-tuned (from microsoft/trocr-base-stage1, by us on IAM-line train)")
        self.assertEqual(row["dataset"], "iam_line_test")
        self.assertEqual(row["n"], "3")
        self.assertTrue(row["hardware"] and row["time_median_s"])
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.assertEqual(payload["timing"]["batch_size"], 1)
        self.assertEqual(payload["timing"]["warmup_calls"], 1)
        self.assertEqual(payload["timing"]["decoding"]["max_new_tokens"], 128)
        tr = payload["training"]
        self.assertEqual(tr["seed"], 42)
        self.assertEqual(tr["hyperparameters"]["lr"], 3e-5)
        self.assertEqual(tr["hyperparameters"]["grad_accum"], 2)
        self.assertEqual(len(tr["per_epoch"]), 2)
        self.assertIn("val_cer", tr["per_epoch"][0])
        with open(self.tmp / "results" / "predictions" / "trocr_base_finetuned_iam_line_test.csv",
                  encoding="utf-8") as f:
            preds = list(csv.reader(f))
        self.assertEqual(preds[0], ["image_file", "reference", "prediction"])
        self.assertEqual(len(preds), 4)

    def test_resume_split_change_needs_same_effective_batch(self):
        out = self.tmp / "split_change"
        ft.train(make_cfg(self.tmp, out, batch_size=2, grad_accum=2, effective_batch=4),
                 loader_fn=self.loader_fn, stop_after=1)
        with self.assertRaises(SystemExit):                       # 2 x 1 = 2 != 4
            ft.train(make_cfg(self.tmp, out, batch_size=2, grad_accum=1), resume=True, loader_fn=self.loader_fn)
        cfg, log = ft.train(make_cfg(self.tmp, out, batch_size=1, grad_accum=4), resume=True,
                            loader_fn=self.loader_fn)
        self.assertEqual((cfg["batch_size"], cfg["grad_accum"], cfg["effective_batch"]), (1, 4, 4))
        self.assertEqual([r["epoch"] for r in log], [1, 2])

    def test_limit_run_refuses_test(self):
        out = self.tmp / "smoke"
        ft.train(make_cfg(self.tmp, out, limit=2, epochs=1), loader_fn=self.loader_fn)
        with self.assertRaises(SystemExit):
            ft.evaluate_test(out, self.tmp / "results")


class MetaPositionalEmbedding(Base):
    """from_pretrained in recent transformers leaves the sinusoidal table on the meta device."""

    def sinusoidal(self, model):
        mods = [m for m in model.modules() if type(m).__name__ == "TrOCRSinusoidalPositionalEmbedding"]
        self.assertEqual(len(mods), 1)                    # tiny config uses sinusoidal positions, like stage-1
        return mods[0]

    def forward(self, model):
        model.eval()
        labels, _ = ft.encode_labels(self.processor.tokenizer, ["a cat ."], 128)
        with torch.no_grad():
            return model(pixel_values=torch.zeros(1, 3, 32, 32),
                         decoder_input_ids=ft.decoder_inputs(model, labels)).logits

    def test_meta_weights_rebuilt_and_forward_works(self):
        model, _ = self.loader_fn(None)
        emb = self.sinusoidal(model)
        expected = emb.weights.clone()
        reference = self.forward(model)
        emb.weights = emb.weights.to("meta")                       # what from_pretrained leaves behind
        for name, buf in list(emb.named_buffers(recurse=False)):   # older versions: _float_tensor
            emb.register_buffer(name, torch.empty(buf.shape, device="meta"))
        with self.assertRaises((NotImplementedError, RuntimeError)):
            self.forward(model)
        self.assertEqual(ft.fix_meta_positional_embeddings(model), 1)
        self.assertFalse(emb.weights.is_meta)
        self.assertTrue(all(not b.is_meta for b in emb.buffers()))
        self.assertEqual(emb.weights.device, next(model.parameters()).device)
        torch.testing.assert_close(emb.weights, expected, rtol=0, atol=0)     # same size, same values
        torch.testing.assert_close(self.forward(model), reference)

    def test_model_built_on_meta_device_then_loaded(self):
        """Like from_pretrained in transformers 5.x: build under torch.device("meta"), then assign the
        checkpoint tensors. The sinusoidal table is not in the checkpoint, so it stays on meta,
        whatever transformers version is installed here."""
        real, _ = self.loader_fn(None)
        reference = self.forward(real)
        with torch.device("meta"):
            model = tiny_model(self.vocab_size)
        ft.configure_model(model, self.processor.tokenizer)
        state = {k: v for k, v in real.state_dict().items() if not k.endswith("_float_tensor")}
        missing = model.load_state_dict(state, strict=False, assign=True).missing_keys
        self.assertTrue(all(k.endswith("embed_positions._float_tensor") for k in missing), missing)
        emb = self.sinusoidal(model)
        self.assertTrue(emb.weights.is_meta)                       # the bug, reproduced
        self.assertFalse(any(p.is_meta for p in model.parameters()))
        with self.assertRaises((NotImplementedError, RuntimeError)):
            self.forward(model)
        self.assertEqual(ft.fix_meta_positional_embeddings(model), 1)
        self.assertFalse(any(t.is_meta for t in [emb.weights, *model.buffers()]))
        torch.testing.assert_close(emb.weights, self.sinusoidal(real).weights, rtol=0, atol=0)
        torch.testing.assert_close(self.forward(model), reference)
        # generation (validation / test decoding path), not only a forward pass
        pv = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        real.eval()
        model.eval()
        cpu = torch.device("cpu")
        expected = ft.generate_texts(real, self.processor, pv, cpu)
        self.assertEqual(ft.generate_texts(model, self.processor, pv, cpu), expected)
        self.assertEqual(len(expected), 2)

    def test_real_weights_on_other_device_moved(self):
        """No GPU here: Tensor.to is wrapped so a move to cuda:0 is recorded and returns the tensor
        itself. The helper must call .to(target) on the real table (and any buffer) and keep dtype
        and values."""
        model, _ = self.loader_fn(None)
        emb = self.sinusoidal(model)
        table = emb.weights
        values, dtype = table.clone(), table.dtype
        buffers = {id(b) for b in emb.buffers(recurse=False)}
        target = torch.device("cuda:0")
        calls, original_to = [], torch.Tensor.to

        def fake_to(self_t, *args, **kwargs):
            dest = args[0] if args else kwargs.get("device")
            if isinstance(dest, (torch.device, str)) and torch.device(dest).type == "cuda":
                calls.append((id(self_t), torch.device(dest)))
                return self_t
            return original_to(self_t, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", fake_to):
            self.assertEqual(ft.fix_meta_positional_embeddings(model, target), 1)
        self.assertIn((id(table), target), calls)
        self.assertEqual({i for i, _ in calls} - {id(table)}, buffers)        # 4.x _float_tensor too
        self.assertTrue(all(d == target for _, d in calls))
        self.assertEqual(emb.weights.dtype, dtype)
        torch.testing.assert_close(emb.weights, values, rtol=0, atol=0)
        self.assertEqual(ft.fix_meta_positional_embeddings(model, "cpu"), 0)  # already there: no-op

    def test_real_weights_left_untouched(self):
        model, _ = self.loader_fn(None)
        emb = self.sinusoidal(model)
        weights = emb.weights
        before = {k: v.clone() for k, v in model.state_dict().items()}
        self.assertEqual(ft.fix_meta_positional_embeddings(model), 0)
        self.assertIs(emb.weights, weights)
        after = model.state_dict()
        self.assertEqual(set(before), set(after))
        for k in before:
            torch.testing.assert_close(after[k], before[k], rtol=0, atol=0, msg=k)


if __name__ == "__main__":
    unittest.main()
