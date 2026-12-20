"""Tests for src/trocr_finetune.py: CPU only, no network, no model download, temp folders only.
A tiny randomly initialised VisionEncoderDecoder (ViT + TrOCR decoder) and a tiny character-level
byte-BPE tokenizer stand in for microsoft/trocr-base-stage1."""
import csv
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


def tiny_model(vocab_size):
    enc = ViTConfig(image_size=32, patch_size=16, num_channels=3, hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64)
    dec = TrOCRConfig(vocab_size=vocab_size, d_model=32, decoder_layers=1, decoder_attention_heads=2,
                      decoder_ffn_dim=64, max_position_embeddings=160, use_learned_position_embeddings=False,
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
