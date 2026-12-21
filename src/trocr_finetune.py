"""Fine-tune TrOCR (microsoft/trocr-base-stage1) on IAM-line train and evaluate it on IAM-line test.

Kind: FINE-TUNED by us, starting from the pre-trained-only checkpoint microsoft/trocr-base-stage1
(NOT the released microsoft/trocr-base-handwritten, which Microsoft already fine-tuned on IAM).
- Train split only (6,480 lines). Validation (976 lines) is greedy-decoded after every epoch and
  only used to pick the best epoch. The test split is scored once, with --eval-only (or at the end
  of a full run without --no-test). Wikisource is never used here.
- Same processor and image handling as the pretrained run (notebook section 2): original line image
  -> PIL grayscale -> RGB -> TrOCRProcessor (384x384). Labels: cleaned IAM text as is.
- AdamW lr 3e-5 (all weights), weight decay 0.01, linear warm-up 5% then linear decay, fp16 on GPU,
  batch 8 x gradient accumulation 2, gradient clipping 1.0, seed 42, 4 epochs by default.
- <out>/best/      model weights + config + processor, written when validation CER improves
  <out>/last.pt    model, optimizer, scheduler, scaler, RNG states, epoch, log (overwritten each epoch)
  <out>/training_log.csv, <out>/training_curve.png

    python src/trocr_finetune.py [--out DIR] [--resume] [--epochs 4] [--augment] [--limit N] [--no-test]
    python src/trocr_finetune.py --out DIR --eval-only        # score best/ on the IAM test split
    python src/trocr_finetune.py --out DIR --val-only best --debug-val 10   # diagnose a checkpoint on validation

Validation diagnostics (every epoch, validation split only): teacher-forced validation loss (same loss as
training, eval mode), predicted/reference length ratio, lines with no EOS within max_new_tokens, empty
predictions; predictions saved to <out>/val_predictions_epoch<N>.csv. --debug-val N also prints N
predictions next to their references, the generation settings and a decoding consistency check
(cache vs no cache vs teacher-forced argmax) on the first validation batch.

--limit N uses the first N train and N validation lines (smoke runs) and never touches test.

Memory: --micro-batch 8 --accum 2 (default) and --micro-batch 4 --accum 4 both give an effective
batch of 16 and the same optimizer steps per epoch; 4 x 4 needs less GPU memory (use it if the T4
runs out). The micro-batch / accum split may be changed on --resume if the product stays the same.
Each micro-batch loss is the mean over its real tokens and is divided by accum, so the two splits
give the same update whenever the micro-batches hold equally many label tokens; with unequal label
lengths the token weighting differs slightly (each micro-batch mean counts equally).
"""
import os

# Before torch is imported: fewer fragmentation OOMs on the T4. A value set by the user is kept.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and "PYTORCH_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import evaluation as ev  # noqa: E402

BASE_CKPT = "microsoft/trocr-base-stage1"
MODEL_NAME = "trocr_base_finetuned"
KIND = "fine-tuned (from microsoft/trocr-base-stage1, by us on IAM-line train)"
DATASET = "iam_line_test"
GEN = dict(num_beams=1, do_sample=False, max_new_tokens=128)        # same as the pretrained run
LABELS_CSV = ROOT / "dataset" / "iam" / "labels_clean.csv"
IMAGE_DIR = ROOT / "dataset" / "iam"
COLAB_OUT = Path("/content/drive/MyDrive/HandWriteAI_checkpoints/trocr_ft")
LOG_FIELDS = ["epoch", "train_loss", "val_cer", "val_wer", "val_cer_norm", "val_wer_norm", "lr",
              "seconds", "improved", "val_loss", "val_len_ratio", "val_no_eos", "val_empty"]
PROGRESS_EVERY = 50                     # optimizer steps between progress lines
VAL_PROGRESS_EVERY = 100                # validation lines between progress lines
SPLIT_KEYS = ("batch_size", "grad_accum")  # micro-batch / accum: may change on resume, product fixed
RUNTIME_KEYS = ("out", "num_workers", "results_dir", "labels_csv", "image_dir", "eval_batch_size", "no_test",
                "debug_val")
INPUT_DESC = "original line images, PIL grayscale -> RGB, TrOCR processor (384x384), no other preprocessing"


def in_colab():
    return "google.colab" in sys.modules or Path("/content").is_dir()


def default_out():
    return COLAB_OUT if in_colab() and COLAB_OUT.parent.parent.is_dir() else ROOT / "models" / "trocr_ft"


def build_config(a):
    return {"base_checkpoint": a.base, "seed": a.seed, "epochs": a.epochs, "batch_size": a.batch_size,
            "grad_accum": a.grad_accum, "effective_batch": a.batch_size * a.grad_accum,
            "lr": a.lr, "weight_decay": a.weight_decay,
            "warmup_ratio": a.warmup_ratio, "scheduler": "linear warm-up then linear decay",
            "optimizer": "AdamW (torch), all weights", "clip": a.clip, "fp16": not a.no_fp16,
            "max_target_tokens": a.max_target_tokens, "augment": a.augment, "limit": a.limit,
            "generation": GEN, "out": str(a.out or default_out()), "num_workers": a.num_workers,
            "results_dir": str(a.results_dir), "labels_csv": str(a.labels_csv), "image_dir": str(a.image_dir),
            "eval_batch_size": a.eval_batch_size, "no_test": a.no_test, "debug_val": a.debug_val}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ---------------------------------------------------------------- model / labels
def configure_model(model, tokenizer):
    """Special tokens on the config, as in the Hugging Face TrOCR fine-tuning examples."""
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    gc = model.generation_config                    # generate() reads these, not model.config
    gc.decoder_start_token_id = tokenizer.cls_token_id
    gc.pad_token_id = tokenizer.pad_token_id
    gc.eos_token_id = tokenizer.sep_token_id
    return model


def _on_device(t, device):
    """True if tensor t is on device ('cuda' without an index matches any cuda:N)."""
    device = torch.device(device)
    return t.device.type == device.type and (device.index is None or t.device.index == device.index)


def fix_meta_positional_embeddings(model, device=None):
    """Put every TrOCRSinusoidalPositionalEmbedding's tensors on `device` (default: the device of the
    model's parameters); returns how many modules were changed (0 when all are already there).

    Recent transformers (seen in 5.x on Colab) build the model on the meta device in from_pretrained.
    The sinusoidal table `weights` is a plain tensor attribute made in __init__, not a parameter, a
    buffer or a checkpoint entry, so (a) it stays on meta after loading ("Cannot copy out of meta
    tensor") and (b) model.to(device) never moves it, while forward() index_selects it with position
    ids on the input's device ("Expected all tensors to be on the same device"). So:
    - meta: rebuilt with the module's own get_embedding() at the same size (same values as a normal
      init), on `device`;
    - real but elsewhere: moved with .to(device), dtype and values unchanged (5.x forward does not
      cast it; 4.x forward casts it to the `_float_tensor` buffer's dtype/device itself).
    The 4.x `_float_tensor` buffer (value unused, only its device/dtype) is handled the same way.
    Call it AFTER model.to(device)."""
    if device is None:
        real = [p for p in model.parameters() if not p.is_meta]
        device = real[0].device if real else torch.device("cpu")
    device = torch.device(device)
    changed = 0
    for m in model.modules():
        if type(m).__name__ != "TrOCRSinusoidalPositionalEmbedding":
            continue
        touched = False
        w = getattr(m, "weights", None)
        if isinstance(w, torch.Tensor):
            if w.is_meta:
                m.weights = m.get_embedding(w.shape[0], m.embedding_dim, m.padding_idx).to(device)
                touched = True
            elif not _on_device(w, device):
                m.weights = w.to(device)
                touched = True
        for name, buf in list(m.named_buffers(recurse=False)):
            if buf is None or (not buf.is_meta and _on_device(buf, device)):
                continue
            new_buf = (torch.zeros(buf.shape, dtype=buf.dtype, device=device) if buf.is_meta
                       else buf.to(device))
            m.register_buffer(name, new_buf, persistent=name not in m._non_persistent_buffers_set)
            touched = True
        changed += touched
    return changed


def load_pretrained(ckpt):
    """(model, processor) from a Hugging Face id or a local best/ folder (needs network for an id)."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    processor = TrOCRProcessor.from_pretrained(ckpt)
    model = VisionEncoderDecoderModel.from_pretrained(ckpt)
    if any(t.is_meta for m in model.modules() if type(m).__name__ == "TrOCRSinusoidalPositionalEmbedding"
           for t in [getattr(m, "weights", None), *m.buffers(recurse=False)] if isinstance(t, torch.Tensor)):
        print("sinusoidal positional table left on the meta device by from_pretrained; rebuilt")
    fix_meta_positional_embeddings(model)       # CPU here; callers move it again after model.to(device)
    return configure_model(model, processor.tokenizer), processor


def encode_labels(tokenizer, texts, max_len):
    """Token ids of the texts, padded to the longest, padding replaced by -100 (ignored by the loss).
    Returns (labels, number of texts truncated at max_len)."""
    full = tokenizer(list(texts), padding=False, truncation=False).input_ids
    enc = tokenizer(list(texts), padding="longest", truncation=True, max_length=max_len, return_tensors="pt")
    labels = enc.input_ids.clone()
    labels[enc.attention_mask == 0] = -100
    return labels, sum(len(ids) > max_len for ids in full)


# ---------------------------------------------------------------- data
def read_split(labels_csv, split, limit=None):
    """[(image_path relative to the image dir, transcription)] of one split, in file order."""
    with open(labels_csv, encoding="utf-8", newline="") as f:
        rows = [(r["image_path"], r["transcription"]) for r in csv.DictReader(f) if r["split"] == split]
    return rows[:limit] if limit else rows


def load_image(image_dir, rel):
    return Image.open(Path(image_dir) / rel).convert("L")          # same as notebook section 2


def augment_image(img, rng):
    """Light augmentation (train only, --augment): rotation +-2 deg, width stretch 0.9-1.1,
    contrast 0.8-1.2. White fill."""
    w, h = img.size
    img = img.resize((max(1, round(w * rng.uniform(0.9, 1.1))), h), Image.BILINEAR)
    img = img.rotate(rng.uniform(-2, 2), resample=Image.BILINEAR, expand=True, fillcolor=255)
    return ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.2))


class LineDataset(torch.utils.data.Dataset):
    def __init__(self, rows, image_dir, augment=False, seed=0):
        self.rows, self.image_dir, self.augment, self.seed, self.epoch = rows, image_dir, augment, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rel, text = self.rows[i]
        img = load_image(self.image_dir, rel)
        if self.augment:
            img = augment_image(img, random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + i))
        return img, text, Path(rel).name


class Collate:
    def __init__(self, processor, max_len):
        self.processor, self.max_len = processor, max_len

    def __call__(self, batch):
        imgs, texts, files = zip(*batch)
        pixel_values = self.processor(images=[im.convert("RGB") for im in imgs], return_tensors="pt").pixel_values
        labels, n_trunc = encode_labels(self.processor.tokenizer, texts, self.max_len)
        return {"pixel_values": pixel_values, "labels": labels, "texts": list(texts), "files": list(files),
                "n_truncated": n_trunc}


def capped_workers(n):
    """DataLoader workers, never more than the CPU count."""
    return max(0, min(int(n), os.cpu_count() or 1))


def make_loader(ds, processor, cfg, shuffle, epoch=0, batch_size=None):
    """shuffle=False for validation: file order, no generator."""
    g = torch.Generator().manual_seed(cfg["seed"] + epoch)             # same order after a resume
    return torch.utils.data.DataLoader(ds, batch_size=batch_size or cfg["batch_size"], shuffle=shuffle,
                                       generator=g if shuffle else None,
                                       num_workers=capped_workers(cfg["num_workers"]),
                                       collate_fn=Collate(processor, cfg["max_target_tokens"]),
                                       pin_memory=torch.cuda.is_available())


# ---------------------------------------------------------------- optimisation
def steps_per_epoch(n_batches, accum):
    return math.ceil(n_batches / accum)


def make_optim(model, cfg, n_batches):
    from transformers import get_linear_schedule_with_warmup
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = max(1, cfg["epochs"] * steps_per_epoch(n_batches, cfg["grad_accum"]))
    sched = get_linear_schedule_with_warmup(opt, round(cfg["warmup_ratio"] * total), total)
    return opt, sched


def decoder_inputs(model, labels):
    """Labels shifted right with decoder_start_token_id, -100 -> pad (what the model does itself)."""
    from transformers.models.vision_encoder_decoder.modeling_vision_encoder_decoder import shift_tokens_right
    return shift_tokens_right(labels, model.config.pad_token_id, model.config.decoder_start_token_id)


def loss_on_batch(model, batch, device, amp=False):
    """Token cross-entropy, padding (-100) ignored, mean over real tokens. Computed here, not with
    out.loss: some transformers versions (seen in 4.57) give VisionEncoderDecoderModel the
    ForCausalLMLoss fallback, which shifts the already-aligned labels a second time."""
    labels = batch["labels"].to(device, non_blocking=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(pixel_values=batch["pixel_values"].to(device, non_blocking=True),
                       decoder_input_ids=decoder_inputs(model, labels)).logits
    return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1),
                                             ignore_index=-100)


def optimizer_step(model, opt, sched, scaler, clip):
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()
    sched.step()
    opt.zero_grad(set_to_none=True)


def progress_line(step, total, window_losses, sec_per_step, elapsed):
    """'  step 50/405  loss 1.2345  0.61 s/step  ETA 3m45s' (ETA from the epoch's mean step time)."""
    eta = (total - step) * elapsed / step if step else float("nan")
    return (f"  step {step}/{total}  loss {np.mean(window_losses):.4f}  {sec_per_step:.2f} s/step  "
            f"ETA {int(eta // 60)}m{int(eta % 60):02d}s")


def train_epoch(model, loader, opt, sched, scaler, device, cfg, amp=False, progress_every=PROGRESS_EVERY):
    """One epoch with gradient accumulation; returns (mean micro-batch loss, labels truncated).
    Prints a progress line every progress_every optimizer steps (0 = never)."""
    model.train()
    accum, losses, n_trunc, pending = cfg["grad_accum"], [], 0, 0
    total = steps_per_epoch(len(loader), accum)
    step, t0, t_last, window = 0, time.time(), time.time(), []
    opt.zero_grad(set_to_none=True)

    def stepped():
        nonlocal step, t_last, window
        step += 1
        if progress_every and step % progress_every == 0 and step < total:
            now = time.time()
            print(progress_line(step, total, window, (now - t_last) / progress_every, now - t0), flush=True)
            t_last, window = now, []

    for batch in loader:
        loss = loss_on_batch(model, batch, device, amp)
        scaler.scale(loss / accum).backward()
        losses.append(float(loss.detach()))
        window.append(losses[-1])
        n_trunc += batch["n_truncated"]
        pending += 1
        if pending == accum:
            optimizer_step(model, opt, sched, scaler, cfg["clip"])
            pending = 0
            stepped()
    if pending:                                       # last, smaller accumulation group
        optimizer_step(model, opt, sched, scaler, cfg["clip"])
        stepped()
    return float(np.mean(losses)), n_trunc


def generate_ids(model, pixel_values, device, use_cache=True):
    """Greedy decoding (GEN), no gradients; token ids including the decoder start token."""
    with torch.no_grad():
        return model.generate(pixel_values.to(device), use_cache=use_cache, **GEN)


def generate_texts(model, processor, pixel_values, device, use_cache=True, return_ids=False):
    """Greedy decoding (GEN), no gradients, with the decoder key/value cache (use_cache does not
    change the output, only the speed). Callers put the model in eval mode (not done here, so the
    timed test loop does not pay for it)."""
    ids = generate_ids(model, pixel_values, device, use_cache)
    texts = [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
    return (texts, ids) if return_ids else texts


def token_counts(ids, eos_id):
    """[(generated tokens up to and including the first EOS, EOS produced?)] per row; the decoder start
    token (column 0) is not counted."""
    out = []
    for row in ids[:, 1:].tolist():
        out.append((row.index(eos_id) + 1, True) if eos_id in row else (len(row), False))
    return out


def predict_loader(model, processor, loader, device, label="validation", progress_every=VAL_PROGRESS_EVERY,
                   stats=None):
    """[(file, reference, prediction)], greedy decoding, fp32. Prints the batch size and device first,
    then a line every progress_every lines (0 = never). If stats is a dict, stats["tokens"] gets
    token_counts() of every line."""
    model.eval()
    n, bs = len(loader.dataset), loader.batch_size
    print(f"  {label}: {n} lines, batch size {bs}, device {device}, greedy max_new_tokens "
          f"{GEN['max_new_tokens']}", flush=True)
    out, t0, shown = [], time.time(), 0
    eos = model.generation_config.eos_token_id
    for b in loader:
        texts, ids = generate_texts(model, processor, b["pixel_values"], device, return_ids=True)
        out += list(zip(b["files"], b["texts"], texts))
        if stats is not None:
            stats.setdefault("tokens", []).extend(token_counts(ids, eos))
        if progress_every and len(out) // progress_every > shown and len(out) < n:
            shown = len(out) // progress_every
            print(f"  {label} {len(out)}/{n} lines  {time.time() - t0:.0f}s elapsed  (batch size {bs})",
                  flush=True)
    return out


def val_scores(triples):
    rows = [ev.score_pair(ref, pred) for _, ref, pred in triples]
    return {f"val_{k}{s}": ev.micro(rows, v, k) for k in ("cer", "wer") for v, s in (("raw", ""), ("norm", "_norm"))}


def teacher_forced_loss(model, loader, device):
    """Validation loss exactly as in training (loss_on_batch, fp32, eval mode, no gradients), weighted
    by label tokens. Falls while CER rises -> decoding problem; rises with CER -> overfitting."""
    model.eval()
    total, n_tok = 0.0, 0
    with torch.no_grad():
        for b in loader:
            k = int((b["labels"] != -100).sum())
            total += float(loss_on_batch(model, b, device)) * k
            n_tok += k
    return total / max(n_tok, 1)


def length_stats(triples, stats):
    """Predicted / reference length (characters, whole split), lines with no EOS, empty predictions."""
    ref_chars = sum(len(r) for _, r, _ in triples)
    tokens = stats.get("tokens", [])
    return {"val_len_ratio": sum(len(p) for _, _, p in triples) / max(ref_chars, 1),
            "val_no_eos": sum(not e for _, e in tokens),
            "val_empty": sum(not p for _, _, p in triples)}


def save_val_predictions(path, triples, stats):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "reference", "prediction", "generated_tokens", "eos"])
        tokens = stats.get("tokens") or [("", "")] * len(triples)
        w.writerows((fn, ref, pred, n, e) for (fn, ref, pred), (n, e) in zip(triples, tokens))


def generation_settings(model):
    """The settings generate() and the decoder actually use (printed by --debug-val)."""
    gc, c = model.generation_config, model.config
    dec = model.decoder.config
    pe = [m for m in model.modules() if "PositionalEmbedding" in type(m).__name__]
    table = ""
    if pe:
        w = getattr(pe[0], "weights", None)
        if w is None:
            w = getattr(pe[0], "weight", None)
        table = (f"{type(pe[0]).__name__} {tuple(w.shape)} {w.dtype} on {w.device}"
                 if isinstance(w, torch.Tensor) else type(pe[0]).__name__)
    return {"config decoder_start/eos/pad": (c.decoder_start_token_id, c.eos_token_id, c.pad_token_id),
            "generation_config decoder_start/eos/pad/bos": (gc.decoder_start_token_id, gc.eos_token_id,
                                                           gc.pad_token_id, gc.bos_token_id),
            "generation_config max_length/no_repeat_ngram/repetition_penalty/length_penalty":
                (gc.max_length, gc.no_repeat_ngram_size, gc.repetition_penalty, gc.length_penalty),
            "GEN (passed to generate)": GEN, "use_cache": True,
            "learned positions": dec.use_learned_position_embeddings, "positional table": table,
            "scale_embedding": dec.scale_embedding, "model dtype": next(model.parameters()).dtype}


def decoding_check(model, batch, device):
    """On one batch: greedy with cache vs without cache, and generated tokens vs the argmax of a
    teacher-forced forward pass over the generated sequence (the training path). Returns the number of
    rows that differ for each comparison (0 / 0 expected)."""
    model.eval()
    pv = batch["pixel_values"]
    a = generate_ids(model, pv, device, use_cache=True)
    b = generate_ids(model, pv, device, use_cache=False)
    same_shape = a.shape == b.shape
    cache_diff = int((a != b).any(dim=1).sum()) if same_shape else len(a)
    with torch.no_grad():
        logits = model(pixel_values=pv.to(device), decoder_input_ids=a[:, :-1]).logits
    eos, pad = model.generation_config.eos_token_id, model.generation_config.pad_token_id
    tf, gen = logits.argmax(-1), a[:, 1:]
    tf_diff = 0
    for r, (n, _) in enumerate(token_counts(a, eos)):            # compare up to the first EOS only
        tf_diff += bool((tf[r, :n] != gen[r, :n]).any())
    return {"rows": len(a), "cache_vs_no_cache": cache_diff, "generated_vs_teacher_forced": tf_diff,
            "pad_id": pad}


def debug_report(model, triples, stats, batch, device, n):
    """--debug-val N: settings, decoding check and N predictions next to their references."""
    print("  [debug-val] generation settings:", flush=True)
    for k, v in generation_settings(model).items():
        print(f"    {k}: {v}")
    chk = decoding_check(model, batch, device)
    print(f"  [debug-val] decoding check on {chk['rows']} lines: cache vs no cache differ in "
          f"{chk['cache_vs_no_cache']}, generated vs teacher-forced argmax differ in "
          f"{chk['generated_vs_teacher_forced']} (0 and 0 expected)")
    tokens = stats.get("tokens") or [(None, None)] * len(triples)
    idx = sorted(set(np.linspace(0, len(triples) - 1, num=min(n, len(triples))).round().astype(int).tolist()))
    print(f"  [debug-val] {len(idx)} validation predictions (REF / PRED, chars, generated tokens):")
    for i in idx:
        fn, ref, pred = triples[i]
        ntok, eos = tokens[i]
        flag = "" if eos in (True, None) else f"  NO EOS (stopped at max_new_tokens {GEN['max_new_tokens']})"
        print(f"    {fn}  ref {len(ref)} ch, pred {len(pred)} ch, {ntok} tokens{flag}")
        print(f"      REF : {ref}")
        print(f"      PRED: {pred}", flush=True)


def run_validation(model, processor, val_dl, device, debug_n=0, pred_csv=None):
    """Validation scores + diagnostics (validation split only); optional debug printout."""
    stats = {}
    triples = predict_loader(model, processor, val_dl, device, stats=stats)
    scores = {**val_scores(triples), "val_loss": teacher_forced_loss(model, val_dl, device),
              **length_stats(triples, stats)}
    if pred_csv:
        save_val_predictions(pred_csv, triples, stats)
    if debug_n:
        debug_report(model, triples, stats, next(iter(val_dl)), device, debug_n)
    return scores


def diagnostics_line(s):
    return (f"  validation diagnostics: loss {s['val_loss']:.4f} (teacher-forced), pred/ref length "
            f"{s['val_len_ratio']:.2f}, no EOS {s['val_no_eos']}, empty {s['val_empty']}")


# ---------------------------------------------------------------- files
def size_of(path):
    p = Path(path)
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def print_size(path):
    print(f"  wrote {path}  ({size_of(path) / 1e9:.2f} GB)", flush=True)


def save_last(path, model, opt, sched, scaler, epoch, cfg, best_cer, log):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "config": cfg, "best_cer": best_cer,
                "log": log, "rng": rng_state()}, tmp)
    tmp.replace(path)                                 # a disconnect never leaves half a file


def load_last(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def save_best(folder, model, processor, info):
    """Weights only (safetensors) + config + processor + best_info.json; replaced atomically-ish."""
    folder = Path(folder)
    tmp = folder.with_name(folder.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    processor.save_pretrained(tmp)
    (tmp / "best_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    tmp.rename(folder)


def append_log(path, row):
    """A log started by an older version keeps its header (new columns are then only in last.pt)."""
    new = not Path(path).exists()
    fields = LOG_FIELDS
    if not new:
        with open(path, encoding="utf-8", newline="") as f:
            fields = next(csv.reader(f), None) or LOG_FIELDS
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def plot_curve(log, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in log]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(ep, [r["train_loss"] for r in log], "o-", color="tab:blue", label="train loss (cross-entropy)")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ep, [r["val_cer"] for r in log], "o-", color="tab:red", label="validation CER")
    ax2.plot(ep, [r["val_wer"] for r in log], "o--", color="tab:orange", label="validation WER")
    ax2.set_ylabel("validation CER / WER (raw)")
    fig.legend(loc="upper right")
    ax1.set_title("TrOCR fine-tuned by us from trocr-base-stage1, IAM-line")
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- training
def train(cfg, resume=False, loader_fn=load_pretrained, stop_after=None):
    """Fine-tune; loader_fn(ckpt) -> (model, processor) (tests pass a tiny random model).
    stop_after: stop after this epoch (to split a run over Colab sessions; resume later)."""
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    last, best, log_csv = out / "last.pt", out / "best", out / "training_log.csv"
    ckpt = None
    if resume and last.exists():
        ckpt = load_last(last)
        old = ckpt["config"]
        if cfg["batch_size"] * cfg["grad_accum"] != old["batch_size"] * old["grad_accum"]:
            raise SystemExit(f"effective batch on resume must stay {old['batch_size'] * old['grad_accum']} "
                             f"(was {old['batch_size']} x {old['grad_accum']}, asked "
                             f"{cfg['batch_size']} x {cfg['grad_accum']})")
        cfg = {**old, **{k: cfg[k] for k in RUNTIME_KEYS + SPLIT_KEYS}}   # run settings kept, new paths
        cfg["effective_batch"] = cfg["batch_size"] * cfg["grad_accum"]
        print(f"resumed from {last} (epoch {ckpt['epoch']})")
        if ckpt["epoch"] >= cfg["epochs"]:
            print("training already finished; nothing to do")
            return cfg, ckpt["log"]
    elif last.exists():
        raise SystemExit(f"{last} exists; use --resume or another --out")

    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["fp16"] and device.type == "cuda"
    model, processor = loader_fn(cfg["base_checkpoint"])
    model.to(device)
    fix_meta_positional_embeddings(model, device)
    train_ds = LineDataset(read_split(cfg["labels_csv"], "train", cfg["limit"]), cfg["image_dir"],
                           cfg["augment"], cfg["seed"])
    val_ds = LineDataset(read_split(cfg["labels_csv"], "validation", cfg["limit"]), cfg["image_dir"])
    val_dl = make_loader(val_ds, processor, cfg, False, batch_size=cfg["eval_batch_size"])
    n_batches = math.ceil(len(train_ds) / cfg["batch_size"])
    opt, sched = make_optim(model, cfg, n_batches)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start, best_cer, log = 1, float("inf"), []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        fix_meta_positional_embeddings(model, device)
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        set_rng_state(ckpt["rng"])
        start, best_cer, log = ckpt["epoch"] + 1, ckpt["best_cer"], ckpt["log"]

    print(f"device {device}, fp16 {amp}, params {sum(p.numel() for p in model.parameters()):,}, "
          f"train {len(train_ds)}, validation {len(val_ds)}, optimizer steps/epoch "
          f"{steps_per_epoch(n_batches, cfg['grad_accum'])}", flush=True)
    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        loss, n_trunc = train_epoch(model, make_loader(train_ds, processor, cfg, True, epoch), opt, sched,
                                    scaler, device, cfg, amp)
        t_train = time.time() - t0
        scores = run_validation(model, processor, val_dl, device, cfg.get("debug_val", 0),
                                out / f"val_predictions_epoch{epoch}.csv")
        t_val = time.time() - t0 - t_train
        improved = scores["val_cer"] < best_cer
        best_cer = min(best_cer, scores["val_cer"])
        row = {"epoch": epoch, "train_loss": loss, **scores, "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1), "improved": improved}
        log.append(row)
        append_log(log_csv, row)
        print(f"epoch {epoch}/{cfg['epochs']}  loss {loss:.4f}  val CER {scores['val_cer']:.4f}  "
              f"WER {scores['val_wer']:.4f}  lr {row['lr']:.2e}  {row['seconds']:.0f}s"
              f"{'  *best' if improved else ''}" + (f"  ({n_trunc} labels truncated)" if n_trunc else ""),
              flush=True)
        print(diagnostics_line(scores), flush=True)
        print(f"  epoch {epoch} timing: train {t_train:.0f}s, validation {t_val:.0f}s "
              f"({len(val_ds) / max(t_val, 1e-9):.2f} lines/s)", flush=True)
        if improved:
            save_best(best, model, processor, {"epoch": epoch, **scores, "base_checkpoint": cfg["base_checkpoint"]})
            print_size(best)
        save_last(last, model, opt, sched, scaler, epoch, cfg, best_cer, log)
        print_size(last)
        if stop_after and epoch >= stop_after and epoch < cfg["epochs"]:
            print(f"stopped after epoch {epoch} (--stop-after); continue with --resume")
            break
    plot_curve(log, out / "training_curve.png")
    return cfg, log


def validate_checkpoint(out, which="best", debug_n=10, cfg_over=None, loader_fn=load_pretrained):
    """--val-only: validation scores + diagnostics of <out>/best or <out>/last.pt, no training, never test.
    Writes <out>/val_predictions_<which>.csv."""
    out = Path(out)
    ckpt = load_last(out / "last.pt")
    cfg = {**ckpt["config"], **(cfg_over or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if which == "best":
        model, processor = loader_fn(str(out / "best"))
        epoch = json.loads((out / "best" / "best_info.json").read_text(encoding="utf-8"))["epoch"]
    else:
        model, processor = loader_fn(cfg["base_checkpoint"])
        model.load_state_dict(ckpt["model"])
        epoch = ckpt["epoch"]
    model.to(device).eval()
    fix_meta_positional_embeddings(model, device)
    val_ds = LineDataset(read_split(cfg["labels_csv"], "validation", cfg["limit"]), cfg["image_dir"])
    val_dl = make_loader(val_ds, processor, cfg, False, batch_size=cfg["eval_batch_size"])
    print(f"validation only: {which} (epoch {epoch}), device {device}")
    s = run_validation(model, processor, val_dl, device, debug_n, out / f"val_predictions_{which}.csv")
    print(f"{which} (epoch {epoch}): val CER {s['val_cer']:.4f}  WER {s['val_wer']:.4f}")
    print(diagnostics_line(s))
    return s


# ---------------------------------------------------------------- test evaluation
def training_extra(cfg, log, best_info, n_params):
    best_row = min(log, key=lambda r: r["val_cer"])
    return {"training": {"seed": cfg["seed"], "base_checkpoint": cfg["base_checkpoint"],
                         "hyperparameters": {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS},
                         "train_split": "IAM-line train only", "selection": "best validation CER (raw)",
                         "best_epoch": best_info["epoch"], "best_val_cer": best_row["val_cer"],
                         "best_val_wer": best_row["val_wer"], "epochs_run": log[-1]["epoch"],
                         "params": n_params, "per_epoch": log}}


def save_test_results(rows, preds, timing, scores, extra, results_dir):
    """results/<model>_<dataset>.json, a summary.csv row and the predictions CSV (UTF-8)."""
    results_dir = Path(results_dir)
    json_path = ev.save_results(scores, MODEL_NAME, DATASET, KIND, timing, results_dir, extra)
    pred_path = results_dir / "predictions" / f"{MODEL_NAME}_{DATASET}.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pred_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "reference", "prediction"])
        w.writerows((Path(p).name, ref, pred) for (p, ref), pred in zip(rows, preds))
    return json_path, pred_path


def evaluate_test(out, results_dir=None, labels_csv=None, image_dir=None, loader_fn=load_pretrained):
    """Score <out>/best on the IAM test split: batch size 1, warm-up call first, model loading and
    image loading excluded from timing (evaluation.time_predictions)."""
    import transformers
    out = Path(out)
    ckpt = load_last(out / "last.pt")
    cfg, log = ckpt["config"], ckpt["log"]
    if cfg.get("limit"):
        raise SystemExit("this run used --limit; refusing to report test numbers for it")
    labels_csv, image_dir = labels_csv or cfg["labels_csv"], image_dir or cfg["image_dir"]
    best_info = json.loads((out / "best" / "best_info.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor = loader_fn(str(out / "best"))
    model.to(device).eval()
    fix_meta_positional_embeddings(model, device)
    rows = read_split(labels_csv, "test")
    images = [load_image(image_dir, p) for p, _ in rows]                 # loaded before timing

    def predict(image):
        pv = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        return generate_texts(model, processor, pv, device)[0]

    preds, timing = ev.time_predictions(predict, images)
    items = [{"ref": ref, "pred": pred, "id": p} for (p, ref), pred in zip(rows, preds)]
    scores = ev.evaluate(items, vocab=ev.load_vocab())
    timing.update({"checkpoint": f"{out / 'best'} (epoch {best_info['epoch']})",
                   "base_checkpoint": cfg["base_checkpoint"], "decoding": GEN, "device": str(device),
                   "precision_at_test": "fp32", "torch": torch.__version__,
                   "transformers": transformers.__version__, "input": INPUT_DESC})
    extra = training_extra(cfg, log, best_info, sum(p.numel() for p in model.parameters()))
    results_dir = Path(results_dir or cfg["results_dir"])
    json_path, pred_path = save_test_results(rows, preds, timing, scores, extra, results_dir)
    curve = out / "training_curve.png"
    if curve.exists():
        shutil.copy(curve, results_dir / f"{MODEL_NAME}_training_curve.png")
    print(f"TEST n={scores['n']}  CER raw {scores['cer_raw']:.4f}  WER raw {scores['wer_raw']:.4f}  "
          f"CER norm {scores['cer_norm']:.4f}  WER norm {scores['wer_norm']:.4f}  "
          f"median {timing['time_median_s']:.3f} s/line on {timing['hardware']}")
    print("->", json_path, pred_path)
    return scores, timing, json_path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help=f"checkpoint folder (default: {COLAB_OUT} in Colab, models/trocr_ft locally)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--eval-only", action="store_true", help="only score <out>/best on the test split")
    ap.add_argument("--val-only", choices=["best", "last"], default=None,
                    help="only validate <out>/best or <out>/last.pt with diagnostics (never test)")
    ap.add_argument("--debug-val", type=int, default=0, metavar="N",
                    help="print N validation predictions next to references, generation settings and a "
                         "decoding check (every epoch; 10 with --val-only unless given)")
    ap.add_argument("--no-test", action="store_true", help="do not evaluate on test after training")
    ap.add_argument("--stop-after", type=int, default=None, help="stop after this epoch (resume later)")
    ap.add_argument("--limit", type=int, default=None, help="first N train / N validation lines (no test)")
    ap.add_argument("--base", default=BASE_CKPT)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", "--batch-size", dest="batch_size", type=int, default=8,
                    help="lines per forward/backward pass (4 with --accum 4 uses less memory)")
    ap.add_argument("--accum", "--grad-accum", dest="grad_accum", type=int, default=2,
                    help="micro-batches per optimizer step; effective batch = micro-batch x accum")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max-target-tokens", type=int, default=128)
    ap.add_argument("--augment", action="store_true", help="light augmentation on train (off by default)")
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-batch-size", "--eval-batch-size", dest="eval_batch_size", type=int, default=32,
                    help="validation decoding batch size (lower it if validation runs out of memory)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--results-dir", type=Path, default=ev.RESULTS_DIR)
    ap.add_argument("--labels-csv", type=Path, default=LABELS_CSV)
    ap.add_argument("--image-dir", type=Path, default=IMAGE_DIR)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = build_config(a)
    print(f"micro-batch {a.batch_size} x accum {a.grad_accum} = effective batch {a.batch_size * a.grad_accum}; "
          f"PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '')}")
    if a.val_only:
        over = {k: cfg[k] for k in ("labels_csv", "image_dir", "eval_batch_size", "num_workers")}
        return validate_checkpoint(cfg["out"], a.val_only, a.debug_val or 10, over)
    if a.eval_only:
        return evaluate_test(cfg["out"], cfg["results_dir"], cfg["labels_csv"], cfg["image_dir"])
    cfg, log = train(cfg, a.resume, stop_after=a.stop_after)
    if cfg.get("limit") or a.no_test or log[-1]["epoch"] < cfg["epochs"]:
        print("test split not evaluated (--limit, --no-test or training not finished)")
        return None
    return evaluate_test(cfg["out"], cfg["results_dir"], cfg["labels_csv"], cfg["image_dir"])


if __name__ == "__main__":
    main()
