"""Train the CRNN + BiLSTM + CTC from scratch on IAM-line (train split only) and evaluate it.

Kind: TRAINED FROM SCRATCH (random initialisation, no pretrained weights).
- Train split only; validation (976 lines) for early stopping on CER; test touched once, after
  training, through src/evaluation.py (`--eval-only`, or automatically at the end of a full run).
- Every epoch writes <out>/last.pt (model, optimizer, scheduler, AMP scaler, RNG states, epoch,
  early-stopping state) and <out>/best.pt when validation CER improves; --resume continues from
  last.pt. Per-epoch numbers go to <out>/training_log.csv; the curve to <out>/training_curve.png.

    python src/training.py [--out DIR] [--resume] [--epochs 100] [--no-augment] [--limit N] [--no-test]
    python src/training.py --out DIR --eval-only      # score best.pt on the IAM test split

--limit N uses the first N train and N validation lines (smoke runs) and never touches test.
"""
import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import crnn  # noqa: E402
import evaluation as ev  # noqa: E402

MODEL_NAME = "crnn_bilstm_ctc"
KIND = "trained from scratch"
DATASET = "iam_line_test"
COLAB_OUT = Path("/content/drive/MyDrive/HandWriteAI_checkpoints/crnn")
LOG_FIELDS = ["epoch", "train_loss", "val_cer", "val_wer", "lr", "seconds", "improved"]
RUNTIME_KEYS = ("out", "num_workers", "results_dir", "proc_dir", "no_test")   # may change on resume


def in_colab():
    return "google.colab" in sys.modules or Path("/content").is_dir()


def default_out():
    return COLAB_OUT if in_colab() and COLAB_OUT.parent.parent.is_dir() else ROOT / "models" / "crnn"


def build_config(a):
    return {"seed": a.seed, "epochs": a.epochs, "patience": a.patience, "batch_size": a.batch_size,
            "lr": a.lr, "weight_decay": a.weight_decay, "scheduler": a.scheduler, "pct_start": a.pct_start,
            "clip": a.clip, "hidden": a.hidden, "layers": a.layers, "dropout": a.dropout,
            "cnn": crnn.DEFAULT_CNN, "augment": None if a.no_augment else crnn.DEFAULT_AUG,
            "amp": not a.no_amp, "limit": a.limit, "optimizer": "AdamW",
            "ctc": {"blank": 0, "zero_infinity": True, "reduction": "mean"},
            "out": str(a.out or default_out()), "num_workers": a.num_workers,
            "results_dir": str(a.results_dir), "proc_dir": str(a.proc_dir), "no_test": a.no_test}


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


# ---------------------------------------------------------------- building blocks
def make_model(cfg, n_classes):
    return crnn.CRNN(n_classes, cfg["cnn"], cfg["hidden"], cfg["layers"], cfg["dropout"])


def make_optim(model, cfg, steps_per_epoch):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = max(1, cfg["epochs"] * steps_per_epoch)
    if cfg["scheduler"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=total,
                                                    pct_start=cfg["pct_start"])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    return opt, sched


def train_step(model, batch, opt, sched, scaler, ctc, device, clip=5.0, amp=False):
    """One optimisation step on a collated batch; returns the loss as a float."""
    x, widths, targets, target_lengths, _, _ = batch
    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=amp):
        logits, out_lens = model(x.to(device, non_blocking=True), widths)
    log_probs = logits.float().log_softmax(-1)
    loss = ctc(log_probs, targets, out_lens, target_lengths)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(opt)
    scaler.update()
    sched.step()
    return float(loss.detach())


@torch.inference_mode()
def predict_batches(model, loader, i2c, device, amp=False):
    """[(file, reference, prediction)] for a loader (eval mode)."""
    model.eval()
    out = []
    for x, widths, _, _, texts, files in loader:
        with torch.autocast(device_type=device.type, enabled=amp):
            logits, lens = model(x.to(device), widths)
        out += list(zip(files, texts, crnn.greedy_decode(logits.float(), lens, i2c)))
    return out


def cer_wer(triples):
    """Micro CER and WER on RAW text (evaluation.py rules)."""
    rows = [ev.score_pair(ref, pred) for _, ref, pred in triples]
    return ev.micro(rows, "raw", "cer"), ev.micro(rows, "raw", "wer")


def save_checkpoint(path, model, opt, sched, scaler, epoch, cfg, best_cer, bad_epochs, stopped, log):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "config": cfg, "best_cer": best_cer,
                "bad_epochs": bad_epochs, "stopped": stopped, "log": log, "rng": rng_state()}, tmp)
    tmp.replace(path)                                      # atomic: a disconnect never leaves half a file


def load_checkpoint(path, map_location="cpu"):
    return torch.load(path, map_location=map_location, weights_only=False)


def append_log(path, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(row)


def plot_curve(log, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [r["epoch"] for r in log]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(ep, [r["train_loss"] for r in log], color="tab:blue", label="train CTC loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train CTC loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(ep, [r["val_cer"] for r in log], color="tab:red", label="validation CER")
    ax2.plot(ep, [r["val_wer"] for r in log], color="tab:orange", ls="--", label="validation WER")
    ax2.set_ylabel("validation CER / WER (raw)")
    fig.legend(loc="upper right")
    ax1.set_title("CRNN + BiLSTM + CTC (trained from scratch), IAM-line")
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- training
def train(cfg, resume=False):
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    last, best, log_csv = out / "last.pt", out / "best.pt", out / "training_log.csv"
    ckpt = None
    if resume and last.exists():
        ckpt = load_checkpoint(last)
        runtime = {k: cfg[k] for k in RUNTIME_KEYS}
        cfg = {**ckpt["config"], **runtime}               # keep the run's settings, new paths/workers
        print(f"resumed from {last} (epoch {ckpt['epoch']})")
        if ckpt["stopped"]:
            print("training already finished (early stop or max epochs); nothing to do")
            return cfg, ckpt["log"]
    elif last.exists():
        raise SystemExit(f"{last} exists; use --resume or another --out")

    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["amp"] and device.type == "cuda"
    vocab = crnn.load_vocab(Path(cfg["proc_dir"]) / "vocab.json")
    c2i, i2c = crnn.charmap(vocab)
    model = make_model(cfg, len(vocab) + 1).to(device)

    train_ds = crnn.LineDataset("train", c2i, cfg["proc_dir"], cfg["limit"], cfg["augment"], cfg["seed"],
                                model.downsample)
    val_ds = crnn.LineDataset("validation", c2i, cfg["proc_dir"], cfg["limit"])
    crnn.check_time_steps(train_ds.widths, train_ds.labels, model.downsample)
    train_sampler = crnn.BucketBatchSampler(train_ds.widths, cfg["batch_size"], True, cfg["seed"])
    kw = dict(collate_fn=crnn.collate, num_workers=cfg["num_workers"], pin_memory=device.type == "cuda")
    train_dl = torch.utils.data.DataLoader(train_ds, batch_sampler=train_sampler, **kw)
    val_dl = torch.utils.data.DataLoader(
        val_ds, batch_sampler=crnn.BucketBatchSampler(val_ds.widths, cfg["batch_size"], False), **kw)

    opt, sched = make_optim(model, cfg, len(train_sampler))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True, reduction="mean")
    start, best_cer, bad, log = 1, float("inf"), 0, []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        set_rng_state(ckpt["rng"])
        start, best_cer, bad, log = ckpt["epoch"] + 1, ckpt["best_cer"], ckpt["bad_epochs"], ckpt["log"]

    print(f"device {device}, amp {amp}, params {sum(p.numel() for p in model.parameters()):,}, "
          f"train {len(train_ds)}, validation {len(val_ds)}, steps/epoch {len(train_sampler)}")
    stopped = False
    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        train_sampler.set_epoch(epoch)
        train_ds.set_epoch(epoch)
        losses = [train_step(model, b, opt, sched, scaler, ctc, device, cfg["clip"], amp) for b in train_dl]
        cer, wer = cer_wer(predict_batches(model, val_dl, i2c, device, amp))
        improved = cer < best_cer
        best_cer, bad = (cer, 0) if improved else (best_cer, bad + 1)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_cer": cer, "val_wer": wer,
               "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1), "improved": improved}
        log.append(row)
        append_log(log_csv, row)
        stopped = bad >= cfg["patience"] or epoch == cfg["epochs"]
        if improved:
            save_checkpoint(best, model, opt, sched, scaler, epoch, cfg, best_cer, bad, stopped, log)
        save_checkpoint(last, model, opt, sched, scaler, epoch, cfg, best_cer, bad, stopped, log)
        print(f"epoch {epoch}/{cfg['epochs']}  loss {row['train_loss']:.4f}  val CER {cer:.4f}  "
              f"WER {wer:.4f}  lr {row['lr']:.2e}  {row['seconds']:.0f}s{'  *best' if improved else ''}",
              flush=True)
        if stopped:
            if bad >= cfg["patience"]:
                print(f"early stop: no validation CER improvement for {cfg['patience']} epochs")
            break
    plot_curve(log, out / "training_curve.png")
    return cfg, log


# ---------------------------------------------------------------- test evaluation
def evaluate_test(out, results_dir=None, proc_dir=None):
    """Score <out>/best.pt on the IAM test split (batch size 1, warm-up first, loading excluded)."""
    out = Path(out)
    ckpt = load_checkpoint(out / "best.pt")
    cfg = ckpt["config"]
    if cfg.get("limit"):
        raise SystemExit("best.pt comes from a --limit run; refusing to report test numbers for it")
    proc_dir = Path(proc_dir or cfg["proc_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = crnn.load_vocab(proc_dir / "vocab.json")
    c2i, i2c = crnn.charmap(vocab)
    model = make_model(cfg, len(vocab) + 1).to(device).eval()
    model.load_state_dict(ckpt["model"])
    test_ds = crnn.LineDataset("test", c2i, proc_dir)
    samples = [test_ds[i] for i in range(len(test_ds))]                 # loaded before timing
    images = [s[0][None] for s in samples]

    @torch.inference_mode()
    def predict(x):
        logits, lens = model(x.to(device), torch.tensor([x.shape[-1]]))
        return crnn.greedy_decode(logits.float(), lens, i2c)[0]

    preds, timing = ev.time_predictions(predict, images)
    items = [{"ref": s[2], "pred": p, "id": s[3]} for s, p in zip(samples, preds)]
    scores = ev.evaluate(items, vocab=set(vocab))
    timing.update({"device": str(device), "amp_at_test": False, "torch": torch.__version__,
                   "input": "Part I processed lines (height 64, width <= 1600, [-1, 1]), no augmentation"})
    log = ckpt["log"]
    best_row = min(log, key=lambda r: r["val_cer"])
    extra = {"training": {"seed": cfg["seed"], "hyperparameters": {k: v for k, v in cfg.items() if k not in RUNTIME_KEYS},
                          "augmentation": cfg["augment"], "train_split": "train only",
                          "early_stopping": f"validation CER (raw), patience {cfg['patience']}",
                          "best_epoch": ckpt["epoch"], "best_val_cer": ckpt["best_cer"],
                          "best_val_wer": best_row["val_wer"], "epochs_run": log[-1]["epoch"],
                          "params": sum(p.numel() for p in model.parameters()),
                          "pretrained_weights": None, "per_epoch": log}}
    results_dir = Path(results_dir or ev.RESULTS_DIR)
    json_path = ev.save_results(scores, MODEL_NAME, DATASET, KIND, timing, results_dir, extra)
    pred_path = results_dir / "predictions" / f"{MODEL_NAME}_{DATASET}.csv"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pred_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_file", "reference", "prediction"])
        w.writerows((s[3], s[2], p) for s, p in zip(samples, preds))
    curve = out / "training_curve.png"
    if curve.exists():
        shutil.copy(curve, results_dir / f"{MODEL_NAME}_training_curve.png")
    print(f"TEST n={scores['n']}  CER raw {scores['cer_raw']:.4f}  WER raw {scores['wer_raw']:.4f}  "
          f"median {timing['time_median_s'] * 1000:.1f} ms/line on {timing['hardware']}")
    print("->", json_path, pred_path)
    return scores, timing, json_path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=None, help="checkpoint folder (default: Drive in Colab, models/crnn locally)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="only score best.pt on the test split")
    ap.add_argument("--no-test", action="store_true", help="do not evaluate on test after training")
    ap.add_argument("--limit", type=int, default=None, help="first N train / N validation lines (no test)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--scheduler", choices=["onecycle", "cosine"], default="onecycle")
    ap.add_argument("--pct-start", type=float, default=0.1, help="one-cycle warm-up fraction")
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--results-dir", type=Path, default=ev.RESULTS_DIR)
    ap.add_argument("--proc-dir", type=Path, default=crnn.PROC_DIR)
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    cfg = build_config(a)
    if a.eval_only:
        return evaluate_test(cfg["out"], cfg["results_dir"], cfg["proc_dir"])
    cfg, _ = train(cfg, a.resume)
    if cfg.get("limit") or a.no_test:
        print("test split not evaluated (--limit or --no-test)")
        return None
    return evaluate_test(cfg["out"], cfg["results_dir"], cfg["proc_dir"])


if __name__ == "__main__":
    main()
