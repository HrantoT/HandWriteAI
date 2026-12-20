"""Recognisers used by the app: one text line (crop from segmentation.py) -> text.

- CRNNRecognizer      CRNN + BiLSTM + CTC, TRAINED FROM SCRATCH by us (checkpoint from training.py)
- TrOCRRecognizer     microsoft/trocr-base-handwritten, PRETRAINED (already fine-tuned on IAM by
                      Microsoft); downloaded by transformers on first use
- TesseractRecognizer Tesseract, PRETRAINED off-the-shelf engine (settings of tesseract_baseline.py)

Each constructor raises RecognizerUnavailable with a user-facing message when the model cannot be
loaded (missing checkpoint / vocabulary, no Tesseract binary, no transformers).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import segmentation as sg  # noqa: E402

# training.py writes <out>/best.pt; locally the default --out is models/crnn (Colab: Drive .../crnn).
CRNN_CHECKPOINT = Path(os.environ.get("HANDWRITE_CRNN_CHECKPOINT", ROOT / "models" / "crnn" / "best.pt"))
VOCAB_PATH = ROOT / "dataset" / "processed" / "vocab.json"
TROCR_CKPT = "microsoft/trocr-base-handwritten"
TROCR_GEN = dict(num_beams=1, do_sample=False, max_new_tokens=128)     # same as the IAM test run


class RecognizerUnavailable(RuntimeError):
    """The model cannot be used here; str(e) is a message for the user."""


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CRNNRecognizer:
    name = "CRNN + BiLSTM + CTC"
    kind = "trained from scratch"

    def __init__(self, checkpoint=None, vocab_path=None, device=None):
        import crnn
        import training
        checkpoint, vocab_path = Path(checkpoint or CRNN_CHECKPOINT), Path(vocab_path or VOCAB_PATH)
        if not checkpoint.is_file():
            raise RecognizerUnavailable(
                f"CRNN checkpoint not found: {checkpoint}. Copy best.pt from the training run "
                f"(Colab: MyDrive/HandWriteAI_checkpoints/crnn/best.pt) to models/crnn/best.pt, or set "
                f"HANDWRITE_CRNN_CHECKPOINT to its path.")
        if not vocab_path.is_file():
            raise RecognizerUnavailable(
                f"Vocabulary not found: {vocab_path}. Run `python src/data_cleaning.py --clean` "
                f"(it writes dataset/processed/vocab.json, the 79-character train vocabulary).")
        self.device = torch.device(device) if device else default_device()
        ckpt = training.load_checkpoint(checkpoint, map_location="cpu")
        cfg = ckpt["config"]
        vocab = crnn.load_vocab(vocab_path)
        self.model = training.make_model(cfg, len(vocab) + 1)
        try:
            self.model.load_state_dict(ckpt["model"])
        except RuntimeError as e:
            raise RecognizerUnavailable(f"Checkpoint does not match the vocabulary/model settings: {e}") from e
        self.model.to(self.device).eval()
        _, self.i2c = crnn.charmap(vocab)
        self.greedy_decode = crnn.greedy_decode
        self.info = {"checkpoint": str(checkpoint), "epoch": ckpt.get("epoch"),
                     "best_val_cer": ckpt.get("best_cer"), "limit": cfg.get("limit")}

    @torch.inference_mode()
    def predict(self, crop, enhance=False):
        x = sg.crnn_input(crop, enhance=enhance)
        min_w = 4 * self.model.downsample                  # at least a few CTC time steps
        if x.shape[1] < min_w:
            x = np.pad(x, ((0, 0), (0, min_w - x.shape[1])), constant_values=1.0)   # white
        t = torch.from_numpy(x)[None, None].to(self.device)
        logits, lens = self.model(t, torch.tensor([x.shape[1]]))
        return self.greedy_decode(logits.float(), lens, self.i2c)[0].strip()


class TrOCRRecognizer:
    name = "TrOCR base handwritten"
    kind = "pretrained (already fine-tuned on IAM by Microsoft)"

    def __init__(self, checkpoint=TROCR_CKPT, device=None):
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as e:
            raise RecognizerUnavailable("transformers is not installed (pip install transformers).") from e
        from trocr_finetune import fix_meta_positional_embeddings
        self.device = torch.device(device) if device else default_device()
        try:
            self.processor = TrOCRProcessor.from_pretrained(checkpoint)
            self.model = VisionEncoderDecoderModel.from_pretrained(checkpoint)
        except OSError as e:
            raise RecognizerUnavailable(f"Could not load {checkpoint} (first use needs internet to download "
                                        f"it, about 1.3 GB): {e}") from e
        fix_meta_positional_embeddings(self.model)                      # after loading
        self.model.to(self.device).eval()
        fix_meta_positional_embeddings(self.model, self.device)         # after .to(device)
        self.info = {"checkpoint": checkpoint, "decoding": TROCR_GEN}

    @torch.inference_mode()
    def predict(self, crop, num_beams=1):
        """num_beams=1 is the greedy decoding of the IAM test run; >1 is an app-only option."""
        pv = self.processor(images=sg.trocr_input(crop), return_tensors="pt").pixel_values.to(self.device)
        ids = self.model.generate(pv, use_cache=True, **{**TROCR_GEN, "num_beams": int(num_beams)})
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


class TesseractRecognizer:
    name = "Tesseract"
    kind = "pretrained"

    def __init__(self):
        try:
            import tesseract_baseline as tb
        except ImportError as e:
            raise RecognizerUnavailable("pytesseract is not installed (pip install pytesseract).") from e
        cmd = tb.configure_tesseract()
        try:
            version = tb.tesseract_version()
        except Exception as e:                     # binary missing or not runnable
            raise RecognizerUnavailable(
                f"Tesseract binary not found or not runnable ({cmd}). Install Tesseract OCR "
                f"(Windows: UB Mannheim build to C:\\Program Files\\Tesseract-OCR) or set TESSERACT_CMD.") from e
        self.tb, self.device = tb, torch.device("cpu")
        self.info = {"version": version, "config": f"{tb.CONFIG} -l {tb.LANG}"}

    def predict(self, crop):
        from PIL import Image
        return self.tb.predict_line(Image.fromarray(sg.to_gray(crop)))
