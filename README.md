# HandWrite AI

Turn a photo of English handwriting into editable text. A university deep-learning project that compares four recognisers on the same lines and ships a small web app.

[![Part I notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HrantoT/HandWriteAI/blob/main/notebooks/HandWriteAI_Part1_Colab.ipynb)
[![Part II notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HrantoT/HandWriteAI/blob/main/notebooks/HandWriteAI_Part2_Colab.ipynb)

Author: Hrant Tevosyan, French University in Armenia (IMA, 3rd year). Instructor: Varazdat Avetisyan.

## Results

Scored once on the 2,915 IAM-line test lines (raw text, greedy decoding for the neural models, 95% bootstrap confidence intervals in `results/summary.csv`).

| Model | Kind | CER (raw) | WER (raw) | Median time per line |
|---|---|---|---|---|
| Tesseract | pretrained, off the shelf | 0.5629 | 0.9145 | 0.425 s (Windows 10 CPU) |
| CRNN + BiLSTM + CTC | trained from scratch by us | 0.0729 | 0.2441 | 0.0165 s (Tesla T4) |
| TrOCR base handwritten | pretrained release, already fine-tuned on IAM by Microsoft | 0.0472 | 0.1164 | 0.209 s (Tesla T4) |
| TrOCR fine-tuned by us | fine-tuned from `trocr-base-stage1` | not scored | not scored | not measured |

CER is character error rate and WER is word error rate (lower is better).

Read these with care:

- The released TrOCR was already fine-tuned on IAM by Microsoft, so its score may be optimistic.
- Timings come from different machines and should not be compared directly.
- Our own TrOCR fine-tuning did not work: four epochs gave a best validation CER of 0.4453 (epoch 2), then 0.6518 and 0.5612. The cause was not found, and it has no test score.
- The Wikisource test set (70 pages) was collected and cleaned but never scored.

## The demo app

```bash
pip install -r requirements.txt
streamlit run app.py
```

Upload a photo of handwriting. The app finds the page, splits it into lines with a simple method (not a trained detector), reads each line with the model you choose (TrOCR by default, CRNN, or Tesseract) and gives you the text with `.txt` and PDF downloads. Uploads stay in memory.

- The CRNN weights are not in this repository (the file is about 142 MiB, above GitHub's 100 MiB limit). Put your own `best.pt` at `models/crnn/best.pt`, or train one (see below). The CRNN also needs `dataset/processed/vocab.json`, which `python src/data_cleaning.py --clean` writes (after `python src/scraping.py --collect`). TrOCR downloads from Hugging Face on first use.
- Tesseract needs the Tesseract engine installed on your computer.
- The app was tried on three photos of one writer only. The CRNN struggles on squared paper and uneven light, because it was trained only on IAM scans.

## Repository layout

```
app.py                         Streamlit demo app
src/
  scraping.py                  IAM-line download from Hugging Face
  data_cleaning.py             inspection and cleaning
  preprocessing.py             image preprocessing and vocabulary helpers
  eda.py, view_samples.py      exploratory charts
  scrape_wikisource.py         Wikisource test set via the MediaWiki API
  scrape_loc.py                Library of Congress scraper (blocked by the site, no data)
  crnn.py, training.py         CRNN + BiLSTM + CTC model and training
  tesseract_baseline.py        Tesseract baseline
  trocr_finetune.py            TrOCR fine-tuning and validation diagnostics
  evaluation.py                CER, WER, timing, bootstrap intervals
  merge_results.py             merge result files into results/summary.csv
  segmentation.py, prediction.py, export.py   app pipeline
tests/                         unit tests (no network needed)
notebooks/                     Part I and Part II Colab notebooks
results/                       summary.csv, per-model JSON, CRNN training log, figures, predictions
config/                        Wikisource page lists
```

## Reproduce

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Data (IAM-line is downloaded, not stored here)
python src/scraping.py --collect
python src/data_cleaning.py --clean
python src/preprocessing.py --run --no-denoise

# Models (GPU recommended; the CRNN took about 51 minutes on a Colab T4)
python src/training.py --out models/crnn
python src/tesseract_baseline.py --split test
python src/trocr_finetune.py --out <folder> --epochs 4

# Tests
pytest
```

The notebooks run the same steps in Google Colab.

## How the models are scored

- CER is the character-level Levenshtein distance divided by the number of reference characters. WER is the same on words.
- Raw scoring only normalises Unicode and whitespace. Normalised scoring also lowercases and removes punctuation. Both are reported.
- Scores are micro-averaged over all lines, with 95% bootstrap intervals (1,000 resamples, fixed seed).
- Time is seconds per line at batch size 1 after one warm-up call, with model loading excluded.
- Training and fine-tuning use IAM-line train only. Model choices use the validation split. The test split is scored once.

## Data and licences

- IAM-line (`Teklia/IAM-line` on Hugging Face), 10,373 lines, cleaned to 10,371: 6,480 train, 976 validation, 2,915 test. The dataset card lists the MIT licence. It is not stored in this repository.
- IAM has no writer identifiers in this copy, so writer independence of the splits is unverified.
- Wikisource pages are CC BY-SA and are not redistributed here.

## Limitations

- The fine-tuned TrOCR has no usable result and no test score.
- No independent test was run: the Wikisource pages were not scored and the phone photos are only illustrations.
- One training run per model, with settings not tuned.
- The app's line splitting is a simple method and fails on noisy backgrounds.

## Report

The full report (APA 7) is part of the course submission.
