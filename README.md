# HandWrite AI

Handwriting recognition for English text, built as a university machine learning project.
The goal is to turn a photograph of handwritten text into editable digital text.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HrantoT/HandWriteAI/blob/main/notebooks/HandWriteAI_Part1_Colab.ipynb)


## Status

| Part | Content | Status |
|---|---|---|
| I | Data collection, cleaning, preprocessing, EDA | Done for IAM-line (see notebook) |
| I | Library of Congress scraping | Attempted, blocked by the site (HTTP 403 / bot check); no data collected |
| I | Wikisource scraping (test-only, page-level labels) | Script written (`src/scrape_wikisource.py`, MediaWiki API); tested with mocked responses only; no data collected yet |
| I | Smartphone test set | Not made yet |
| II | Tesseract, CRNN + BiLSTM + CTC, TrOCR, fine-tuned TrOCR, evaluation | Not started |
| II | Streamlit app | First version (`app.py`): CRNN, pretrained TrOCR, Tesseract; line splitting is a heuristic, not evaluated on full pages |

## Data

- **Teklia/IAM-line** (Hugging Face), 10,373 text lines: 6,482 train / 976 validation / 2,915 test. The dataset card lists the MIT licence.
- The dataset is **not stored in this repository**. `src/scraping.py --collect` downloads it through the Hugging Face `datasets` API.
- IAM-line has no writer IDs, so writer independence of its splits is unverified. The original IAM website was unreachable when checked, so its licence and registration terms were not verified.

## Repository layout

```
HandWriteAI/
  notebooks/HandWriteAI_Part1_Colab.ipynb   Self-contained Part I notebook (runs in Google Colab)
  src/
    scraping.py        source checks + IAM-line download
    data_cleaning.py   inspection and cleaning
    preprocessing.py   image preprocessing, line segmentation, vocabulary helpers
    eda.py             exploratory data analysis charts
    view_samples.py    figure of flagged / widest / typical lines
    scrape_loc.py      Library of Congress scraper (blocked by the site so far)
    scrape_wikisource.py  Wikisource scans + transcriptions via the MediaWiki API (test-only, page-level);
                          one folder per work in dataset/wikisource/<work>/, combined labels_clean.csv
  requirements.txt
```

## Run locally

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python src/scraping.py --check
python src/scraping.py --collect
python src/data_cleaning.py --clean
python src/preprocessing.py --run --no-denoise
python src/eda.py

# Wikisource test set (test-only, page-level labels)
python src/scrape_wikisource.py --check --contact <contact>
python src/scrape_wikisource.py --find "handwritten" --contact <contact>
python src/scrape_wikisource.py --collect "Index:<title>" --max-pages 40 --contact <contact>
python src/scrape_wikisource.py --clean

# Run tests (mocked, no network)
python -m pytest tests -q
```

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py          # from the repository root; opens http://localhost:8501
```

- Upload a jpg/png photo of handwritten English text, pick a model, get the text per line, an editable text box,
  and `.txt` / PDF downloads. Uploads stay in memory (not written to disk); the app listens on localhost only
  (`.streamlit/config.toml`).
- **CRNN (trained from scratch):** put the checkpoint written by `src/training.py` at `models/crnn/best.pt`
  (from Colab: `MyDrive/HandWriteAI_checkpoints/crnn/best.pt`), or set `HANDWRITE_CRNN_CHECKPOINT` to its path.
  It also needs `dataset/processed/vocab.json` (`python src/data_cleaning.py --clean`). `models/` is git-ignored:
  never commit checkpoints.
- **TrOCR base handwritten (pretrained):** `microsoft/trocr-base-handwritten` is downloaded by `transformers` on first
  use (about 1.3 GB).
- **Tesseract (pretrained):** needs the Tesseract binary on PATH, at `C:\Program Files\Tesseract-OCR\tesseract.exe`,
  or in `TESSERACT_CMD`.
- Line splitting (`src/segmentation.py`) is a simple heuristic: find the paper and crop away the table, flatten shadows
  (divide by a blurred copy), Otsu threshold, ignore light-coloured grid/ruling, remove long thin lines and specks, then
  a horizontal projection profile. If the boxes look wrong (the app warns when one "line" covers most of the image),
  use the manual crop sliders; tick "Treat whole image as a single line" for a photo of one line. It was checked on
  synthetic images only; results on full pages were not evaluated; report scores come from IAM line images only.
- Each line crop has tall thin bars touching its left/right edge (a table or paper edge) and dark border columns
  removed before it goes to the model. "Tidy spacing before punctuation" (on by default) only changes the shown and
  downloaded text (`word .` -> `word.`); the raw model output is shown in an expander. "Use another photo" clears the
  upload without reloading the page.
- The default model is TrOCR base handwritten (pretrained). App-only options, off by default and not used for any
  reported score: "Beam search (slower)" for TrOCR (4 beams; the IAM evaluation keeps greedy decoding) and "Enhance
  contrast / thin thick strokes" for the CRNN (contrast stretch per line; strokes thicker than 5 px at height 64 are
  thinned by erosion; IAM train lines measure a median of 2.85 px). The results caption lists the options that are on.

## Run in Google Colab

Open the notebook with the badge above and choose *Runtime → Run all*. The notebook is self-contained (it installs what it needs and downloads the dataset itself); the scripts in `src/` contain the same code as standalone scripts.

## Key Part I decisions

- Cleaning removes only provably wrong rows (2 of 10,373); everything else is flagged and kept.
- Vocabulary (79 characters, case preserved) is built from the train split only.
- CLAHE and denoising are off for IAM lines (measured: CLAHE lowered contrast-to-noise from 15.19 to 9.58; denoising gave +3.7% at a large time cost). Deskew is off because 94.3% of sampled lines are within ±0.5°.
- Final pipeline: grayscale, horizontal margin crop, resize to height 64 with a 1,600 px width cap, scaling to [-1, 1].
