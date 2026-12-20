# HandWrite AI — context for Claude sessions

University ML project: English handwriting image -> editable text.
Compare four systems on CER, WER and processing time, and ship a Streamlit app:

| System | Kind (always label it this way) |
|---|---|
| Tesseract | pretrained, off-the-shelf OCR engine (not trained by us) |
| CRNN + BiLSTM + CTC | **trained from scratch by us** on IAM-line |
| TrOCR (e.g. `microsoft/trocr-*-handwritten`) | **pretrained**, used as-is |
| TrOCR fine-tuned | pretrained checkpoint **fine-tuned by us** on IAM-line |

## Course rules (non-negotiable)

- No fabricated results, numbers or citations. Every number in the report must come from a script run that is saved in the repo outputs. If something was not run, say so.
- Always label each model as pretrained / trained from scratch / fine-tuned.
- Writer-independent splits. NOTE: IAM-line has no writer IDs (`writer_id` is NA), so writer independence of its source splits is **unverified** (see README). Do not claim it is verified without evidence.

## Fixed Part I facts — do not change without asking the user

- Data: `Teklia/IAM-line` from Hugging Face (MIT licence on the dataset card). 10,373 lines -> cleaned to 10,371: train 6,480 / validation 976 / test 2,915.
- Removed 2 lines (`ILLEGIBLE` in `src/data_cleaning.py`): `train_03822.png` (scribble labelled `#`) and `train_01594.png` (widest line, 5,027 px, writing clipped).
- Vocabulary: 79 characters, built from **train only**, case preserved, stored in `dataset/processed/vocab.json`. CTC blank = index 0, characters start at 1 (`build_charmap` in `src/preprocessing.py`).
- Preprocessing (CRNN input): grayscale -> horizontal margin crop -> resize to height 64, width cap 1,600 px (pad top/bottom white) -> scale to [-1, 1]. CLAHE, denoising and deskew are OFF (measured, did not help).
  - Careful: `preprocess_line()` defaults to `denoise_strength=5.0`. Always pass `denoise_strength=None` (or `--no-denoise` on the CLI) to match the agreed pipeline.
  - TrOCR uses its own processor, not this pipeline.
- IAM labels put a space before punctuation in 64.8% of lines (`word .`). This changes WER. A normalisation rule must be decided (with the user) **before** any evaluation and applied identically to all four systems; report raw and normalised scores if both are useful.
- Training / fine-tuning uses **IAM-line only**. Bentham, Wikisource pages and the user's own smartphone photos are **TEST-ONLY** (out-of-domain evaluation). Never train, tune hyperparameters or pick checkpoints on them.
- Model selection / early stopping uses IAM validation only; IAM test is touched only for final numbers.

## Environment

- Windows, PowerShell, virtualenv at `.venv` in this folder (`.venv\Scripts\Activate.ps1`). Python 3.11.
- GPU training (CRNN, TrOCR fine-tuning) runs on **Google Colab**; local machine is for data prep, evaluation of small runs and the app.
- GitHub remote: `origin` -> `HrantoT/HandWriteAI`, branch `main`.
- `.gitignore` excludes `.venv/`, `dataset/`, `models/`, `*.pt`, `*.pth`, `*.ckpt`. Never commit data or weights.

## Folder layout

```
HandWriteAI/                      <- repo root (the parent folder only holds setup_project.py)
  CLAUDE.md
  README.md
  requirements.txt                Part I deps only (no torch/transformers/streamlit yet; tqdm is used but missing)
  app.py                          Streamlit app (CRNN / pretrained TrOCR / Tesseract, .txt + PDF export)
  notebooks/
    HandWriteAI_Part1_Colab.ipynb Self-contained Part I notebook for Colab
  src/
    scraping.py                   --check (source/licence checks), --collect (download IAM-line)
    data_cleaning.py              --inspect, --clean (writes labels_clean.csv, vocab.json, cleaning_report.json)
    preprocessing.py              line preprocessing, page line segmentation, charmap + CTC greedy decode
    eda.py                        charts + eda_summary.txt
    view_samples.py               figure of flagged / widest / typical lines
    scrape_loc.py                 Library of Congress scraper (blocked by site, HTTP 403; no data)
    scrape_wikisource.py          Wikisource scans + volunteer transcriptions via MediaWiki API (TEST-ONLY, page-level labels)
    training.py                   empty (Part II)
    evaluation.py                 empty (Part II)
    prediction.py                 app recognisers (CRNNRecognizer, TrOCRRecognizer, TesseractRecognizer)
    segmentation.py               app line segmentation (paper crop, shadow flattening, colour/line filters, projection profile) + model inputs
    export.py                     .txt bytes and A4 PDF (reportlab)
  dataset/                        (git-ignored)
    iam/images/*.png              raw lines, named <split>_<index>.png
    iam/labels.csv                raw labels (image_path, transcription, writer_id=NA, split)
    iam/labels_inspected.csv
    iam/labels_clean.csv          cleaned labels + flags (is_short, is_wide_outlier, ...)
    custom/images/                smartphone test photos (empty so far)
    wikisource/                   TEST-ONLY, written by scrape_wikisource.py (collected: Sims 19 p., Henderson NB1 30 p., Laugesen 30 p. - Laugesen excluded)
      <safe_work_name>/           one folder per Wikisource work (Index:), e.g. Sims_Correspondence_1848.djvu/
        labels_raw.csv            index_title, title, page_no, revid, quality, image_file, image_url, raw_wikitext
        images/p0001.png|.jpg     page scans (1,600 px thumbnails)
      labels_clean.csv            combined over all works: work, index_title, title, page_no, revid,
                                  quality, image_file (<work>/images/...), text, text_oneline, flags
      labels_removed.csv          empty / too short / no image / quality below --min-quality
      clean_report.json           totals, flag counts, per_work counts, out_of_vocab_chars, examples
    processed/
      iam/<split>/*.png           preprocessed lines (height 64)
      labels_processed.csv
      vocab.json, cleaning_report.json
      eda/                        EDA charts + eda_summary.txt
  models/                         (git-ignored) trained weights go here
  tests/
    test_scrape_wikisource.py     57 mocked tests for scrape_wikisource.py (no network, temp folders only)
```

## Commands (PowerShell, from the repo root, venv active)

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/scraping.py --check              # robots/licence checks only
python src/scraping.py --collect            # download IAM-line -> dataset/iam
python src/data_cleaning.py --inspect       # metadata/image inspection
python src/data_cleaning.py --clean         # cleaning + vocab + report
python src/preprocessing.py --run --no-denoise   # agreed pipeline -> dataset/processed/iam
python src/preprocessing.py --demo          # before/after figure
python src/preprocessing.py --skew-stats    # skew measurement (300 lines)
python src/preprocessing.py --contrast-stats    # CLAHE / denoise comparison
python src/preprocessing.py --demo-page     # synthetic page segmentation test
python src/eda.py                           # EDA charts + summary
python src/view_samples.py                  # sample figure
python src/scrape_loc.py --list | --item <id> [--n 10] [--zip <file>]

# Wikisource (TEST-ONLY). Works from any folder (paths built from repo root).
# --contact goes into the User-Agent: use the address the user chooses (or the GitHub repo URL);
# never put the user's email in without their OK.
python src/scrape_wikisource.py --check --contact <contact>
python src/scrape_wikisource.py --find "handwritten" --contact <contact>        # lists Index: works
python src/scrape_wikisource.py --collect "Index:<title>" --max-pages 40 [--min-quality 3] --contact <contact>
python src/scrape_wikisource.py --clean [--min-quality 3]                       # 3 = proofread, 4 = validated
python src/scrape_wikisource.py --manifest      # freeze kept pages -> config/wikisource_test_manifest.csv (committed)
streamlit run app.py                        # CRNN checkpoint: models/crnn/best.pt (or HANDWRITE_CRNN_CHECKPOINT)

python -m pytest tests -q                   # 57 tests, no network, no writes to dataset/
```

Part II commands:

```powershell
python src/tesseract_baseline.py --split test [--limit N]      # Tesseract (pretrained) on IAM test
python src/training.py --limit 200 --epochs 2 --out models/crnn_smoke --num-workers 0   # CRNN smoke run (never touches test)
python src/training.py --out <dir> --resume --no-test          # CRNN from scratch (Colab GPU; checkpoints on Drive)
python src/training.py --out <dir> --eval-only                 # score best.pt on IAM test -> results/
python src/trocr_finetune.py --out <dir> --resume --no-test    # TrOCR fine-tuned from trocr-base-stage1 (Colab GPU; Drive)
python src/trocr_finetune.py --out <dir> --eval-only           # score <dir>/best on IAM test -> results/
python src/merge_results.py <downloaded summary.csv>           # merge Colab results, key = model + dataset
```

Local torch: the CPU build 2.5.1 (`pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`);
newer builds fail to import here because the installed Visual C++ runtime is 14.31. `prediction.py` has no CLI yet.

## Wikisource notes

- The user picks which works to collect after looking at the scans; much of Wikisource is printed. Do not choose works for them.
- `--collect` lists pages with `list=proofreadpagesinindex` (Index order), so it handles PDF/DjVu works (`Page:X.djvu/<n>`) and works built from separate image files (`Page:X 01.jpg`, `Page:X, p.1.png`; image = `File:X.jpg` itself, `page_no` = position in the Index). It reads each page's quality first and downloads only pages at `--min-quality` (default 3) or above, up to `--max-pages`; it prints how many were skipped for quality. An Index with no pages, or none at the quality, is "SKIPPED" and nothing is saved.
- Exclusion reasons must not contain `;` (it separates the `flags` column); `load_exclusions` refuses such a file.
- Cleaning rules: `[?]`, `[sic]`, `[illegible]`, `[...]`, `[…]`, `[blank]` are removed from the text (the word before `[?]`/`[sic]` is kept). `{{gap}}` becomes a space; block templates (`c`, `center`, `right`, `r`, `left`) and block tags (`div`, `p`, ...) become line breaks; inline tags are removed without a separator.
- Flags (kept pages, not removed): `uncertain_reading` (had `[?]`/`(?)`), `contains_illegible` (had `[illegible]`/`{illegible text}`/`{{illegible}}`/`[...]`/`[blank]`), `has_strikethrough`, `glued_words` (regex `[a-z][.,;:][A-Z]`), `leftover_markup` (real wiki/HTML symbols only), `unknown_template:<name>`, `many_non_ascii`, `many_templates_dropped` (5+ dropped templates that carried text), `no_quality_tag`.
- `clean_report.json` also holds `out_of_vocab_chars` (characters of kept pages not in the 79-char IAM train vocabulary, with counts and pages; labels are not edited) and `examples` (raw snippet vs cleaned text for up to 3 pages changed by the marker / glue rules). How to treat OOV characters at evaluation time is not decided yet.
- Licence: Wikisource text is CC BY-SA; keep title + revid (saved in the CSVs) for attribution in the report.
- Labels are page-level (whole page text), so evaluation needs line segmentation (`segment_lines`) or page-level CER/WER; decide which before evaluating.

### Wikisource test set (current state)

- Kept: 70 pages across 5 works (Sims 19, Henderson NB1 25, Munday notebook 18, Weston 4, Munday letter 4); Laugesen excluded as typescript, Henderson p1 excluded as cover.
- Excluded via `config/wikisource_exclude.csv` (`work,page_no,reason`; `page_no` `*` = whole work; rows go to `labels_removed.csv` as `excluded: <reason>`):
  - Laugesen diary, whole work: a typescript, not handwriting. Raw files kept for an optional typed control.
  - Henderson NB1 p1: cover with printed enclosure text.
- Cleaning keeps text-bearing templates (innermost first): `taxon`/`place`/`dated`/`w`/`wdl` -> last argument (the displayed word), `sic` -> first argument (as written), `tooltip` -> first argument (shown text, not the hover note), `h`/`uc`/`double underline`/`uc block`/`strike`/`sup` -> content (`strike` also flags `has_strikethrough`), `longdash` -> em dash, `br` -> line break, `ls` -> `ſ` (the page renders `<span class="typographic-long-s">ſ</span>`, so `pa{{ls}}s` = "paſs"; ſ is outside the IAM vocabulary). Wiki tables -> one line per row, cells joined by spaces.
- Whitelist rule: only `nop`, `nopt`, `c/s`, `c/e`, `rule`, `dhr` may be dropped. Any other template is flagged `unknown_template:<name>`, never dropped silently. Add a template to a list in `scrape_wikisource.py` only after checking what it renders.
- Known label noise in Henderson (transcription differs from the handwriting; counts against any model in CER/WER, mention in the report): colon added in times (`11:30` for "11" with a raised "30"); "1905" written above the line is moved into it (`July 28, 1905.`); "+" written as `and`; inserted words (written above with a caret) are moved into the line.
- `uc` keeps the original spelling (e.g. `March`), while the page shows capitals; irrelevant while Laugesen is excluded.

## Working conventions

- Do not modify Part I code without asking. Do not change the facts above without asking.
- Run `python -m pytest tests -q` before every commit that changes `src/scrape_wikisource.py`; commit only if all tests pass, and report the result.
- Keep scripts runnable both locally and on Colab (paths via `ROOT = Path(__file__).resolve().parents[1]`).
- Save every metric run (per-model CER, WER, seconds per line, hardware used) to a file under `results/` or similar, so report numbers are traceable.
- Measure processing time on stated hardware (CPU vs Colab GPU) and never compare times across different hardware without saying so.
