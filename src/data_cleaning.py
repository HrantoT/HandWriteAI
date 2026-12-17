"""Phase 2A: inspect and clean IAM-line metadata.
Flags questionable rows; removes only provably invalid ones."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IAM_DIR = ROOT / "dataset" / "iam"
PROC_DIR = ROOT / "dataset" / "processed"
SHORT_LEN = 3          # lines shorter than this are flagged


# Lines found by visual inspection to be invalid (label does not match the image).
# Each entry needs a note in the report explaining why it was removed.
ILLEGIBLE = {
    "images/train_03822.png",   # dense scribble labelled '#'
    "images/train_01594.png",   # widest line (5,027 px); lower part of the writing is cut off in the dataset image
}


def inspect_metadata(csv_path: Path = IAM_DIR / "labels.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print("Shape:", df.shape)
    print(df.dtypes, "\n")
    print("Missing values:\n", df.isna().sum(), "\n")
    print("Rows per split:\n", df["split"].value_counts(), "\n")
    print("Duplicate image_path:", df["image_path"].duplicated().sum())
    print("Duplicate transcriptions:", df["transcription"].duplicated().sum())

    sizes, md5s, corrupted = [], [], []
    for p in df["image_path"]:
        f = csv_path.parent / p
        try:
            with Image.open(f) as im:
                im.verify()
            with Image.open(f) as im:
                sizes.append(im.size + (im.mode,))
            md5s.append(hashlib.md5(f.read_bytes()).hexdigest())
        except Exception:
            corrupted.append(p)
            sizes.append((None, None, None))
            md5s.append(None)
    df[["width", "height", "mode"]] = pd.DataFrame(sizes, index=df.index)
    df["md5"] = md5s
    df["text_len"] = df["transcription"].str.len()

    print("Corrupted images:", len(corrupted))
    print("Byte-identical images:", df["md5"].dropna().duplicated().sum())
    print(df[["width", "height", "text_len"]].describe())
    print("Image modes:", df["mode"].value_counts().to_dict())
    df.to_csv(csv_path.with_name("labels_inspected.csv"), index=False)
    return df


def clean_iam(csv_path: Path = IAM_DIR / "labels.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    report = {"rows_in": int(len(df))}

    # 1. Text normalization: whitespace only, never the characters themselves
    df["transcription"] = (df["transcription"].fillna("").astype(str)
                           .str.strip().str.replace(r"\s+", " ", regex=True))

    # 2. Remove provably invalid rows: empty text, missing/unreadable image
    empty = df["transcription"] == ""
    widths, heights, bad_img = [], [], []
    for p in df["image_path"]:
        try:
            with Image.open(IAM_DIR / p) as im:
                w, h = im.size
            widths.append(w)
            heights.append(h)
            bad_img.append(False)
        except Exception:
            widths.append(None)
            heights.append(None)
            bad_img.append(True)
    df["width"], df["height"] = widths, heights
    bad_img = pd.Series(bad_img, index=df.index)
    report["removed_empty_text"] = int(empty.sum())
    report["removed_bad_image"] = int(bad_img.sum())
    df = df[~(empty | bad_img)].copy()

    # 2b. Remove lines whose image is not legible handwriting (visual inspection)
    illegible = df["image_path"].isin(ILLEGIBLE)
    report["removed_illegible"] = int(illegible.sum())
    df = df[~illegible].copy()

    # 3. Flags (kept, not removed)
    df["text_len"] = df["transcription"].str.len()
    df["is_short"] = df["text_len"] < SHORT_LEN

    tw = df.loc[df["split"] == "train", "width"]
    q1, q3 = tw.quantile(0.25), tw.quantile(0.75)
    fence = q3 + 1.5 * (q3 - q1)
    df["is_wide_outlier"] = df["width"] > fence
    report["wide_fence_px"] = float(fence)

    df["text_count"] = df.groupby("transcription")["transcription"].transform("size")
    df["is_repeated_text"] = df["text_count"] > 1
    train_texts = set(df.loc[df["split"] == "train", "transcription"])
    df["text_in_train"] = df["transcription"].isin(train_texts) & (df["split"] != "train")

    # 4. Vocabulary from TRAIN only (no test leakage)
    train_chars = Counter("".join(df.loc[df["split"] == "train", "transcription"]))
    vocab = sorted(train_chars)
    other_chars = set("".join(df.loc[df["split"] != "train", "transcription"])) - set(vocab)
    report["vocab_size_train"] = len(vocab)
    report["chars_only_in_val_test"] = sorted(other_chars)

    # 5. Summary
    for s in ["train", "validation", "test"]:
        part = df[df["split"] == s]
        report[f"{s}_rows"] = int(len(part))
        report[f"{s}_short"] = int(part["is_short"].sum())
        report[f"{s}_wide_outliers"] = int(part["is_wide_outlier"].sum())
    report["val_test_rows_with_text_seen_in_train"] = int(df["text_in_train"].sum())
    report["rows_out"] = int(len(df))

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(IAM_DIR / "labels_clean.csv", index=False)
    (PROC_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    (PROC_DIR / "cleaning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nVocabulary (train):", "".join(vocab))
    print("\nShort lines (sample):")
    print(df.loc[df["is_short"], ["image_path", "transcription"]].head(15).to_string(index=False))
    print("\nMost repeated texts:")
    print(df["transcription"].value_counts().head(10).to_string())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--clean", action="store_true")
    a = ap.parse_args()
    if a.inspect or not a.clean:
        inspect_metadata()
    if a.clean:
        clean_iam()