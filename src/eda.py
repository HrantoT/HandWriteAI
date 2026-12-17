"""Phase 2C: exploratory data analysis on the cleaned IAM-line metadata.
Saves charts to dataset/processed/eda/ and a text summary of every number."""
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # save figures, don't open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IAM_DIR = ROOT / "dataset" / "iam"
PROC_DIR = ROOT / "dataset" / "processed"
OUT = PROC_DIR / "eda"
SPLITS = ["train", "validation", "test"]
sns.set_theme(style="whitegrid")

summary: list[str] = []


def say(text: str = ""):
    print(text)
    summary.append(text)


def savefig(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)
    print("saved", name)


def load() -> pd.DataFrame:
    df = pd.read_csv(IAM_DIR / "labels_clean.csv")
    t = df["transcription"]
    df["n_words"] = t.str.split().str.len()
    df["n_upper"] = t.str.count(r"[A-Z]")
    df["n_digit"] = t.str.count(r"[0-9]")
    df["n_punct"] = t.str.count(r"[^A-Za-z0-9 ]")
    df["width_per_char"] = df["width"] / df["text_len"]
    return df


def words(series) -> list[str]:
    """Lower-cased word tokens (tokens that contain at least one letter)."""
    return [w for w in " ".join(series).lower().split() if re.search(r"[a-z]", w)]


# ---------------------------------------------------------------- charts
def chart_split_counts(df):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x="split", order=SPLITS, ax=ax)
    for c in ax.containers:
        ax.bar_label(c)
    ax.set_title("Lines per split")
    savefig(fig, "01_split_counts.png")


def chart_text_length(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="text_len", hue="split", hue_order=SPLITS, bins=40,
                 element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].set_title("Text length (characters), by split")
    sns.boxplot(data=df, x="split", y="text_len", order=SPLITS, ax=axes[1])
    axes[1].set_title("Text length: box plot by split")
    savefig(fig, "02_text_length.png")


def chart_width(df):
    q1, q3 = df.loc[df.split == "train", "width"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="width", hue="split", hue_order=SPLITS, bins=50,
                 element="step", stat="density", common_norm=False, ax=axes[0])
    axes[0].axvline(fence, color="red", ls="--")
    axes[0].set_title(f"Original image width (px); red = outlier fence {fence:.0f}")
    sns.boxplot(data=df, x="split", y="width", order=SPLITS, ax=axes[1])
    axes[1].set_title("Image width: box plot by split")
    savefig(fig, "03_image_width.png")


def chart_width_vs_length(df):
    s = df.sample(min(4000, len(df)), random_state=0)
    r = df[["width", "text_len"]].corr().iloc[0, 1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(s["text_len"], s["width"], s=6, alpha=0.3)
    ax.set_xlabel("text length (characters)")
    ax.set_ylabel("image width (px)")
    ax.set_title(f"Width vs text length (Pearson r = {r:.2f})")
    savefig(fig, "04_width_vs_text_length.png")


def chart_width_per_char(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="width_per_char", bins=50, ax=axes[0])
    axes[0].set_title("Pixels per character (writing size / spacing)")
    sns.boxplot(data=df, x="split", y="width_per_char", order=SPLITS, ax=axes[1])
    axes[1].set_title("Pixels per character by split")
    savefig(fig, "05_width_per_char.png")


def chart_char_frequency(df):
    cnt = Counter("".join(df.loc[df.split == "train", "transcription"]))
    items = cnt.most_common()
    labels = ["[sp]" if c == " " else c for c, _ in items]
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(items)), [n for _, n in items])
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_yscale("log")
    ax.set_title("Character frequency in train (log scale)")
    savefig(fig, "06_char_frequency.png")
    return cnt


def chart_char_share_by_split(df, cnt):
    top = [c for c, _ in cnt.most_common(30)]
    shares = {}
    for s in SPLITS:
        c = Counter("".join(df.loc[df.split == s, "transcription"]))
        tot = sum(c.values())
        shares[s] = [100 * c.get(ch, 0) / tot for ch in top]
    mat = pd.DataFrame(shares, index=["[sp]" if c == " " else c for c in top])
    fig, ax = plt.subplots(figsize=(5, 10))
    sns.heatmap(mat, annot=True, fmt=".1f", cmap="viridis", ax=ax)
    ax.set_title("Share of each character (%), top 30")
    savefig(fig, "07_char_share_by_split.png")
    say(f"Largest difference in a top-30 character share between splits: "
        f"{(mat.max(axis=1) - mat.min(axis=1)).max():.2f} percentage points")


def chart_words(df):
    train_words = Counter(words(df.loc[df.split == "train", "transcription"]))
    top = train_words.most_common(20)
    ranks = np.arange(1, len(train_words) + 1)
    freqs = np.array(sorted(train_words.values(), reverse=True))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh([w for w, _ in top][::-1], [n for _, n in top][::-1])
    axes[0].set_title("20 most frequent words (train)")
    axes[1].loglog(ranks, freqs)
    axes[1].set_xlabel("rank")
    axes[1].set_ylabel("frequency")
    axes[1].set_title("Word frequency vs rank (log-log)")
    savefig(fig, "08_word_frequency.png")
    return train_words


def chart_correlation(df):
    cols = ["width", "text_len", "n_words", "n_upper", "n_digit", "n_punct", "width_per_char"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation of numeric features (Pearson)")
    savefig(fig, "09_correlation.png")
    say("\nPearson correlations with image width:")
    say(corr["width"].round(2).to_string())
    sp = df[cols].corr(method="spearman")["width"].round(2)
    say("\nSpearman correlations with image width:")
    say(sp.to_string())


def chart_samples(df):
    s = df.sample(8, random_state=0)
    fig, axes = plt.subplots(len(s), 1, figsize=(12, 1.7 * len(s)))
    for ax, (_, r) in zip(axes, s.iterrows()):
        ax.imshow(Image.open(IAM_DIR / r["image_path"]), cmap="gray")
        ax.axis("off")
        ax.set_title(f'{r["split"]} | {r["transcription"][:70]}', fontsize=8, loc="left")
    savefig(fig, "10_sample_images.png")


def chart_processed_width():
    p = PROC_DIR / "labels_processed.csv"
    if not p.exists():
        say("\n(labels_processed.csv not found: skipped processed-width chart)")
        return
    pr = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=pr, x="width", bins=50, ax=ax)
    ax.set_title("Width after preprocessing (height 64, cap 1600 px)")
    savefig(fig, "11_processed_width.png")
    say(f"\nProcessed images: {len(pr)}; at the 1600 px cap: {(pr.width >= 1600).sum()} "
        f"({100 * (pr.width >= 1600).mean():.1f}%)")


# --------------------------------------------------------------- numbers
def write_numbers(df, train_words):
    say("=== Lines per split ===")
    say(df["split"].value_counts().reindex(SPLITS).to_string())
    say("\n=== Text length by split ===")
    say(df.groupby("split")["text_len"].describe().reindex(SPLITS).round(2).to_string())
    say("\n=== Original image width by split ===")
    say(df.groupby("split")["width"].describe().reindex(SPLITS).round(1).to_string())
    say("\n=== Pixels per character by split ===")
    say(df.groupby("split")["width_per_char"].describe().reindex(SPLITS).round(1).to_string())

    all_t = df["transcription"]
    say("\n=== Text conventions ===")
    say(f"Lines with a space before punctuation (e.g. 'word .'): "
        f"{100 * all_t.str.contains(r' [,.;:!?)]').mean():.1f}%")
    say(f"Lines starting with a lower-case letter (cut mid-sentence): "
        f"{100 * all_t.str.match(r'^[a-z]').mean():.1f}%")
    say(f"Lines containing digits: {100 * (df['n_digit'] > 0).mean():.1f}%")
    say(f"Lines containing upper-case letters: {100 * (df['n_upper'] > 0).mean():.1f}%")

    say("\n=== Vocabulary ===")
    say(f"Distinct words in train (lower-cased): {len(train_words)}")
    say(f"Words seen only once in train: {100 * np.mean([n == 1 for n in train_words.values()]):.1f}% of word types")
    for s in ["validation", "test"]:
        toks = words(df.loc[df.split == s, "transcription"])
        oov = np.mean([w not in train_words for w in toks])
        say(f"Out-of-vocabulary rate in {s} (words not seen in train): {100 * oov:.1f}%")
    say("\n20 most frequent words (train): " + ", ".join(w for w, _ in train_words.most_common(20)))


def main():
    df = load()
    chart_split_counts(df)
    chart_text_length(df)
    chart_width(df)
    chart_width_vs_length(df)
    chart_width_per_char(df)
    cnt = chart_char_frequency(df)
    chart_char_share_by_split(df, cnt)
    train_words = chart_words(df)
    chart_correlation(df)
    chart_samples(df)
    chart_processed_width()
    write_numbers(df, train_words)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eda_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\nSaved summary to", OUT / "eda_summary.txt")


if __name__ == "__main__":
    main()