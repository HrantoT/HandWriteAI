"""Phase 1: source inspection + IAM-line collection."""
import argparse
import logging
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
IAM_DIR = ROOT / "dataset" / "iam"
IAM_URL = "https://fki.tic.heia-fr.ch/databases/iam-handwriting-database"
HF_API = "https://huggingface.co/api/datasets/Teklia/IAM-line"
UA = {"User-Agent": "HandWriteAI-student-project"}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("scraping")


def check_source_access(url: str) -> dict:
    """Report robots.txt permission and what the page really exposes."""
    parts = urlparse(url)
    rp = robotparser.RobotFileParser(f"{parts.scheme}://{parts.netloc}/robots.txt")
    try:
        rp.read()
        allowed = rp.can_fetch(UA["User-Agent"], url)
    except Exception as e:
        log.warning("robots.txt unreadable: %s", e)
        allowed = None

    info = {"url": url, "robots_allows": allowed}
    try:
        r = requests.get(url, headers=UA, timeout=20)
        info["status"] = r.status_code
        soup = BeautifulSoup(r.text, "html.parser")
        info["title"] = soup.title.get_text(strip=True) if soup.title else None
        kw = ("download", "register", "login", "licen")
        info["relevant_links"] = [
            (a.get_text(strip=True), a["href"])
            for a in soup.find_all("a", href=True)
            if any(k in (a.get_text() + a["href"]).lower() for k in kw)
        ][:15]
    except Exception as e:
        info["error"] = str(e)
    return info


def check_hf_card() -> dict:
    """Read licence/metadata from the Hugging Face API (no scraping needed)."""
    r = requests.get(HF_API, headers=UA, timeout=20)
    r.raise_for_status()
    j = r.json()
    return {"id": j.get("id"), "license": (j.get("cardData") or {}).get("license"),
            "downloads": j.get("downloads"), "last_modified": j.get("lastModified")}


def collect_iam_line() -> pd.DataFrame:
    """Download IAM-line via `datasets`, save PNGs and labels.csv."""
    from datasets import load_dataset

    ds = load_dataset("Teklia/IAM-line")
    img_dir = IAM_DIR / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows, skipped = [], 0
    for split, part in ds.items():
        for i in range(len(part)):
            ex = part[i]
            text = (ex["text"] or "").strip()
            if not text:            # never keep images without ground truth
                skipped += 1
                continue
            name = f"{split}_{i:05d}.png"
            ex["image"].save(img_dir / name)
            rows.append({
                "image_path": f"images/{name}",
                "transcription": text,
                "writer_id": pd.NA,   # NOT provided by IAM-line
                "split": split,       # source-provided split (extra column)
            })
    df = pd.DataFrame(rows)
    df.to_csv(IAM_DIR / "labels.csv", index=False)
    log.info("Saved %d rows (%d skipped for empty text)", len(df), skipped)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="inspect sources only")
    ap.add_argument("--collect", action="store_true", help="download IAM-line")
    args = ap.parse_args()

    if args.check or not args.collect:
        print(check_source_access(IAM_URL))
        print(check_hf_card())
    if args.collect:
        collect_iam_line()