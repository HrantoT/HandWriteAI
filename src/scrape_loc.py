"""Phase 3: scrape a Library of Congress "By the People" transcription dataset.

Uses the loc.gov JSON API (?fo=json) and waits between requests.
Steps: check robots.txt -> list datasets / read one item -> find the dataset zip
-> read the CSV (image URL + volunteer transcription) -> download a few page images
-> write labels.csv.
Labels are PAGE-level: use this data for TESTING only, not for line-level training.
"""
import argparse
import io
import logging
import re
import time
import zipfile
from datetime import date
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup  # noqa: F401  (kept for HTML fallbacks)
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
LOC_DIR = ROOT / "dataset" / "loc"
BASE = "https://www.loc.gov"
COLLECTION_URL = BASE + "/collections/selected-datasets/"
UA = {"User-Agent": "HandWriteAI-student-project (university ML course)"}
DELAY_LOC = 6.5        # seconds between requests to www.loc.gov (reported limit: ~10/min)
DELAY_OTHER = 2.0      # other loc.gov hosts (media storage)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("scrape_loc")
_last = 0.0


def get(url: str, **kw) -> requests.Response:
    """GET with a polite delay and retries. Never disguises the client."""
    global _last
    delay = DELAY_LOC if urlparse(url).netloc == "www.loc.gov" else DELAY_OTHER
    for attempt in range(4):
        wait = delay - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        _last = time.time()
        try:
            r = requests.get(url, headers=UA, timeout=60, **kw)
        except requests.RequestException as e:
            log.warning("request failed (%s), retrying", e)
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 429:
            log.warning("rate limited (429), waiting 60 s")
            time.sleep(60)
            continue
        if r.status_code == 403:
            raise SystemExit(f"HTTP 403 Forbidden for {r.url}\nThe server refuses this request. "
                             "Do not retry in a loop. Use the manual route: download the zip "
                             "in your browser and run with --zip (see the notes).")
        return r
    raise RuntimeError(f"Could not fetch {url}")


def robots_allows(path: str) -> bool:
    r = get(BASE + "/robots.txt")
    log.info("robots.txt HTTP status: %s", r.status_code)
    rp = robotparser.RobotFileParser()
    rp.parse(r.text.splitlines())
    return rp.can_fetch(UA["User-Agent"], BASE + path)


def walk_strings(obj):
    """Yield every string inside nested JSON."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from walk_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_strings(v)


# ------------------------------------------------------------------ listing
def list_datasets():
    r = get(COLLECTION_URL, params={
        "fa": "contributor:by the people (program)", "c": 50, "fo": "json"})
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        print("No results in the JSON response. Open the collection page in a browser "
              f"({COLLECTION_URL}) and copy an item id from a /item/<id>/ link.")
    for res in results:
        m = re.search(r"/item/(\d{8,12})", str(res.get("id") or res.get("url") or ""))
        if m:
            print(m.group(1), "|", str(res.get("title", ""))[:100])


# --------------------------------------------------------------------- item
def fetch_item(item_id: str):
    url = f"{BASE}/item/{item_id}/"
    r = get(url, params={"fo": "json"})
    r.raise_for_status()
    data = r.json()
    item = data.get("item", {}) if isinstance(data, dict) else {}
    title = item.get("title", item_id)
    rights = item.get("rights_advisory") or item.get("rights") or item.get("rights_information")
    if isinstance(rights, list):
        rights = " ".join(map(str, rights))
    if not rights:
        rights = "NOT FOUND in JSON - read the item page manually and copy the Rights Advisory"
    zips = sorted({s for s in walk_strings(data) if ".zip" in s.lower() and s.startswith("http")})
    return url, title, rights, zips


def download_zip(item_id: str, zips: list[str], out_dir: Path) -> str:
    if not zips:
        raise SystemExit("No .zip link found in the item's JSON. Use the manual route: open "
                         f"{BASE}/item/{item_id}/ in a browser, download the zip, then run with --zip.")
    print("Zip links found:")
    for z in zips:
        print("  ", z)
    zip_url = zips[-1]                  # last when sorted = highest version (_v2, _v3)
    print("Using:", zip_url)
    r = get(zip_url)
    r.raise_for_status()
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_zip(io.BytesIO(r.content), out_dir)
    return zip_url


def extract_zip(fileobj, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(fileobj) as zf:
        zf.extractall(out_dir / "raw")
        print("Zip contents:", zf.namelist())


def pick(cols, *keywords):
    for c in cols:
        low = re.sub(r"[\s_]", "", c.lower())
        if all(k in low for k in keywords):
            return c
    return None


def load_csv(out_dir: Path):
    csvs = sorted((out_dir / "raw").rglob("*.csv"), key=lambda p: p.stat().st_size)
    if not csvs:
        raise SystemExit("No CSV file inside the zip.")
    path = csvs[-1]
    df = pd.read_csv(path, encoding="utf-8-sig")
    print(f"\nCSV: {path.name} | rows: {len(df)}")
    print("Columns:", list(df.columns))
    img = pick(df.columns, "image", "url") or pick(df.columns, "url")
    txt = pick(df.columns, "transcription")
    status = pick(df.columns, "status")
    camp = pick(df.columns, "campaign")
    if not img or not txt:
        raise SystemExit(f"Could not find image-URL / transcription columns in {list(df.columns)}. "
                         "Send me this list.")
    if status:
        print(f"\nValues of '{status}':\n{df[status].value_counts(dropna=False).to_string()}")
        ok = df[status].astype(str).str.lower().str.contains("complete|approved")
        if ok.any():
            df = df[ok]
    df = df[df[txt].fillna("").astype(str).str.strip() != ""]
    print(f"Rows with a non-empty transcription (after status filter): {len(df)}")
    return path, df, img, txt, camp


# ------------------------------------------------------------------- images
def save_image(url: str, dest: Path, max_side: int = 3000) -> None:
    r = get(url)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content))
    im.load()
    im = im.convert("L")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, quality=90)


def run(item_id: str, n: int, local_zip: str | None = None):
    out_dir = LOC_DIR / item_id
    if local_zip:                                   # manual route
        title, url = f"{item_id} (zip downloaded manually)", f"{BASE}/item/{item_id}/"
        rights = "Read the Rights Advisory on the item page and paste it here"
        zip_url = f"local file: {local_zip}"
        with open(local_zip, "rb") as f:
            extract_zip(io.BytesIO(f.read()), out_dir)
    else:
        if not robots_allows(f"/item/{item_id}/"):
            raise SystemExit("robots.txt does not allow this path for our user agent. Stopping.")
        url, title, rights, zips = fetch_item(item_id)
        print("Title:", title)
        print("Rights advisory:", rights, "\n")
        zip_url = download_zip(item_id, zips, out_dir)

    csv_path, df, img_col, txt_col, camp_col = load_csv(out_dir)

    rows, failed = [], 0
    for i, (_, r) in enumerate(df.head(n).iterrows(), start=1):
        rel = f"{item_id}/images/page_{i:04d}.jpg"
        try:
            save_image(str(r[img_col]), LOC_DIR / rel)
        except Exception as e:
            failed += 1
            log.warning("image %d failed: %s", i, e)
            continue
        rows.append({
            "image_path": rel,
            "transcription": str(r[txt_col]).strip(),
            "writer_id": (str(r[camp_col]) if camp_col else item_id),
            "source_url": str(r[img_col]),
        })
        print(f"saved {rel}")
    pd.DataFrame(rows).to_csv(out_dir / "labels.csv", index=False)
    (out_dir / "source.txt").write_text(
        f"Item page: {url}\nTitle: {title}\nRetrieved: {date.today()}\n"
        f"Zip: {zip_url}\nCSV: {csv_path.name}\nColumns: {list(df.columns)}\n"
        f"Rights advisory: {rights}\n", encoding="utf-8")
    print(f"\nDone: {len(rows)} images saved, {failed} failed -> {out_dir / 'labels.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list By the People datasets")
    ap.add_argument("--item", help="item id, e.g. 2020446971")
    ap.add_argument("--n", type=int, default=10, help="number of pages to download")
    ap.add_argument("--zip", help="path of a dataset zip downloaded manually in a browser")
    a = ap.parse_args()
    if a.list:
        list_datasets()
    if a.item:
        run(a.item, a.n, a.zip)
    if not a.list and not a.item:
        ap.print_help()