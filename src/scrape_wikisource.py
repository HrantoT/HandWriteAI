"""
scrape_wikisource.py  --  API-based data collection + cleaning of dirty data
(HandWrite AI, test-only set of handwritten pages with volunteer transcriptions)

Source: English Wikisource through the official MediaWiki API (no HTML scraping).
Each Wikisource "Index" page is one scanned work; each "Page:" page holds the
scan number and the volunteer-typed wikitext for it. Labels are PAGE-level,
so this set is TEST-ONLY (see CLAUDE.md decisions).

Steps (run in this order, from the repo root, venv active):
  python src/scrape_wikisource.py --check  --contact you@example.com
  python src/scrape_wikisource.py --find "handwritten letters" --contact you@example.com
  python src/scrape_wikisource.py --collect "Index:Some work.pdf" --max-pages 40 --contact you@example.com
  python src/scrape_wikisource.py --clean

Each work is saved in its own folder, dataset/wikisource/<safe_work_name>/ (labels_raw.csv +
images/), so collecting several works never overwrites earlier ones. --clean reads every work
folder and writes one combined labels_clean.csv, labels_removed.csv and clean_report.json in
dataset/wikisource/. Paths are built from the repo root, so the script works from any folder.

Politeness: descriptive User-Agent with a contact, 1.5 s between requests,
maxlag=5, back-off on 429/503, stops on 403 (never tries to get around it).
Licence: Wikisource text is CC BY-SA; keep the page title + revision id (saved)
for attribution in the report.
"""
import argparse
import csv
import html
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import requests

API = "https://en.wikisource.org/w/api.php"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset" / "wikisource"
DELAY = 1.5
QUALITY_NAMES = {0: "without text", 1: "not proofread", 2: "problematic", 3: "proofread", 4: "validated"}

# Templates that only wrap text: keep their last argument. Every other template is dropped (and counted).
KEEP_TEMPLATES = {"c", "center", "sc", "smaller", "larger", "x-larger", "xx-larger", "uc", "lc",
                  "nowrap", "right", "r", "left", "u", "bold", "em", "italic", "asc", "dropinitial"}

# Kept templates that are blocks on the page: their text goes on its own line.
BLOCK_TEMPLATES = {"c", "center", "right", "r", "left"}
# Dropped templates that stand for horizontal space: replaced by one space, not nothing.
SPACE_TEMPLATES = {"gap"}
# Block-level HTML tags: replaced by a newline. Inline tags (span, sup, small, ...) still become "".
BLOCK_TAG_RE = re.compile(r"</?(?:div|p|center|poem|blockquote|table|tr|td|th|li|ul|ol|h[1-6]|hr)\b[^>]*>", re.I)

# Transcriber / editorial notation (case-insensitive). All markers are removed from the text;
# [ \t]* (not \s*) so a marker at the start of a line never joins it to the line above.
UNCERTAIN_RE = re.compile(r"[ \t]*\[\?\]")                       # "word [?]" -> "word"; flag uncertain_reading
SIC_RE = re.compile(r"[ \t]*\[sic[.!]?\]", re.I)                 # "[sic]", "[sic.]", "[sic!]" -> removed
ILLEGIBLE_RE = re.compile(r"[ \t]*\[(?:illegible|\.\.\.|…|blank)\]", re.I)  # removed; flag contains_illegible
LEFTOVER_RE = re.compile(r"[{}\[\]|]|&\w+;")                     # real wiki / HTML leftovers
GLUED_RE = re.compile(r"[a-z][.,;:][A-Z]")                       # "hours.Yrs": words glued by lost markup
VOCAB_PATH = ROOT / "dataset" / "processed" / "vocab.json"      # 79-char IAM train vocabulary (data_cleaning.py)


# ------------------------------------------------------------------ API helper
def api(session, **params):
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    for attempt in range(5):
        r = session.get(API, params=params, timeout=30)
        if r.status_code == 403:
            sys.exit("HTTP 403 from Wikisource: stopping (not trying to bypass). Check the User-Agent / contact.")
        if r.status_code in (429, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        if data.get("error", {}).get("code") == "maxlag":
            time.sleep(5)
            continue
        if "error" in data:
            sys.exit(f"API error: {data['error']}")
        time.sleep(DELAY)
        return data
    sys.exit("Too many retries; try again later.")


def api_all(session, **params):
    """Follow 'continue' for list queries; yields each response."""
    cont = {}
    while True:
        data = api(session, **params, **cont)
        yield data
        if "continue" not in data:
            return
        cont = data["continue"]


def make_session(contact):
    s = requests.Session()
    s.headers["User-Agent"] = f"HandWriteAI-student-project/0.1 (university coursework; contact: {contact})"
    return s


def namespace_ids(session):
    data = api(session, action="query", meta="siteinfo", siprop="namespaces")
    ids = {}
    for nid, ns in data["query"]["namespaces"].items():
        if ns.get("canonical") in ("Page", "Index"):
            ids[ns["canonical"]] = int(nid)
    return ids


# ------------------------------------------------------------------ cleaning
def parse_quality(raw):
    m = re.search(r'<pagequality\s+level="(\d)"', raw or "")
    return int(m.group(1)) if m else None


def strip_templates(text, separators=True):
    """Remove {{...}} from the innermost level out. Returns (text, number_of_dropped_templates).
    With separators=True, block templates go on their own line and space templates become a
    space, so words on either side are not glued together (separators=False: old behaviour)."""
    dropped = 0
    pat = re.compile(r"\{\{([^{}]*)\}\}")
    for _ in range(12):
        def repl(m):
            nonlocal dropped
            parts = m.group(1).split("|")
            name = parts[0].strip().lower()
            if name in KEEP_TEMPLATES and len(parts) > 1:
                block = separators and name in BLOCK_TEMPLATES
                return f"\n{parts[-1]}\n" if block else parts[-1]
            if name in SPACE_TEMPLATES:
                return " " if separators else ""
            dropped += 1
            return ""
        new = pat.sub(repl, text)
        if new == text:
            break
        text = new
    return text, dropped


def glue_key(raw, words_new, words_old):
    """Where the separators changed the words: the raw wikitext from the first word that differs
    to the next word, with the markup in between (for the report snippet)."""
    i = next((k for k, (a, b) in enumerate(zip(words_new, words_old)) if a != b), None)
    if i is None or i + 1 >= len(words_new):
        return ""
    gap = r"(?:\{\{[^{}]*\}\}|<[^>]+>|\s)*"
    m = re.search(re.escape(words_new[i]) + gap + re.escape(words_new[i + 1]), raw or "")
    return m.group(0) if m else ""


def clean_wikitext(raw, separators=True):
    """Wikitext of a Page: page -> (clean_text_with_newlines, info_dict).
    info["glue_fixed"] is True when the separators (block template / space template / block tag)
    changed the words of the page compared with removing that markup with nothing in its place."""
    info = {"dropped_templates": 0, "uncertain_reading": False, "contains_illegible": False,
            "sic_removed": 0, "glue_fixed": False, "glue_key": "", "marker_spots": []}
    t = raw or ""
    t = re.sub(r"<noinclude>.*?</noinclude>", "", t, flags=re.S)         # page header/footer
    t = re.sub(r"<pagequality[^>]*/>", "", t)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)                 # footnotes
    t = re.sub(r"<ref[^>]*/>", "", t)
    t, info["dropped_templates"] = strip_templates(t, separators)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)              # [[a|b]] -> b
    t = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", t)                  # [url label] -> label
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    t = BLOCK_TAG_RE.sub("\n" if separators else "", t)                   # block tags -> newline
    t = re.sub(r"<[^>]+>", "", t)                                         # inline tags -> nothing
    t = re.sub(r"'{2,}", "", t)                                           # bold / italic
    t = html.unescape(t).replace("\u00a0", " ")                           # also turns &#91; &#93; into [ ]
    for rx in (UNCERTAIN_RE, SIC_RE, ILLEGIBLE_RE):                       # remember where markers were
        info["marker_spots"] += [m.group(0).strip() for m in rx.finditer(t)]
    t, n_uncertain = UNCERTAIN_RE.subn("", t)                             # drop "[?]", keep the word
    info["uncertain_reading"] = n_uncertain > 0
    t, info["sic_removed"] = SIC_RE.subn("", t)                           # drop "[sic]", keep the word
    t, n_illegible = ILLEGIBLE_RE.subn("", t)                             # drop "[illegible]" etc.
    info["contains_illegible"] = n_illegible > 0
    t = re.sub(r"-\n(?=[a-z])", "", t)                                    # end-of-line hyphenation
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)                                      # blank lines
    t = "\n".join(line.strip() for line in t.split("\n")).strip()
    if separators:                                                        # compare with the old way
        old, _ = clean_wikitext(raw, separators=False)
        if old.split() != t.split():
            info["glue_fixed"] = True
            info["glue_key"] = glue_key(raw, t.split(), old.split())
    return t, info


def quality_flags(clean, info, level, min_level):
    flags = []
    if not clean:
        flags.append("empty")
    elif len(clean) < 20:
        flags.append("too_short")
    if level is None:
        flags.append("no_quality_tag")
    elif level < min_level:
        flags.append(f"quality_{level}_below_{min_level}")
    # The editorial markers ([?], [sic], [illegible], [...], [blank]) are already removed from
    # `clean`, so this only fires on real wiki / HTML leftovers.
    if LEFTOVER_RE.search(clean):
        flags.append("leftover_markup")
    if info.get("uncertain_reading"):
        flags.append("uncertain_reading")
    if info.get("contains_illegible"):
        flags.append("contains_illegible")
    if GLUED_RE.search(clean):
        flags.append("glued_words")
    if clean and sum(ord(c) > 127 for c in clean) / len(clean) > 0.05:
        flags.append("many_non_ascii")
    if info["dropped_templates"] >= 5:
        flags.append("many_templates_dropped")
    return flags


# ------------------------------------------------------------------ commands
def cmd_check(session):
    ids = namespace_ids(session)
    print("namespace ids:", ids)
    if "Page" not in ids or "Index" not in ids:
        sys.exit("Could not find the Page/Index namespaces. Paste this output to Claude.")
    data = api(session, action="query", list="allpages", apnamespace=ids["Page"], aplimit=3)
    print("first Page: titles:", [p["title"] for p in data["query"]["allpages"]])
    print("API reachable.")


def cmd_find(session, query, limit=20):
    ids = namespace_ids(session)
    data = api(session, action="query", list="search", srsearch=query,
               srnamespace=ids["Index"], srlimit=limit)
    for hit in data["query"]["search"]:
        snippet = re.sub(r"<[^>]+>", "", hit.get("snippet", ""))[:100]
        print(f"- {hit['title']}   {snippet}")
    print("\nOpen candidates on en.wikisource.org and LOOK at the scans: keep only real handwriting.")


def page_no(title):
    m = re.search(r"/(\d+)$", title)
    return int(m.group(1)) if m else None


def safe_work_name(name):
    """Work title -> folder name: letters, digits, '.', '_', '-' only; max 100 characters."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return safe[:100] or "work"


def cmd_collect(session, index_title, max_pages):
    ids = namespace_ids(session)
    name = index_title.split(":", 1)[1] if index_title.startswith("Index:") else index_title
    titles = []
    for data in api_all(session, action="query", list="allpages", apnamespace=ids["Page"],
                        apprefix=name + "/", aplimit=500):
        titles += [p["title"] for p in data["query"]["allpages"]]
    if not titles:
        print(f"SKIPPED {index_title}: it has no 'Page:{name}/<number>' pages. This is usually a "
              "single-image work, which this script does not handle. Nothing was saved.")
        return None
    titles = sorted(titles, key=lambda t: page_no(t) or 0)
    print(f"{len(titles)} Page: pages under {index_title}; taking up to {max_pages}")
    titles = titles[:max_pages]
    work_dir = OUT / safe_work_name(name)
    (work_dir / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        data = api(session, action="query", titles="|".join(batch), prop="revisions",
                   rvprop="content|ids", rvslots="main")
        for p in data["query"]["pages"]:
            if p.get("missing"):
                continue
            rev = p["revisions"][0]
            raw = rev["slots"]["main"]["content"]
            rows.append({"index_title": index_title, "title": p["title"],
                         "page_no": page_no(p["title"]), "revid": rev["revid"],
                         "quality": parse_quality(raw), "image_file": "", "image_url": "",
                         "raw_wikitext": raw})
    if not rows:
        print(f"SKIPPED {index_title}: all listed Page: pages were missing. Nothing was saved.")
        return None
    rows.sort(key=lambda r: r["page_no"] or 0)
    for r in rows:
        r["image_file"], r["image_url"] = fetch_image(session, r["title"], r["page_no"], work_dir)
    with open(work_dir / "labels_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    got = sum(bool(r["image_file"]) for r in rows)
    print(f"saved {len(rows)} rows, {got} images -> {work_dir}")
    return work_dir


def fetch_image(session, page_title, number, work_dir):
    """Scan image for one Page: page, via the File: page's page-N thumbnail. Returns (file, url)."""
    if number is None:
        return "", ""
    file_title = "File:" + page_title.split(":", 1)[1].rsplit("/", 1)[0]
    data = api(session, action="query", titles=file_title, prop="imageinfo", iiprop="url",
               iiurlwidth=1600, iiurlparam=f"page{number}-1600px")
    pages = data["query"]["pages"]
    info = (pages[0].get("imageinfo") or [{}])[0] if pages else {}
    url = info.get("thumburl") or ""
    if not url:
        return "", ""
    r = session.get(url, timeout=60)
    time.sleep(DELAY)
    if r.status_code != 200:
        return "", url
    ext = ".png" if url.lower().split("?")[0].endswith(".png") else ".jpg"
    fname = f"p{number:04d}{ext}"
    (work_dir / "images" / fname).write_bytes(r.content)
    return f"images/{fname}", url


def rules_applied(info):
    """Which marker / glue rules changed this page (used to pick report examples)."""
    rules = []
    if info["glue_fixed"]:
        rules.append("glue_fixed")
    if info["uncertain_reading"]:
        rules.append("uncertain_reading")
    if info["sic_removed"]:
        rules.append("sic_removed")
    if info["contains_illegible"]:
        rules.append("contains_illegible")
    return rules


def raw_snippet(raw, key, pad=60):
    """Part of the raw wikitext around `key` (the first place a rule changed the page)."""
    i = raw.find(key) if key else -1
    if i < 0:
        return raw[:300]
    return raw[max(0, i - pad):i + len(key) + pad]


def pick_examples(candidates, n=3):
    """Before/after examples for the report: only pages changed by the marker or glued-words
    rules, one example per page, in collection order, at most n."""
    out = []
    for c in candidates:
        if not c["rules"]:
            continue
        key = c["glue_key"] or (c["marker_spots"] or [""])[0]
        out.append({"work": c["work"], "title": c["title"], "revid": c["revid"], "flags": c["flags"],
                    "rules": c["rules"], "raw_snippet": raw_snippet(c["raw_wikitext"], key),
                    "clean_text": c["clean_text"]})
        if len(out) == n:
            break
    return out


def out_of_vocab_chars(rows, vocab_path=None):
    """Characters of the kept Wikisource labels (text_oneline) that are not in the IAM-line train
    vocabulary, with counts and pages. Labels are not changed."""
    vocab_path = Path(vocab_path or VOCAB_PATH)
    if not vocab_path.exists():
        return {"error": f"vocabulary not found: {vocab_path} (run src/data_cleaning.py --clean)"}
    vocab = set(json.loads(vocab_path.read_text(encoding="utf-8")))
    counts, pages, total = Counter(), {}, 0
    for r in rows:
        total += len(r["text_oneline"])
        for ch in r["text_oneline"]:
            if ch not in vocab:
                counts[ch] += 1
                if r["title"] not in pages.setdefault(ch, []):
                    pages[ch].append(r["title"])
    try:
        shown = vocab_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = str(vocab_path)
    return {"vocab_file": shown, "vocab_size": len(vocab),
            "scope": "text_oneline of the kept pages (labels_clean.csv)", "chars_checked": total,
            "chars": [{"char": ch, "codepoint": f"U+{ord(ch):04X}",
                       "name": unicodedata.name(ch, "UNKNOWN"), "count": n, "pages": pages[ch]}
                      for ch, n in counts.most_common()]}


def cmd_clean(min_level):
    csv.field_size_limit(10**8)                     # long wikitext pages
    work_dirs = sorted(p.parent for p in OUT.glob("*/labels_raw.csv"))
    if not work_dirs:
        sys.exit(f"No <work>/labels_raw.csv under {OUT}: run --collect first.")
    rows_in, kept, removed, flag_counts, per_work, candidates = 0, [], [], {}, {}, []
    hard = {"empty", "too_short", "no_image"}
    for wd in work_dirs:
        with open(wd / "labels_raw.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        rows_in += len(rows)
        stats = per_work.setdefault(wd.name, {"rows_in": len(rows), "kept": 0, "removed": 0})
        for r in rows:
            level = int(r["quality"]) if r["quality"] not in ("", "None") else None
            clean, info = clean_wikitext(r["raw_wikitext"])
            flags = quality_flags(clean, info, level, min_level)
            if not r["image_file"]:
                flags.append("no_image")
            for fl in flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
            out = {"work": wd.name, "index_title": r.get("index_title", ""), "title": r["title"],
                   "page_no": r["page_no"], "revid": r["revid"], "quality": level,
                   "image_file": f"{wd.name}/{r['image_file']}" if r["image_file"] else "",
                   "text": clean, "text_oneline": " ".join(clean.split()), "flags": ";".join(flags)}
            # Remove what is clearly unusable or below the quality level; other flags are kept.
            bad = hard & set(flags) or any(f.startswith("quality_") for f in flags)
            (removed if bad else kept).append(out)
            stats["removed" if bad else "kept"] += 1
            candidates.append({"work": wd.name, "title": r["title"], "revid": r["revid"],
                               "flags": out["flags"], "raw_wikitext": r["raw_wikitext"],
                               "clean_text": clean, "rules": rules_applied(info),
                               "glue_key": info["glue_key"], "marker_spots": info["marker_spots"]})
    fields = ["work", "index_title", "title", "page_no", "revid", "quality", "image_file",
              "text", "text_oneline", "flags"]
    for name, data in (("labels_clean.csv", kept), ("labels_removed.csv", removed)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(data)
    report = {"works": len(work_dirs), "rows_in": rows_in, "rows_kept": len(kept),
              "rows_removed": len(removed), "min_quality_level": min_level,
              "quality_names": QUALITY_NAMES, "flag_counts": flag_counts, "per_work": per_work,
              "out_of_vocab_chars": out_of_vocab_chars(kept),
              "examples": pick_examples(candidates, 3)}
    (OUT / "clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contact", default="unknown@example.com", help="your e-mail, put in the User-Agent")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--find", metavar="QUERY")
    ap.add_argument("--collect", metavar="INDEX_TITLE")
    ap.add_argument("--max-pages", type=int, default=40)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--min-quality", type=int, default=3, help="3 = proofread, 4 = validated")
    a = ap.parse_args()
    if a.clean:
        return cmd_clean(a.min_quality)
    if a.contact == "unknown@example.com":
        print("Tip: pass --contact your@email so Wikimedia can reach you if needed.")
    s = make_session(a.contact)
    if a.check:
        cmd_check(s)
    elif a.find:
        cmd_find(s, a.find)
    elif a.collect:
        cmd_collect(s, a.collect, a.max_pages)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
