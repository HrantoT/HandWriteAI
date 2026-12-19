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
  python src/scrape_wikisource.py --collect "Index:Some work.pdf" --max-pages 40 --min-quality 3 --contact you@example.com
  python src/scrape_wikisource.py --clean
  python src/scrape_wikisource.py --manifest     # freeze kept pages -> config/wikisource_test_manifest.csv

Each work is saved in its own folder, dataset/wikisource/<safe_work_name>/ (labels_raw.csv +
images/), so collecting several works never overwrites earlier ones. --clean reads every work
folder and writes one combined labels_clean.csv, labels_removed.csv and clean_report.json in
dataset/wikisource/. Paths are built from the repo root, so the script works from any folder.

--collect lists pages with list=proofreadpagesinindex (Index order; works for PDF/DjVu works and
for works made of separate image files, Page:X 01.jpg), reads each page's quality level first and
downloads only pages at --min-quality (default 3) or above, up to --max-pages.

Politeness: descriptive User-Agent with a contact, 1.5 s between requests,
maxlag=5, back-off on 429/503, stops on 403 (never tries to get around it).
Licence: Wikisource text is CC BY-SA; keep the page title + revision id (saved)
for attribution in the report.
"""
import argparse
import csv
import hashlib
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

# Template policy (names compared in lower case). Templates are resolved innermost first, so
# nested ones like {{h|{{uc|March}} 20th.}} become "March 20th.".
# 1. Wrappers: keep their content (last argument).
KEEP_TEMPLATES = {"c", "center", "sc", "smaller", "larger", "x-larger", "xx-larger", "uc", "lc",
                  "nowrap", "right", "r", "left", "u", "bold", "em", "italic", "asc", "dropinitial",
                  "h", "double underline", "uc block", "strike", "sup"}
# 2. Semantic templates whose LAST argument is the written text ({{taxon|Latin|written}},
#    {{place|link|written}}, {{dated|ISO|written}}, {{w|article|shown}}, {{wdl|Q-id|shown}});
#    with one argument, that argument.
TEXT_LAST_TEMPLATES = {"taxon", "place", "dated", "w", "wdl"}
# 3. Keep the FIRST argument (what is on the page): {{SIC|as written|correction}},
#    {{tooltip|shown text|hover note}}.
TEXT_FIRST_TEMPLATES = {"sic", "tooltip"}
# 4. Templates that stand for a character on the page. {{ls}} renders on the page as
#    <span class="typographic-long-s">ſ</span> (LATIN SMALL LETTER LONG S): "pa{{ls}}s" -> "paſs".
CHAR_TEMPLATES = {"longdash": "—", "ls": "ſ", "br": "\n"}   # long dash -> EM DASH; br -> line break
# 5. Kept templates that are blocks on the page: their text goes on its own line.
BLOCK_TEMPLATES = {"c", "center", "right", "r", "left", "h", "uc block"}
# 6. Templates that stand for horizontal space: one space.
SPACE_TEMPLATES = {"gap"}
# 7. The ONLY templates that may be dropped (layout, no text); replaced by a line break.
DROP_TEMPLATES = {"nop", "nopt", "c/s", "c/e", "rule", "dhr"}   # dhr: blank vertical space
# 8. Editorial markers without text: removed, page flagged.
MARKER_TEMPLATES = {"illegible": "contains_illegible"}
STRIKE_TEMPLATES = {"strike"}                                    # text kept, flag has_strikethrough
# Any other template: dropped, but the page gets the flag "unknown_template:<name>".

# Block-level HTML tags: replaced by a newline. Inline tags (span, sup, small, ...) still become "".
BLOCK_TAG_RE = re.compile(r"</?(?:div|p|center|poem|blockquote|table|tr|td|th|li|ul|ol|h[1-6]|hr)\b[^>]*>", re.I)
STRIKE_TAG_RE = re.compile(r"<(?:s|del|strike)\b[^>]*>", re.I)   # HTML strikethrough: text kept, flagged

# Transcriber / editorial notation (case-insensitive). All markers are removed from the text;
# [ \t]* (not \s*) so a marker at the start of a line never joins it to the line above.
UNCERTAIN_RE = re.compile(r"[ \t]*(?:\[\?\]|\(\?\))")            # "word [?]" / "word (?)" -> "word"
SIC_RE = re.compile(r"[ \t]*\[sic[.!]?\]", re.I)                 # "[sic]", "[sic.]", "[sic!]" -> removed
ILLEGIBLE_RE = re.compile(r"[ \t]*(?:\[(?:illegible|\.\.\.|…|blank)\]|\{illegible(?: text)?\})", re.I)
LEFTOVER_RE = re.compile(r"[{}\[\]|]|&\w+;")                     # real wiki / HTML leftovers
GLUED_RE = re.compile(r"[a-z][.,;:][A-Z]")                       # "hours.Yrs": words glued by lost markup
VOCAB_PATH = ROOT / "dataset" / "processed" / "vocab.json"      # 79-char IAM train vocabulary (data_cleaning.py)
EXCLUDE_PATH = ROOT / "config" / "wikisource_exclude.csv"       # pages excluded by hand: work,page_no,reason
MANIFEST_PATH = ROOT / "config" / "wikisource_test_manifest.csv"  # frozen list of kept test pages (--manifest)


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
    """Resolve {{...}} from the innermost level out, following the template policy above.
    Returns (text, stats): stats["dropped_text"] = dropped templates that carried text,
    stats["unknown"] = Counter of unknown template names (dropped, flagged), stats["flags"] = set
    of page flags from marker / strike templates, stats["sic"] = number of {{sic}} markers removed.
    With separators=False, block / space / drop templates leave nothing behind (used only to
    measure whether the separators prevented glued words)."""
    stats = {"dropped_text": 0, "unknown": Counter(), "flags": set(), "sic": 0}
    pat = re.compile(r"\{\{([^{}]*)\}\}")
    for _ in range(12):
        def repl(m):
            parts = m.group(1).split("|")
            name, args = parts[0].strip().lower(), parts[1:]
            if name in TEXT_LAST_TEMPLATES and args:
                return args[-1]
            if name in TEXT_FIRST_TEMPLATES:
                if args:
                    return args[0]
                if name != "sic":
                    return ""
                stats["sic"] += 1                                     # bare {{sic}}: like "[sic]"
                return ""
            if name in KEEP_TEMPLATES and args:
                if name in STRIKE_TEMPLATES:
                    stats["flags"].add("has_strikethrough")
                block = separators and name in BLOCK_TEMPLATES
                return f"\n{args[-1]}\n" if block else args[-1]
            if name in CHAR_TEMPLATES:
                return CHAR_TEMPLATES[name]
            if name in SPACE_TEMPLATES:
                return " " if separators else ""
            if name in DROP_TEMPLATES:
                return "\n" if separators else ""
            if name in MARKER_TEMPLATES:
                stats["flags"].add(MARKER_TEMPLATES[name])
                return ""
            stats["unknown"][name] += 1                                # never dropped silently
            if args:
                stats["dropped_text"] += 1
            return ""
        new = pat.sub(repl, text)
        if new == text:
            break
        text = new
    return text, stats


TABLE_LINE_RE = re.compile(r"^\s*(\{\||\|\}|\|-|\|\+|\||!)")


def _cell_text(cell):
    """'style="x" | content' -> 'content'; plain cells unchanged."""
    if "|" in cell:
        attrs, content = cell.split("|", 1)
        if "=" in attrs:
            return content.strip()
    return cell.strip()


def convert_tables(text):
    """Wiki tables -> one line per row, cells joined by single spaces. Works even when the
    table's opening '{|' sits in the (removed) page header, as on Henderson p25."""
    out, row, in_table = [], [], False

    def flush():
        if row:
            out.append(" ".join(c for c in row if c))
            row.clear()
    for line in text.split("\n"):
        m = TABLE_LINE_RE.match(line)
        if not m:
            if in_table:
                flush()
                in_table = False
            out.append(line)
            continue
        in_table = True
        tok, rest = m.group(1), line[m.end():]
        if tok in ("{|", "|}", "|-"):                                 # table start / end / new row
            flush()
            continue
        if tok == "|+":                                               # caption: its own line
            flush()
            out.append(rest.strip())
            continue
        sep = "!!" if tok == "!" else "||"
        row.extend(_cell_text(c) for c in rest.split(sep))
    flush()
    return "\n".join(out)


def glue_key(raw, words_new, words_old):
    """Where the separators changed the words: the raw wikitext from the first word that differs
    to the next word, with the markup in between (for the report snippet)."""
    i = next((k for k, (a, b) in enumerate(zip(words_new, words_old)) if a != b), None)
    if i is None or i + 1 >= len(words_new):
        return ""
    gap = r"(?:\{\{[^{}]*\}\}|<[^>]+>|\s)*"
    m = re.search(re.escape(words_new[i]) + gap + re.escape(words_new[i + 1]), raw or "")
    return m.group(0) if m else ""


def _marker_gap(m):
    """Replacement for an uncertain marker: one space if a space stood before it and a word
    follows directly ("& (?)ll" -> "& ll"), otherwise nothing (line start/end, punctuation)."""
    s, end = m.string, m.end()
    had_space = m.group(0)[:1] in (" ", "\t")
    return " " if had_space and end < len(s) and s[end].isalnum() else ""


def clean_wikitext(raw, separators=True):
    """Wikitext of a Page: page -> (clean_text_with_newlines, info_dict).
    info["glue_fixed"] is True when the separators (block template / space template / block tag)
    changed the words of the page compared with removing that markup with nothing in its place."""
    info = {"dropped_text_templates": 0, "unknown_templates": [], "template_flags": [],
            "has_strikethrough": False, "uncertain_reading": False, "contains_illegible": False,
            "sic_removed": 0, "glue_fixed": False, "glue_key": "", "marker_spots": []}
    t = raw or ""
    t = re.sub(r"<noinclude>.*?</noinclude>", "", t, flags=re.S)         # page header/footer
    t = re.sub(r"<pagequality[^>]*/>", "", t)
    t = re.sub(r"<!--.*?-->", "", t, flags=re.S)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)                 # footnotes
    t = re.sub(r"<ref[^>]*/>", "", t)
    t, st = strip_templates(t, separators)
    info["dropped_text_templates"] = st["dropped_text"]
    info["unknown_templates"] = sorted(st["unknown"])
    info["template_flags"] = sorted(st["flags"])
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)              # [[a|b]] -> b
    t = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", t)                  # [url label] -> label
    t = re.sub(r"<nowiki>(.*?)</nowiki>", r"\1", t, flags=re.S)           # literal text
    t = convert_tables(t)                                                 # after templates and links
    t = re.sub(r"(?m)^:+[ \t]*", "", t)                                   # ":" indentation markup
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.I)
    info["has_strikethrough"] = "has_strikethrough" in st["flags"] or bool(STRIKE_TAG_RE.search(t))
    t = BLOCK_TAG_RE.sub("\n" if separators else "", t)                   # block tags -> newline
    t = re.sub(r"<[^>]+>", "", t)                                         # inline tags -> nothing
    t = re.sub(r"'{2,}", "", t)                                           # bold / italic
    t = html.unescape(t).replace("\u00a0", " ")                           # also turns &#91; &#93; into [ ]
    for rx in (UNCERTAIN_RE, SIC_RE, ILLEGIBLE_RE):                       # remember where markers were
        info["marker_spots"] += [m.group(0).strip() for m in rx.finditer(t)]
    t, n_uncertain = UNCERTAIN_RE.subn(_marker_gap, t)                    # drop "[?]", keep the word
    info["uncertain_reading"] = n_uncertain > 0
    t, info["sic_removed"] = SIC_RE.subn("", t)                           # drop "[sic]", keep the word
    t, n_illegible = ILLEGIBLE_RE.subn("", t)                             # drop "[illegible]" etc.
    info["contains_illegible"] = n_illegible > 0 or "contains_illegible" in st["flags"]
    info["sic_removed"] += st["sic"]
    t = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", t)                       # end-of-line hyphenation (not "---")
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
    if info.get("has_strikethrough"):
        flags.append("has_strikethrough")
    if GLUED_RE.search(clean):
        flags.append("glued_words")
    if clean and sum(ord(c) > 127 for c in clean) / len(clean) > 0.05:
        flags.append("many_non_ascii")
    for name in info.get("unknown_templates", []):                      # dropped: never silent
        flags.append(f"unknown_template:{name}")
    if info.get("dropped_text_templates", 0) >= 5:                      # only templates that carried text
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


IMAGE_EXT_RE = re.compile(r"\.(?:png|jpe?g|gif|tiff?|webp)$", re.I)   # Page:X.png = one image file


def list_index_pages(session, index_title):
    """All Page: pages of an Index, in the Index's own page order: [(title, page_no)].
    Works for PDF/DjVu works (Page:X.djvu/<n>) and for works built from separate image files
    (Page:X 01.jpg). page_no = the /<n> of the title, else the position in the list (1-based)."""
    pages = []
    for data in api_all(session, action="query", list="proofreadpagesinindex",
                        prppiititle=index_title, prppiiprop="ids|title"):
        for p in data.get("query", {}).get("proofreadpagesinindex", []):
            pos = p.get("pageoffset") or len(pages) + 1
            pages.append((p["title"], page_no(p["title"]) or pos))
    return pages


def cmd_collect(session, index_title, max_pages, min_quality=3):
    """Save up to max_pages pages of one Index whose quality level is >= min_quality.
    The quality level is read from each page's wikitext BEFORE any image is downloaded;
    pages below it (or without a quality tag) are skipped and counted."""
    name = index_title.split(":", 1)[1] if index_title.startswith("Index:") else index_title
    index_title = "Index:" + name
    pages = list_index_pages(session, index_title)
    if not pages:
        print(f"SKIPPED {index_title}: the Index lists no Page: pages. Nothing was saved.")
        return None
    print(f"{len(pages)} Page: pages in {index_title}; taking up to {max_pages} "
          f"at quality >= {min_quality} ({QUALITY_NAMES.get(min_quality, min_quality)})")
    rows, skipped_quality, no_tag, missing = [], 0, 0, 0
    for i in range(0, len(pages), 20):
        if len(rows) >= max_pages:
            break
        batch = pages[i:i + 20]
        data = api(session, action="query", titles="|".join(t for t, _ in batch), prop="revisions",
                   rvprop="content|ids", rvslots="main")
        q = data["query"]
        alias = {n["from"]: n["to"] for n in q.get("normalized", [])}
        by_title = {p["title"]: p for p in q.get("pages", [])}
        for title, no in batch:                                   # keep the Index order
            if len(rows) >= max_pages:
                break
            p = by_title.get(alias.get(title, title))
            if not p or p.get("missing") or not p.get("revisions"):
                missing += 1                                      # page not created yet
                continue
            rev = p["revisions"][0]
            raw = rev["slots"]["main"]["content"]
            level = parse_quality(raw)
            if level is None or level < min_quality:
                skipped_quality += 1
                no_tag += level is None
                continue
            rows.append({"index_title": index_title, "title": p["title"], "page_no": no,
                         "revid": rev["revid"], "quality": level, "image_file": "", "image_url": "",
                         "raw_wikitext": raw})
    print(f"skipped {skipped_quality} pages below quality {min_quality}"
          + (f" ({no_tag} without a quality tag)" if no_tag else "")
          + (f"; {missing} pages not created yet" if missing else ""))
    if not rows:
        print(f"SKIPPED {index_title}: no page at quality >= {min_quality}. Nothing was saved.")
        return None
    work_dir = OUT / safe_work_name(name)
    (work_dir / "images").mkdir(parents=True, exist_ok=True)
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
    """Scan image for one Page: page (1,600 px thumbnail). Returns (file, url).
    Page:X.djvu/<n> or Page:X.pdf/<n> -> page <n> of File:X.djvu / File:X.pdf;
    Page:X.png / Page:X.jpg (no /<n>) -> File:X.png itself. `number` names the saved file."""
    if number is None:
        return "", ""
    name = page_title.split(":", 1)[1]
    n_in_title = page_no(page_title)
    if n_in_title is None and IMAGE_EXT_RE.search(name):                 # separate image file
        data = api(session, action="query", titles="File:" + name, prop="imageinfo",
                   iiprop="url", iiurlwidth=1600)
    elif n_in_title is not None:                                         # page of a PDF / DjVu
        data = api(session, action="query", titles="File:" + name.rsplit("/", 1)[0],
                   prop="imageinfo", iiprop="url", iiurlwidth=1600,
                   iiurlparam=f"page{n_in_title}-1600px")
    else:
        return "", ""
    pages = data["query"]["pages"]
    info = (pages[0].get("imageinfo") or [{}])[0] if pages else {}
    url = info.get("thumburl") or info.get("url") or ""                  # small originals: no thumb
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


def load_exclusions(path=None):
    """config/wikisource_exclude.csv -> {(work, page_no): reason}. page_no "*" = every page of
    that work. Missing file -> no exclusions."""
    path = Path(path or EXCLUDE_PATH)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        out = {(r["work"].strip(), str(r["page_no"]).strip()): r["reason"].strip()
               for r in csv.DictReader(f) if r.get("work")}
    bad = [k for k, reason in out.items() if ";" in reason]
    if bad:                                     # ";" separates flags in labels_*.csv
        sys.exit(f"{path}: a reason must not contain ';' (it separates the flags column): {bad}")
    return out


def cmd_clean(min_level):
    csv.field_size_limit(10**8)                     # long wikitext pages
    work_dirs = sorted(p.parent for p in OUT.glob("*/labels_raw.csv"))
    if not work_dirs:
        sys.exit(f"No <work>/labels_raw.csv under {OUT}: run --collect first.")
    rows_in, kept, removed, flag_counts, per_work, candidates = 0, [], [], {}, {}, []
    exclusions, excluded_seen, excluded_pages = load_exclusions(), set(), 0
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
            key = next((k for k in ((wd.name, str(r["page_no"])), (wd.name, "*")) if k in exclusions), None)
            if key:                                                   # excluded by hand (config)
                flags.insert(0, f"excluded: {exclusions[key]}")
                excluded_seen.add(key)
                excluded_pages += 1
            for fl in flags:
                flag_counts[fl] = flag_counts.get(fl, 0) + 1
            out = {"work": wd.name, "index_title": r.get("index_title", ""), "title": r["title"],
                   "page_no": r["page_no"], "revid": r["revid"], "quality": level,
                   "image_file": f"{wd.name}/{r['image_file']}" if r["image_file"] else "",
                   "text": clean, "text_oneline": " ".join(clean.split()), "flags": ";".join(flags)}
            # Remove what is clearly unusable or below the quality level; other flags are kept.
            bad = (hard & set(flags) or any(f.startswith(("quality_", "excluded: ")) for f in flags))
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
    unmatched = sorted(set(exclusions) - excluded_seen)
    if unmatched:
        print(f"WARNING: exclusions not found in labels_raw.csv: {unmatched}")
    report = {"works": len(work_dirs), "rows_in": rows_in, "rows_kept": len(kept),
              "rows_removed": len(removed), "min_quality_level": min_level,
              "excluded": excluded_pages, "exclusions_not_found": [list(k) for k in unmatched],
              "quality_names": QUALITY_NAMES, "flag_counts": flag_counts, "per_work": per_work,
              "out_of_vocab_chars": out_of_vocab_chars(kept),
              "examples": pick_examples(candidates, 3)}
    (OUT / "clean_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


MANIFEST_FIELDS = ["work", "page_no", "title", "revid", "image_file", "image_sha256", "flags", "chars"]


def cmd_manifest(path=None):
    """Freeze the test set: one row per kept page of labels_clean.csv with the revision id, the
    image file and its SHA-256, the flags and the number of characters of text_oneline."""
    path = Path(path or MANIFEST_PATH)
    src = OUT / "labels_clean.csv"
    if not src.exists():
        sys.exit(f"{src} not found: run --clean first.")
    csv.field_size_limit(10**8)
    with open(src, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        img = OUT / r["image_file"] if r["image_file"] else None
        if img is None or not img.is_file():
            sys.exit(f"image missing for {r['title']}: {img}")
        out.append({"work": r["work"], "page_no": r["page_no"], "title": r["title"], "revid": r["revid"],
                    "image_file": r["image_file"],
                    "image_sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
                    "flags": r["flags"], "chars": len(r["text_oneline"])})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"manifest: {len(out)} pages, {sum(r['chars'] for r in out)} chars -> {path}")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contact", default="unknown@example.com", help="your e-mail, put in the User-Agent")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--find", metavar="QUERY")
    ap.add_argument("--collect", metavar="INDEX_TITLE")
    ap.add_argument("--max-pages", type=int, default=40)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="write config/wikisource_test_manifest.csv from labels_clean.csv")
    ap.add_argument("--min-quality", type=int, default=3, help="--collect and --clean: 3 = proofread (default), 4 = validated")
    a = ap.parse_args()
    if a.clean:
        return cmd_clean(a.min_quality)
    if a.manifest:
        return cmd_manifest()
    if a.contact == "unknown@example.com":
        print("Tip: pass --contact your@email so Wikimedia can reach you if needed.")
    s = make_session(a.contact)
    if a.check:
        cmd_check(s)
    elif a.find:
        cmd_find(s, a.find)
    elif a.collect:
        cmd_collect(s, a.collect, a.max_pages, a.min_quality)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
