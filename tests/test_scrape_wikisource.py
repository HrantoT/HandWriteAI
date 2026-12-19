"""Mocked tests for src/scrape_wikisource.py: no network, no writes to dataset/.
Run from the repo root:  python -m pytest tests -q"""
import csv
import importlib.util
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sw", REPO / "src" / "scrape_wikisource.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

MRS = "Letter to Mrs. Munday, 22 March 1876"
NB = "John Hill Munday's notebook"
WORKS = {  # Index title -> Page: titles in Index order (as list=proofreadpagesinindex gives them)
    "Index:Letter A.djvu": ["Page:Letter A.djvu/1", "Page:Letter A.djvu/2"],
    "Index:Notebook B.pdf": ["Page:Notebook B.pdf/1"],
    "Index:Empty index.djvu": [],
    "Index:Diary C.djvu": ["Page:Diary C.djvu/1", "Page:Diary C.djvu/2", "Page:Diary C.djvu/3", "Page:Diary C.djvu/4"],
    # Works built from separate image files (real title patterns from en.wikisource, Dec 2026)
    "Index:" + MRS: [f"Page:{MRS}, p.{n}.png" for n in range(1, 5)],
    "Index:" + NB: [f"Page:{NB} {n:02d}.jpg" for n in range(1, 8)],
}
Q3 = '<noinclude><pagequality level="3" user="x" /></noinclude>'
TEXT = {
    "Page:Letter A.djvu/1": '<noinclude><pagequality level="3" user="x" /></noinclude>Dear Sir, I write to you {{c|today}} about the matter.',
    "Page:Letter A.djvu/2": '<noinclude><pagequality level="1" user="x" /></noinclude>Not yet proofread text, long enough.',
    "Page:Notebook B.pdf/1": '<noinclude><pagequality level="4" user="x" /></noinclude>Boulder, May 3. Saw many birds near the creek.',
    "Page:Diary C.djvu/1": Q3 + "A plain page \u2013 nothing special written on it.",
    "Page:Diary C.djvu/2": Q3 + "We met Mr. Hobbs [?] at the station in the rain.",
    "Page:Diary C.djvu/3": Q3 + "I shall write every 48 hours.{{gap}}{{gap}}Yrs. truly\n\n{{right|J. M. Sims}}",
    "Page:Diary C.djvu/4": Q3 + "The word here is [illegible] but the rest is clear.",
    f"Page:{MRS}, p.1.png": Q3 + "{{right|Melbourne, 22nd March 1876.}}\nMy dear Mrs. Munday,\nI received your kind letter of the 4th.",
    f"Page:{MRS}, p.2.png": '<noinclude><pagequality level="4" user="x" /></noinclude>and I am glad to hear that all are well at home.',
    f"Page:{MRS}, p.3.png": '<noinclude><pagequality level="1" user="x" /></noinclude>We have had a very dry summer here [?] this year.',
    f"Page:{MRS}, p.4.png": Q3 + "Believe me ever yours sincerely\n{{right|J. H. Munday}}",
    f"Page:{NB} 01.jpg": '<noinclude><pagequality level="0" user="x" /></noinclude>',
    f"Page:{NB} 02.jpg": Q3 + "Jan 3rd 1868. Left Sydney for the diggings with two mates.",
    f"Page:{NB} 03.jpg": '<noinclude><pagequality level="2" user="x" /></noinclude>Paid for flour and tea 4/6 at the store.',
    # 04 not created yet (reported as missing)
    f"Page:{NB} 05.jpg": "Text typed without a pagequality tag at all, long enough.",
    f"Page:{NB} 06.jpg": Q3 + "Rain all day. Stayed in the tent and mended boots.",
    f"Page:{NB} 07.jpg": '<noinclude><pagequality level="4" user="x" /></noinclude>Struck gold in the creek bed below the falls.',
}
SMALL = {f"Page:{NB} 07.jpg"}      # original narrower than 1,600 px: API gives url but no thumburl


class Resp:
    def __init__(self, status=200, data=None, content=b""):
        self.status_code, self._data, self.content = status, data, content

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def fake_get(self, url, params=None, timeout=None):
    fake_get.calls.append((url, dict(params or {}), dict(self.headers)))
    if url != sw.API:                                  # thumbnail download
        return Resp(content=b"\x89PNG fake")
    p = params
    if p.get("meta") == "siteinfo":
        return Resp(data={"query": {"namespaces": {"104": {"canonical": "Page"}, "106": {"canonical": "Index"}}}})
    if p.get("list") == "proofreadpagesinindex":
        assert p["prppiiprop"] == "ids|title"
        return Resp(data={"batchcomplete": True, "query": {"proofreadpagesinindex": [
            {"pageoffset": i, "pageid": 3187100 + i, "title": t}
            for i, t in enumerate(WORKS[p["prppiititle"]], 1)]}})
    if p.get("prop") == "revisions":
        pages = [{"ns": 104, "title": t, "missing": True} if t not in TEXT else
                 {"pageid": 4000 + i, "ns": 104, "title": t,
                  "revisions": [{"revid": 100 + i, "parentid": 99, "slots": {"main": {
                      "contentmodel": "proofread-page", "contentformat": "text/x-wiki", "content": TEXT[t]}}}]}
                 for i, t in enumerate(p["titles"].split("|"))]
        return Resp(data={"batchcomplete": True, "query": {"pages": pages[::-1]}})   # API order != asked order
    if p.get("prop") == "imageinfo":
        f = p["titles"][5:]
        if "iiurlparam" in p:                                      # page n of a PDF / DjVu
            n = p["iiurlparam"].split("-")[0][4:]
            thumb = f"https://upload.example/page{n}-1600px-{f}.jpg"
        else:                                                      # a single image file
            assert re.search(r"\.(png|jpg)$", f), f
            thumb = f"https://upload.example/thumb/1600px-{f}"
        info = {"url": f"https://upload.example/orig/{f}", "descriptionurl": "https://x/File:" + f}
        if p["titles"][5:] not in {t[5:] for t in SMALL}:
            info["thumburl"], info["thumbwidth"] = thumb, 1600
        return Resp(data={"query": {"pages": [{"ns": 6, "title": p["titles"], "imagerepository": "local",
                                               "imageinfo": [info]}]}})
    raise AssertionError(f"unexpected call {p}")


class T(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "wikisource"
        fake_get.calls = []
        self.patches = [mock.patch.object(sw, "OUT", self.out),
                        mock.patch("requests.Session.get", fake_get),
                        mock.patch.object(sw.time, "sleep"),
                        mock.patch.object(sw, "EXCLUDE_PATH", self.out / "no_exclusions.csv")]
        self.sleep = [p.start() for p in self.patches][2]

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def collect(self, title, max_pages=40, min_quality=0):
        # min_quality=0 here (CLI default is 3) so the --clean tests still see low-quality pages
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = sw.cmd_collect(sw.make_session("test-contact"), title, max_pages, min_quality)
        return res, buf.getvalue()

    def test_out_path_from_repo_root(self):            # fix 4 (module value, not the patched one)
        self.patches[0].stop()
        self.assertEqual(sw.OUT, REPO / "dataset" / "wikisource")
        self.patches[0].start()

    def test_two_works_separate_folders(self):         # fix 1
        a, _ = self.collect("Index:Letter A.djvu")
        b, _ = self.collect("Index:Notebook B.pdf")
        self.assertEqual(a, self.out / "Letter_A.djvu")
        self.assertEqual(b, self.out / "Notebook_B.pdf")
        ra = read_csv(a / "labels_raw.csv")
        self.assertEqual([r["page_no"] for r in ra], ["1", "2"])
        self.assertTrue((a / "images" / "p0001.jpg").exists())
        self.assertTrue((b / "images" / "p0001.jpg").exists())   # same name, no clash
        self.assertEqual(len(read_csv(b / "labels_raw.csv")), 1)

    def test_empty_index_skipped(self):
        res, out = self.collect("Index:Empty index.djvu")
        self.assertIsNone(res)
        self.assertIn("SKIPPED", out)
        self.assertFalse((self.out / "Empty_index.djvu").exists())

    def test_pages_listed_with_proofreadpagesinindex(self):
        self.collect("Index:Letter A.djvu")
        lists = [c[1] for c in fake_get.calls if c[1].get("list")]
        self.assertEqual(lists[0]["list"], "proofreadpagesinindex")
        self.assertEqual(lists[0]["prppiititle"], "Index:Letter A.djvu")
        self.assertNotIn("allpages", {c[1].get("list") for c in fake_get.calls})

    def test_pdf_page_image_uses_page_param(self):
        self.collect("Index:Letter A.djvu")
        ii = [c[1] for c in fake_get.calls if c[1].get("prop") == "imageinfo"]
        self.assertEqual([(c["titles"], c["iiurlparam"]) for c in ii],
                         [("File:Letter A.djvu", "page1-1600px"), ("File:Letter A.djvu", "page2-1600px")])

    def test_image_file_work_letter(self):             # Page:X, p.N.png -> File:X, p.N.png itself
        res, out = self.collect("Index:" + MRS, min_quality=3)
        self.assertEqual(res, self.out / sw.safe_work_name(MRS))
        rows = read_csv(res / "labels_raw.csv")
        self.assertEqual([r["page_no"] for r in rows], ["1", "2", "4"])      # position in the Index
        self.assertEqual([r["quality"] for r in rows], ["3", "4", "3"])
        self.assertEqual([r["image_file"] for r in rows],
                         ["images/p0001.png", "images/p0002.png", "images/p0004.png"])
        ii = [c[1] for c in fake_get.calls if c[1].get("prop") == "imageinfo"]
        self.assertEqual([c["titles"] for c in ii], [f"File:{MRS}, p.{n}.png" for n in (1, 2, 4)])
        self.assertTrue(all("iiurlparam" not in c for c in ii))           # not "page N of a PDF"
        self.assertEqual(rows[0]["image_url"], f"https://upload.example/thumb/1600px-{MRS}, p.1.png")
        self.assertIn("skipped 1 pages below quality 3", out)
        self.assertTrue((res / "images" / "p0004.png").exists())
        self.assertFalse((res / "images" / "p0003.png").exists())

    def test_image_file_work_notebook_quality_before_download(self):
        res, out = self.collect("Index:" + NB, min_quality=3)
        rows = read_csv(res / "labels_raw.csv")
        self.assertEqual([r["title"] for r in rows], [f"Page:{NB} {n}.jpg" for n in ("02", "06", "07")])
        self.assertEqual([r["page_no"] for r in rows], ["2", "6", "7"])
        self.assertEqual([r["image_file"] for r in rows],
                         ["images/p0002.jpg", "images/p0006.jpg", "images/p0007.jpg"])
        self.assertEqual(rows[2]["image_url"], f"https://upload.example/orig/{NB} 07.jpg")  # no thumb
        # only kept pages were asked for images / downloaded
        ii = [c[1]["titles"] for c in fake_get.calls if c[1].get("prop") == "imageinfo"]
        self.assertEqual(ii, [f"File:{NB} {n}.jpg" for n in ("02", "06", "07")])
        downloads = [c[0] for c in fake_get.calls if c[0] != sw.API]
        self.assertEqual(len(downloads), 3)
        first_ii = next(i for i, c in enumerate(fake_get.calls) if c[1].get("prop") == "imageinfo")
        last_rev = max(i for i, c in enumerate(fake_get.calls) if c[1].get("prop") == "revisions")
        self.assertLess(last_rev, first_ii)                                # quality read first
        self.assertIn("skipped 3 pages below quality 3 (1 without a quality tag)", out)
        self.assertIn("1 pages not created yet", out)

    def test_max_pages_counts_kept_pages_only(self):
        res, out = self.collect("Index:" + NB, max_pages=2, min_quality=3)
        rows = read_csv(res / "labels_raw.csv")
        self.assertEqual([r["page_no"] for r in rows], ["2", "6"])
        self.assertEqual(len([c for c in fake_get.calls if c[0] != sw.API]), 2)

    def test_min_quality_4(self):
        res, out = self.collect("Index:" + NB, min_quality=4)
        self.assertEqual([r["page_no"] for r in read_csv(res / "labels_raw.csv")], ["7"])
        self.assertIn("skipped 5 pages below quality 4", out)

    def test_nothing_at_quality_saves_nothing(self):
        res, out = self.collect("Index:" + NB, min_quality=5)
        self.assertIsNone(res)
        self.assertIn("SKIPPED", out)
        self.assertFalse((self.out / sw.safe_work_name(NB)).exists())
        self.assertFalse([c for c in fake_get.calls if c[1].get("prop") == "imageinfo"])

    def test_main_passes_min_quality_to_collect(self):
        argv = ["x", "--collect", "Index:" + NB, "--max-pages", "5", "--min-quality", "4", "--contact", "c"]
        with mock.patch.object(sw.sys, "argv", argv), mock.patch.object(sw, "cmd_collect") as cc:
            sw.main()
        self.assertEqual(cc.call_args.args[1:], ("Index:" + NB, 5, 4))
        with mock.patch.object(sw.sys, "argv", argv[:5] + ["--contact", "c"]), \
                mock.patch.object(sw, "cmd_collect") as cc:
            sw.main()
        self.assertEqual(cc.call_args.args[3], 3)                          # default --min-quality

    def test_clean_combines_all_works(self):           # fix 1 (clean)
        self.collect("Index:Letter A.djvu")
        self.collect("Index:Notebook B.pdf")
        with redirect_stdout(io.StringIO()):
            sw.cmd_clean(3)
        kept = read_csv(self.out / "labels_clean.csv")
        removed = read_csv(self.out / "labels_removed.csv")
        rep = json.loads((self.out / "clean_report.json").read_text(encoding="utf-8"))
        self.assertEqual({r["work"] for r in kept}, {"Letter_A.djvu", "Notebook_B.pdf"})
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(removed), 1)                # quality 1 < 3
        self.assertIn("quality_1_below_3", removed[0]["flags"])
        self.assertEqual(kept[0]["image_file"], "Letter_A.djvu/images/p0001.jpg")
        self.assertTrue((self.out / kept[0]["image_file"]).exists())
        self.assertIn("today", kept[0]["text"])          # {{c|today}} kept
        self.assertEqual(rep["works"], 2)
        self.assertEqual(rep["rows_in"], 3)
        self.assertEqual(rep["per_work"]["Letter_A.djvu"], {"rows_in": 2, "kept": 1, "removed": 1})

    def test_clean_without_data_exits(self):
        with self.assertRaises(SystemExit):
            sw.cmd_clean(3)

    def test_politeness_kept(self):
        self.collect("Index:Letter A.djvu")
        for url, params, headers in fake_get.calls:
            self.assertIn("HandWriteAI-student-project", headers["User-Agent"])
            self.assertIn("test-contact", headers["User-Agent"])
            if url == sw.API:
                self.assertEqual(params["maxlag"], "5")
        api_calls = sum(1 for c in fake_get.calls if c[0] == sw.API)
        thumbs = len(fake_get.calls) - api_calls
        delays = [c.args[0] for c in self.sleep.call_args_list]
        self.assertEqual(delays.count(sw.DELAY), api_calls + thumbs)   # 1.5 s after every request

    def test_stops_on_403(self):
        with mock.patch("requests.Session.get", lambda *a, **k: Resp(status=403)):
            with self.assertRaises(SystemExit) as cm:
                sw.api(sw.make_session("x"), action="query")
        self.assertIn("403", str(cm.exception))


def flags_for(raw, min_level=3):
    clean, info = sw.clean_wikitext(Q3 + raw)
    return clean, sw.quality_flags(clean, info, sw.parse_quality(Q3 + raw), min_level)


class Rules(unittest.TestCase):
    # [?]: marker removed, word before kept, page flagged, no leftover_markup
    def test_uncertain_removed_word_kept(self):
        clean, flags = flags_for("tongue moist & white, no subutters [?] for several days.")
        self.assertEqual(clean, "tongue moist & white, no subutters for several days.")
        self.assertIn("uncertain_reading", flags)
        self.assertNotIn("leftover_markup", flags)

    def test_uncertain_glued_and_as_entities(self):
        clean, flags = flags_for("the river Tyne[?] and &#91;?&#93; again, long line.")
        self.assertEqual(clean, "the river Tyne and again, long line.")
        self.assertIn("uncertain_reading", flags)
        self.assertNotIn("leftover_markup", flags)

    def test_uncertain_keeps_space_before_glued_word(self):
        # Weston p3: "&amp; {{Tooltip|(?)ll|...}}" must give "& ll", not "&ll"
        clean, flags = flags_for("under their own hand &amp; {{Tooltip|(?)ll|Unsure, handwriting is difficult here}} of the day.")
        self.assertEqual(clean, "under their own hand & ll of the day.")
        self.assertIn("uncertain_reading", flags)

    def test_marker_at_line_start_does_not_join_lines(self):
        clean, _ = flags_for("First line ends here.\n[?] second line starts here.")
        self.assertEqual(clean, "First line ends here.\nsecond line starts here.")

    # [sic]: marker removed, word kept, no flag
    def test_sic_removed_word_kept(self):
        clean, flags = flags_for("I recieved [sic] your leter [Sic.] and it was grate [sic!] news.")
        self.assertEqual(clean, "I recieved your leter and it was grate news.")
        self.assertEqual(flags, [])

    # [illegible] / [...] / [blank]: marker removed, page flagged (not removed), no leftover_markup
    def test_illegible_markers_removed_and_flagged(self):
        for marker in ("[illegible]", "[...]", "[blank]", "[Illegible]", "[BLANK]", "[&hellip;]"):
            clean, flags = flags_for(f"The name of the ship was {marker} and it sailed.")
            self.assertEqual(clean, "The name of the ship was and it sailed.", marker)
            self.assertIn("contains_illegible", flags, marker)
            self.assertNotIn("leftover_markup", flags, marker)
            hard = {"empty", "too_short", "no_image"}
            self.assertFalse(hard & set(flags) or any(f.startswith("quality_") for f in flags))

    def test_leftover_markup_still_fires_on_real_leftovers(self):
        for raw in ("Unclosed {{template here and more text", "A table row | with a pipe in it",
                    "Some [odd bracket] text here in a line", "Broken [[link text and more words",
                    "Text [illegible] then a stray | pipe in the line."):
            _, flags = flags_for(raw)
            self.assertIn("leftover_markup", flags, raw)

    # newline / space fix for stripped templates and tags
    def test_gap_template_no_longer_glues_words(self):            # the Sims page 1 case
        clean, flags = flags_for("I shall drop you a line every 48 hours.{{gap}}{{gap}}Yrs. truly\n\n{{right|J. M. Sims}}")
        self.assertIn("48 hours. Yrs. truly", clean)
        self.assertNotIn("glued_words", flags)

    def test_block_template_goes_on_own_line(self):
        clean, flags = flags_for("the letter ended here.{{right|Yours, John Smith}}and more text")
        self.assertEqual(clean, "the letter ended here.\nYours, John Smith\nand more text")
        self.assertNotIn("glued_words", flags)

    def test_block_tag_becomes_newline_inline_tag_does_not(self):
        clean, flags = flags_for('the first part ends.<div style="x">Second part</div>the 1<sup>st</sup> day')
        self.assertEqual(clean, "the first part ends.\nSecond part\nthe 1st day")
        self.assertNotIn("glued_words", flags)

    def test_glue_fixed_detection(self):
        _, info = sw.clean_wikitext("every 48 hours.{{gap}}{{gap}}Yrs. truly")
        self.assertTrue(info["glue_fixed"])
        self.assertEqual(info["glue_key"], "hours.{{gap}}{{gap}}Yrs.")
        for raw in ("A line.\n\n{{right|Name}}",                                   # nothing was glued
                    "own family.\n{{right|Yrs. truly,{{gap}}{{gap}}{{gap}}<br />\nJ. Marion Sims.}}"):  # Sims p. 3
            _, info = sw.clean_wikitext(raw)
            self.assertFalse(info["glue_fixed"], raw)
            self.assertEqual(info["glue_key"], "", raw)

    # glued_words flag
    def test_glued_words_flag(self):
        for raw, glued in (("every 48 hours.Yrs. truly from me", True),
                           ("one word,Another word here", True),
                           ("every 48 hours. Yrs. truly from me", False),
                           ("U.S.A. and Ala. Febry 20/48 here", False)):
            _, flags = flags_for(raw)
            self.assertEqual("glued_words" in flags, glued, raw)

    # out-of-vocabulary report
    def test_out_of_vocab_chars(self):
        with tempfile.TemporaryDirectory() as d:
            vp = Path(d) / "vocab.json"
            vp.write_text(json.dumps(list(" .Wabcdefghijklmnopqrstuvwxyz")), encoding="utf-8")
            rows = [{"title": "P/1", "text_oneline": "a – b – c"},
                    {"title": "P/2", "text_oneline": "We are – £5."}]
            rep = sw.out_of_vocab_chars(rows, vp)
            chars = {c["char"]: c for c in rep["chars"]}
            self.assertEqual(chars["–"]["count"], 3)
            self.assertEqual(chars["–"]["name"], "EN DASH")
            self.assertEqual(chars["–"]["codepoint"], "U+2013")
            self.assertEqual(chars["–"]["pages"], ["P/1", "P/2"])
            self.assertEqual(chars["£"]["count"], 1)
            self.assertEqual(chars["5"]["count"], 1)
            self.assertEqual(rep["chars"][0]["char"], "–")         # most common first
            self.assertEqual(rep["vocab_size"], 29)
            self.assertEqual(rows[0]["text_oneline"], "a – b – c")  # labels untouched

    def test_out_of_vocab_missing_vocab(self):
        rep = sw.out_of_vocab_chars([], Path("no/such/vocab.json"))
        self.assertIn("error", rep)

    def test_real_vocab_path(self):
        self.assertEqual(sw.VOCAB_PATH, REPO / "dataset" / "processed" / "vocab.json")


class ReportExamples(unittest.TestCase):
    setUp, tearDown, collect = T.setUp, T.tearDown, T.collect

    def test_report_examples_and_oov(self):
        vp = Path(self.tmp.name) / "vocab.json"
        vp.write_text(json.dumps(sorted(set("".join(TEXT.values())) - {"–"})), encoding="utf-8")
        self.collect("Index:Diary C.djvu")
        with mock.patch.object(sw, "VOCAB_PATH", vp), redirect_stdout(io.StringIO()):
            sw.cmd_clean(3)
        rep = json.loads((self.out / "clean_report.json").read_text(encoding="utf-8"))
        ex = rep["examples"]
        self.assertEqual([e["title"] for e in ex],
                         ["Page:Diary C.djvu/2", "Page:Diary C.djvu/3", "Page:Diary C.djvu/4"])
        self.assertEqual([e["rules"] for e in ex],
                         [["uncertain_reading"], ["glue_fixed"], ["contains_illegible"]])
        for e in ex:
            self.assertEqual(set(e), {"work", "title", "revid", "flags", "rules", "raw_snippet", "clean_text"})
        self.assertIn("[?]", ex[0]["raw_snippet"])
        self.assertIn("{{gap}}", ex[1]["raw_snippet"])
        self.assertIn("48 hours. Yrs. truly", ex[1]["clean_text"])
        self.assertEqual(rep["flag_counts"], {"uncertain_reading": 1, "contains_illegible": 1})
        oov = rep["out_of_vocab_chars"]["chars"]
        self.assertEqual([(c["char"], c["count"], c["pages"]) for c in oov],
                         [("–", 1, ["Page:Diary C.djvu/1"])])
        kept = read_csv(self.out / "labels_clean.csv")
        self.assertIn("–", kept[0]["text"])                          # labels not edited
        self.assertNotIn("text_norm_chars", kept[0])


# ---------------------------------------------------------------- real Wikisource snippets
# Raw wikitext copied from the collected pages (title + revid kept for attribution, CC BY-SA).
# Expected text was checked by hand against the raw wikitext.
FIXTURES = json.loads((REPO / "tests" / "fixtures" / "wikisource_raw_snippets.json")
                      .read_text(encoding="utf-8"))
LEFTOVER_TABLE = re.compile(r"\{\||\|\}|\|-|\|\|")


class RealSnippets(unittest.TestCase):
    def test_every_fixture(self):
        self.assertGreaterEqual(len(FIXTURES), 25)
        for fx in FIXTURES:
            with self.subTest(fx["name"]):
                clean, info = sw.clean_wikitext(fx["raw"])
                self.assertEqual(clean, fx["expected_text"])
                self.assertEqual(sw.quality_flags(clean, info, 3, 3), fx["expected_flags"])
                self.assertNotIn("{{", clean)
                self.assertIsNone(LEFTOVER_TABLE.search(clean))
                self.assertFalse(any(f.startswith("unknown_template") for f in fx["expected_flags"]))

    def fx(self, name):
        return next(f for f in FIXTURES if f["name"] == name)

    def test_henderson_p3_words_kept(self):
        clean, _ = sw.clean_wikitext(self.fx("henderson_p3_taxon_place_dated")["raw"])
        self.assertIn("July 28, 1905. Saw Say Phoebe and siskins, Robins, flickers.", clean)
        self.assertIn("Boulder, Colo.", clean)

    def test_henderson_p5_plural_suffix(self):
        clean, _ = sw.clean_wikitext(self.fx("henderson_p5_taxon_plural")["raw"])
        self.assertIn("the pines mingle with the oaks", clean)

    def test_henderson_p2_single_arg_place(self):
        clean, _ = sw.clean_wikitext(self.fx("henderson_p2_cover_place_single_arg")["raw"])
        self.assertIn("Boulder, Colorado.", clean)
        self.assertIn("1905 - Apl. 7, 1907.", clean)

    def test_laugesen_nested_h(self):
        clean, _ = sw.clean_wikitext(self.fx("laugesen_p29_nested_h_uc")["raw"])
        self.assertEqual(clean.split("\n")[0], "March 20th.")

    def test_sic_keeps_first_argument(self):
        self.assertIn("all their sapre time", sw.clean_wikitext(self.fx("laugesen_p27_sic_two_args")["raw"])[0])
        self.assertIn("quite roilly,", sw.clean_wikitext(self.fx("henderson_p13_sic_one_arg")["raw"])[0])

    def test_strike_kept_and_flagged(self):
        clean, info = sw.clean_wikitext(self.fx("henderson_p26_table_strike")["raw"])
        self.assertIn("bawed beans ---", clean)
        self.assertIn("has_strikethrough", sw.quality_flags(clean, info, 3, 3))
        clean, info = sw.clean_wikitext(self.fx("laugesen_p2_del_strikethrough")["raw"])
        self.assertIn("on the 15th September", clean)
        self.assertTrue(info["has_strikethrough"])

    def test_tables_one_line_per_row(self):
        clean, _ = sw.clean_wikitext(self.fx("henderson_p26_table_strike")["raw"])
        lines = clean.split("\n")
        self.assertEqual(lines[:4], ["Prunes .50", "bawed beans ---", "? ---", "condensed cream 2 .25"])
        self.assertIn("Whetstone ---", lines)                          # "---" not joined to next row
        clean, _ = sw.clean_wikitext(self.fx("henderson_p25_table_opened_in_header")["raw"])
        self.assertEqual(clean, "Jam .35\nSugar .25")                  # '{|' was in the header

    def test_illegible_and_uncertain_conventions(self):
        clean, info = sw.clean_wikitext(self.fx("henderson_p24_table_illegible_uncertain")["raw"])
        self.assertIn("Glycothymoline &\n", clean + "\n")
        self.assertIn("Cork boxes 4 ---", clean)
        self.assertTrue(info["contains_illegible"] and info["uncertain_reading"])
        clean, info = sw.clean_wikitext(self.fx("henderson_p22_illegible_template")["raw"])
        self.assertIn("has tip habit", clean)
        self.assertTrue(info["contains_illegible"])

    def test_title_page_and_longdash(self):
        self.assertEqual(sw.clean_wikitext(self.fx("laugesen_p1_title_double_underline")["raw"])[0],
                         "Diary\nof\nT. C. E. Laugesen")
        self.assertIn("place — Ridges", sw.clean_wikitext(self.fx("laugesen_p16_longdash")["raw"])[0])


    def test_sup_wdl_w_tooltip_ls_dhr_br(self):        # what the page DISPLAYS
        c = lambda n: sw.clean_wikitext(self.fx(n)["raw"])[0]
        self.assertIn("viz: 1st Mary", c("munday_nb05_sup"))                       # {{sup|st}}
        self.assertIn("sons Mr Giles died at Bishopstrow. 2nd Priscilla", c("munday_nb05_sup"))
        self.assertIn("lived at Bruton, Somerset. The former Wm was", c("munday_nb11_wdl_sup"))
        self.assertIn("by Sir Charles Darling, the then", c("munday_nb18_wdl"))
        self.assertIn("Miſs Shattink", c("weston_p1_ls_w"))                        # {{ls}} -> "ſ" (as rendered)
        self.assertIn("hear Wendell lecture", c("weston_p1_ls_w"))                 # {{w|article|shown}}
        self.assertIn("unleſs an angel", c("weston_p2_ls"))
        self.assertEqual(c("weston_p1_tooltip"), "Mr & Mrs Loring, were Harvey, a Mr & Mrs Spooner half way transcendental")
        self.assertEqual(c("weston_p1_tooltip_staid"), "Caroline staid here all night")  # shown, not the note
        self.assertEqual(c("weston_p1_w_ref"), "Irish Repeal meeting. Dickens,")
        self.assertTrue(c("weston_p3_dhr").endswith("Yours ever AWW."))           # {{Dhr}}: layout only
        self.assertEqual(c("munday_letter_p1_br").split("\n"),
                         ["Corner of Abbotsford", "Arden Street", "Hotham", "My dear Mrs Munday,"])


class TemplatePolicy(unittest.TestCase):
    def test_new_templates_not_flagged(self):
        raw = ("A line with 1{{sup|st}} and {{wdl|Q1|delf dish}} and {{w|X}} and {{tooltip|shown|note}} "
               "and pa{{ls}}s{{br}}next{{dhr}}{{dhr|2}} end.")
        clean, info = sw.clean_wikitext(raw)
        self.assertEqual(clean, "A line with 1st and delf dish and X and shown and paſs\nnext\nend.")
        self.assertEqual(sw.quality_flags(clean, info, 3, 3), [])
        self.assertEqual(info["sic_removed"], 0)


    def test_whitelisted_templates_dropped_without_flag(self):
        clean, info = sw.clean_wikitext("{{c/s}}First line of text{{c/e}}{{nop}}\n{{rule|8em|margin-tb=2em}}Second line{{nopt}}")
        self.assertEqual(clean, "First line of text\nSecond line")
        self.assertEqual(sw.quality_flags(clean, info, 3, 3), [])

    def test_unknown_template_flagged_never_silent(self):
        clean, info = sw.clean_wikitext("A long enough line with {{mystery|some text}} and {{bare}} in it.")
        flags = sw.quality_flags(clean, info, 3, 3)
        self.assertIn("unknown_template:mystery", flags)
        self.assertIn("unknown_template:bare", flags)
        self.assertEqual(info["dropped_text_templates"], 1)            # only the one carrying text

    def test_many_templates_dropped_counts_only_text_templates(self):
        raw = "Line of text " + "{{nop}}" * 6 + " and " + "{{x1|a}}{{x2|b}}{{x3|c}}{{x4|d}}{{x5|e}}"
        _, info = sw.clean_wikitext(raw)
        self.assertEqual(info["dropped_text_templates"], 5)
        _, info2 = sw.clean_wikitext("Line of text " + "{{nop}}" * 6 + " end of the line here.")
        self.assertEqual(info2["dropped_text_templates"], 0)
        self.assertNotIn("many_templates_dropped",
                         sw.quality_flags("Line of text end of the line here.", info2, 3, 3))

    def test_table_cell_attributes_and_header_cells(self):
        clean, _ = sw.clean_wikitext('{|\n! Item !! Cost\n|-\n| style="x" | Tea || .20\n|}')
        self.assertEqual(clean, "Item Cost\nTea .20")


class Manifest(unittest.TestCase):
    setUp, tearDown, collect = T.setUp, T.tearDown, T.collect

    def test_manifest_one_row_per_kept_page(self):
        import hashlib
        self.collect("Index:Letter A.djvu")
        self.collect("Index:" + MRS, min_quality=3)
        with redirect_stdout(io.StringIO()):
            sw.cmd_clean(3)
            path = sw.cmd_manifest(Path(self.tmp.name) / "manifest.csv")
        rows = read_csv(path)
        kept = read_csv(self.out / "labels_clean.csv")
        self.assertEqual(list(rows[0]), sw.MANIFEST_FIELDS)
        self.assertEqual([(r["work"], r["page_no"], r["title"], r["revid"]) for r in rows],
                         [(k["work"], k["page_no"], k["title"], k["revid"]) for k in kept])
        self.assertEqual(len(rows), 4)                                   # Letter A p1 + Munday 1, 2, 4
        for r, k in zip(rows, kept):
            img = self.out / r["image_file"]
            self.assertEqual(r["image_sha256"], hashlib.sha256(img.read_bytes()).hexdigest())
            self.assertEqual(int(r["chars"]), len(k["text_oneline"]))
            self.assertEqual(r["flags"], k["flags"])

    def test_manifest_needs_clean_and_images(self):
        with self.assertRaises(SystemExit):
            sw.cmd_manifest(Path(self.tmp.name) / "m.csv")
        self.collect("Index:Letter A.djvu")
        with redirect_stdout(io.StringIO()):
            sw.cmd_clean(3)
        (self.out / "Letter_A.djvu" / "images" / "p0001.jpg").unlink()
        with self.assertRaises(SystemExit) as cm:
            sw.cmd_manifest(Path(self.tmp.name) / "m.csv")
        self.assertIn("image missing", str(cm.exception))

    def test_manifest_default_path(self):
        self.assertEqual(sw.MANIFEST_PATH, REPO / "config" / "wikisource_test_manifest.csv")


class Exclusions(unittest.TestCase):
    setUp, tearDown, collect = T.setUp, T.tearDown, T.collect

    def test_excluded_page_listed_as_removed(self):
        self.collect("Index:Letter A.djvu")
        ex = Path(self.tmp.name) / "exclude.csv"
        ex.write_text("work,page_no,reason\nLetter_A.djvu,1,cover with printed text\nNope.pdf,3,x\n",
                      encoding="utf-8")
        buf = io.StringIO()
        with mock.patch.object(sw, "EXCLUDE_PATH", ex), redirect_stdout(buf):
            sw.cmd_clean(3)
        removed = read_csv(self.out / "labels_removed.csv")
        excl = [r for r in removed if r["page_no"] == "1"]
        self.assertEqual(len(excl), 1)
        self.assertTrue(excl[0]["flags"].startswith("excluded: cover with printed text"))
        self.assertNotIn("1", [r["page_no"] for r in read_csv(self.out / "labels_clean.csv")])
        rep = json.loads((self.out / "clean_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["excluded"], 1)
        self.assertEqual(rep["exclusions_not_found"], [["Nope.pdf", "3"]])
        self.assertIn("WARNING", buf.getvalue())

    def test_missing_exclusion_file_means_none(self):
        self.assertEqual(sw.load_exclusions(Path(self.tmp.name) / "missing.csv"), {})

    def test_real_exclusion_file(self):
        ex = sw.load_exclusions(REPO / "config" / "wikisource_exclude.csv")
        self.assertEqual(ex, {("Field_Notes_of_Junius_Henderson_Notebook_1.djvu", "1"):
                              "cover with printed enclosure text",
                              ("Diary_of_T._C._E._Laugesen.pdf", "*"):
                              "typescript, not handwriting - raw kept for an optional typed control"})

    def test_real_exclusion_reasons_have_no_semicolon(self):
        # ";" separates the flags column of labels_clean/removed.csv: a reason must stay one flag
        with open(REPO / "config" / "wikisource_exclude.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                self.assertNotIn(";", r["reason"], r)

    def test_reason_with_semicolon_rejected(self):
        ex = Path(self.tmp.name) / "exclude.csv"
        ex.write_text('work,page_no,reason\nX.pdf,*,"typed; not handwriting"\n', encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            sw.load_exclusions(ex)
        self.assertIn("';'", str(cm.exception))

    def test_excluded_reason_is_one_flag(self):
        self.collect("Index:Letter A.djvu")
        ex = Path(self.tmp.name) / "exclude.csv"
        ex.write_text('work,page_no,reason\nLetter_A.djvu,*,"typescript, not handwriting - raw kept"\n',
                      encoding="utf-8")
        with mock.patch.object(sw, "EXCLUDE_PATH", ex), redirect_stdout(io.StringIO()):
            sw.cmd_clean(3)
        for r in read_csv(self.out / "labels_removed.csv"):
            self.assertEqual(r["flags"].split(";")[0], "excluded: typescript, not handwriting - raw kept")

    def test_star_excludes_whole_work(self):
        self.collect("Index:Letter A.djvu")
        self.collect("Index:Notebook B.pdf")
        ex = Path(self.tmp.name) / "exclude.csv"
        ex.write_text('work,page_no,reason\nLetter_A.djvu,*,"typescript, not handwriting"\n',
                      encoding="utf-8")
        buf = io.StringIO()
        with mock.patch.object(sw, "EXCLUDE_PATH", ex), redirect_stdout(buf):
            sw.cmd_clean(3)
        removed = [r for r in read_csv(self.out / "labels_removed.csv") if r["work"] == "Letter_A.djvu"]
        self.assertEqual(sorted(r["page_no"] for r in removed), ["1", "2"])   # every page of the work
        self.assertTrue(all(r["flags"].startswith("excluded: typescript, not handwriting") for r in removed))
        kept = read_csv(self.out / "labels_clean.csv")
        self.assertEqual({r["work"] for r in kept}, {"Notebook_B.pdf"})       # other works untouched
        rep = json.loads((self.out / "clean_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["excluded"], 2)
        self.assertEqual(rep["exclusions_not_found"], [])
        self.assertNotIn("WARNING", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
