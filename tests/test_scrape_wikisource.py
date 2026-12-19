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

WORKS = {  # prefix -> list of Page: titles
    "Letter A.djvu/": ["Page:Letter A.djvu/2", "Page:Letter A.djvu/1"],
    "Notebook B.pdf/": ["Page:Notebook B.pdf/1"],
    "Single note.jpg/": [],
    "Diary C.djvu/": ["Page:Diary C.djvu/1", "Page:Diary C.djvu/2", "Page:Diary C.djvu/3", "Page:Diary C.djvu/4"],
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
}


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
    if p.get("list") == "allpages":
        return Resp(data={"query": {"allpages": [{"title": t} for t in WORKS[p["apprefix"]]]}})
    if p.get("prop") == "revisions":
        pages = [{"title": t, "revisions": [{"revid": 100 + i, "slots": {"main": {"content": TEXT[t]}}}]}
                 for i, t in enumerate(p["titles"].split("|"))]
        return Resp(data={"query": {"pages": pages}})
    if p.get("prop") == "imageinfo":
        n = p["iiurlparam"].split("-")[0][4:]
        return Resp(data={"query": {"pages": [{"imageinfo": [{"thumburl": f"https://upload.example/{n}.png"}]}]}})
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

    def collect(self, title):
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = sw.cmd_collect(sw.make_session("test-contact"), title, 40)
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
        self.assertTrue((a / "images" / "p0001.png").exists())
        self.assertTrue((b / "images" / "p0001.png").exists())   # same name, no clash
        self.assertEqual(len(read_csv(b / "labels_raw.csv")), 1)

    def test_single_image_work_skipped(self):          # fix 2
        res, out = self.collect("Index:Single note.jpg")
        self.assertIsNone(res)
        self.assertIn("SKIPPED", out)
        self.assertFalse((self.out / "Single_note.jpg").exists())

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
        self.assertEqual(kept[0]["image_file"], "Letter_A.djvu/images/p0001.png")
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
        self.assertGreaterEqual(len(FIXTURES), 15)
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


class TemplatePolicy(unittest.TestCase):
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
                              "typescript, not handwriting; raw kept for an optional typed control"})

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
