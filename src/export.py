"""Export recognised text: UTF-8 .txt bytes and an A4 PDF (reportlab, wrapped text).

PDF font: the first TrueType font found of DejaVu Sans (Linux / Colab), Arial (Windows / macOS),
else Bitstream Vera, which ships with reportlab (always available). Characters the font has no glyph
for are mapped to ASCII look-alikes (curly quotes, dashes, ellipsis, long s) or else replaced by '?'
and counted, so the PDF never shows empty boxes silently.
"""
import datetime as dt
import io
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "arial.ttf"),
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]
ASCII_FALLBACK = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                  "\u2014": "-", "\u2015": "-", "\u2026": "...", "\u017f": "s", "\u00a0": " "}
_FONT = None
TIDY_RE = re.compile(r"[ \t]+(?=[.,;:!?])")


def tidy_spacing(text):
    """Display cleanup only (not part of any model): remove spaces / tabs before . , ; : ! ?
    e.g. IAM-style 'world .' -> 'world.'. Line breaks are kept."""
    return TIDY_RE.sub("", text or "")


def options_on(*, beam=False, enhance=False, tidy=False, single_line=False, ignore_colour=False,
               detect_paper=False, deskew=False, method="otsu", crop=None):
    """Names of the options that are on, for the results caption."""
    on = [name for flag, name in [
        (beam, "beam search (4 beams)"), (enhance, "enhance contrast / thin thick strokes"),
        (tidy, "tidy spacing before punctuation (display only)"), (single_line, "whole image as one line"),
        (ignore_colour and not single_line, "ignore light-coloured grid/ruling"),
        (detect_paper and not single_line, "find the paper"), (deskew and not single_line, "deskew"),
        (crop is not None, "manual crop")] if flag]
    if not single_line:
        on.append(f"{method} threshold")
    return on or ["none"]


def text_bytes(text):
    return (text if text.endswith("\n") or not text else text + "\n").encode("utf-8")


def pdf_font():
    """(registered font name, set of covered code points); registered once per process."""
    global _FONT
    if _FONT is None:
        import reportlab
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        paths = [p for p in FONT_CANDIDATES if Path(p).is_file()]
        paths.append(str(Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"))
        font = TTFont("HandWriteBody", paths[0])
        pdfmetrics.registerFont(font)
        _FONT = ("HandWriteBody", set(font.face.charToGlyph), paths[0])
    return _FONT


def fit_to_font(text, covered):
    """(text with uncovered characters mapped or replaced by '?', number replaced by '?')."""
    out, missing = [], 0
    for c in text:
        if c in "\n\t" or ord(c) in covered:
            out.append(c)
        elif c in ASCII_FALLBACK and all(ord(x) in covered for x in ASCII_FALLBACK[c]):
            out.append(ASCII_FALLBACK[c])
        else:
            out.append("?")
            missing += 1
    return "".join(out), missing


def make_pdf(text, title="HandWrite AI - recognised text", meta=None):
    """A4 PDF bytes: title, optional meta line (model, date), then the text, one paragraph per line
    (long lines wrap). Returns (pdf_bytes, characters replaced by '?')."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    font, covered, _ = pdf_font()
    body = ParagraphStyle("body", fontName=font, fontSize=11, leading=15)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor="#555555")
    head = ParagraphStyle("head", parent=body, fontSize=15, leading=20, spaceAfter=4)
    text, missing = fit_to_font(text or "", covered)
    meta = meta if meta is not None else f"Created {dt.datetime.now():%Y-%m-%d %H:%M}"
    story = [Paragraph(escape(fit_to_font(title, covered)[0]), head)]
    if meta:
        story.append(Paragraph(escape(fit_to_font(meta, covered)[0]), small))
    story.append(Spacer(1, 6 * mm))
    for line in text.split("\n"):
        story.append(Paragraph(escape(line), body) if line.strip() else Spacer(1, 15))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=20 * mm,
                      bottomMargin=20 * mm, title=title, author="HandWrite AI").build(story)
    return buf.getvalue(), missing
