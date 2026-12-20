"""HandWrite AI - Streamlit app: photo of handwritten English text -> text, .txt and PDF.

    streamlit run app.py

Uploads stay in memory (never written to disk, never logged). Models are loaded once per process
(st.cache_resource). CRNN checkpoint: models/crnn/best.pt (or HANDWRITE_CRNN_CHECKPOINT).
"""
import hashlib
import io
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import export  # noqa: E402
import prediction as pr  # noqa: E402
import segmentation as sg  # noqa: E402

MODELS = {
    "TrOCR base handwritten (pretrained)":
        ("trocr", "Pretrained: Microsoft's released checkpoint (already fine-tuned on IAM by Microsoft), "
                  "used as-is, not trained by us. Downloaded on first use (about 1.3 GB)."),
    "CRNN (trained from scratch)": ("crnn", "Trained from scratch by us on IAM-line (no pretrained weights)."),
    "Tesseract (pretrained)": ("tesseract", "Pretrained, off-the-shelf OCR engine (not trained by us)."),
}


@st.cache_resource(show_spinner=False)
def load_model(key):
    """Recognizer or the user-facing message why it is unavailable (cached either way per process)."""
    try:
        t0 = time.perf_counter()
        model = {"crnn": pr.CRNNRecognizer, "trocr": pr.TrOCRRecognizer, "tesseract": pr.TesseractRecognizer}[key]()
        return model, None, time.perf_counter() - t0
    except pr.RecognizerUnavailable as e:
        return None, str(e), 0.0


def read_upload(uploaded):
    """In-memory bytes -> RGB PIL image, phone EXIF rotation applied. None if not an image."""
    try:
        img = Image.open(io.BytesIO(uploaded.getvalue()))
        img = ImageOps.exif_transpose(img)
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        return None


st.set_page_config(page_title="HandWrite AI", layout="wide")
st.title("HandWrite AI")
st.write("Upload a photo of handwritten English text to get it as editable text, a .txt file and a PDF.")
st.caption("Honesty note: the line splitting is a simple heuristic (projection profile). Results on full "
           "pages were not evaluated; the CER/WER scores in the report come from IAM line images only.")

with st.sidebar:
    st.header("Settings")
    label = st.selectbox("Model", list(MODELS))
    model_key, kind_note = MODELS[label]
    st.caption(kind_note)
    beam = model_key == "trocr" and st.checkbox(
        "Beam search (slower)", value=False,
        help="App only: 4 beams instead of greedy decoding. The reported IAM scores use greedy decoding.")
    enhance = model_key == "crnn" and st.checkbox(
        "Enhance contrast / thin thick strokes", value=False,
        help="App only: stretches the contrast of each line and, if the strokes are much thicker than IAM "
             "handwriting, thins them slightly. Not used for the reported scores.")
    single_line = st.checkbox("Treat whole image as a single line", value=False)
    ignore_colour = st.checkbox("Ignore light-coloured grid/ruling", value=True, disabled=single_line,
                                help="Light-blue grid or ruling lines are not treated as ink; black and "
                                     "dark-blue pen are kept.")
    detect_paper = st.checkbox("Find the paper and crop away the table", value=True, disabled=single_line)
    deskew = st.checkbox("Deskew before splitting lines", value=False, disabled=single_line)
    method = st.radio("Threshold (after shadow removal)", ["otsu", "adaptive"], horizontal=True,
                      disabled=single_line,
                      help="Shadows and paper texture are flattened first; Otsu is the default.")
    st.subheader("Manual crop")
    st.caption("Keep only this part of the image (percent). Lines are found inside it.")
    crop_x = st.slider("Left to right (%)", 0, 100, (0, 100))
    crop_y = st.slider("Top to bottom (%)", 0, 100, (0, 100))
    st.subheader("Text display")
    tidy = st.checkbox("Tidy spacing before punctuation", value=True,
                       help="Removes the space before . , ; : ! ? (IAM writes 'word .').")
    st.caption("Display cleanup only, not part of the model: it changes the shown and downloaded text; "
               "the raw model output stays visible below the results.")

# The uploader's key changes when "Use another photo" is pressed, which empties it without a page reload.
st.session_state.setdefault("upload_n", 0)
uploaded = st.file_uploader("Image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"],
                            key=f"upload_{st.session_state.upload_n}")
if uploaded is None:
    st.stop()
if st.button("Use another photo", icon=":material/photo_library:",
             help="Clear this photo and pick a new one (settings are kept)."):
    st.session_state.upload_n += 1
    st.session_state.pop("result_key", None)
    st.rerun()

image = read_upload(uploaded)
if image is None:
    st.error("This file could not be read as an image.")
    st.stop()
st.image(image, caption="Uploaded image", width="stretch")

crop = None if (crop_x, crop_y) == ((0, 100), (0, 100)) else \
    (crop_x[0] / 100, crop_y[0] / 100, crop_x[1] / 100, crop_y[1] / 100)
if crop and (crop_x[1] - crop_x[0] < 2 or crop_y[1] - crop_y[0] < 2):
    st.error("The manual crop is empty; widen the sliders.")
    st.stop()
seg = sg.segment(image, method=method, deskew=deskew, single_line=single_line, crop=crop,
                 detect_paper=detect_paper, ignore_light_colour=ignore_colour)
with st.expander(f"Detected lines ({len(seg.boxes)}; {seg.note})", expanded=bool(sg.suspicious(seg))):
    c1, c2 = st.columns(2)
    c1.image(sg.draw_region(image, seg, crop), width="stretch",
             caption="Region used: blue = manual crop, green = region searched"
                     f"{' (paper found)' if seg.paper else ''}")
    if seg.boxes:
        c2.image(sg.draw_boxes(seg), width="stretch",
                 caption=f"Line boxes{f', deskewed by {seg.angle:+.2f} deg' if seg.angle else ''}")
    else:
        c2.write("No lines found.")
    if seg.ink is not None:
        st.image((~seg.ink).astype("uint8") * 255, width="stretch", caption="Ink mask used for line splitting")
warning = sg.suspicious(seg)
if warning:
    st.warning(warning)
if not seg.boxes:
    st.warning("No text was found (the image or the cropped region looks blank). Try another photo, "
               "change the manual crop, or tick 'Treat whole image as a single line'.")
    st.stop()

# Model after segmentation, so the line boxes can be checked even if a model is unavailable.
with st.spinner(f"Loading {label} ..."):
    model, problem, load_s = load_model(model_key)
if problem:
    st.error(problem)
    st.stop()
if model_key == "crnn" and model.info.get("limit"):
    st.warning(f"This CRNN checkpoint comes from a --limit smoke run ({model.info['limit']} lines); "
               "expect poor text. Use the full training run's best.pt.")

# Results are kept in the session (in memory) so download clicks do not recompute them.
options = {"trocr": {"num_beams": 4 if beam else 1}, "crnn": {"enhance": bool(enhance)}}.get(model_key, {})
key = (hashlib.sha256(uploaded.getvalue()).hexdigest(), model_key, single_line, deskew, method, crop,
       detect_paper, ignore_colour, tuple(sorted(options.items())))
if st.session_state.get("result_key") != key:
    texts, bar = [], st.progress(0.0, text="Recognising lines ...")
    t0 = time.perf_counter()
    with st.spinner("Recognising ..."):
        for i, line_img in enumerate(seg.crops, 1):
            texts.append(model.predict(line_img, **options))
            bar.progress(i / len(seg.boxes), text=f"Line {i} of {len(seg.boxes)}")
    elapsed = time.perf_counter() - t0
    bar.empty()
    st.session_state.update(result_key=key, texts=texts, elapsed=elapsed)
raw_texts, elapsed = st.session_state["texts"], st.session_state["elapsed"]
texts = [export.tidy_spacing(t) for t in raw_texts] if tidy else list(raw_texts)

st.success(f"{len(texts)} line(s) in {elapsed:.2f} s on {str(model.device).upper()} "
           f"(model loading excluded; loading took {load_s:.1f} s once)")
st.caption("Options on: " + ", ".join(export.options_on(
    beam=beam, enhance=enhance, tidy=tidy, single_line=single_line, ignore_colour=ignore_colour,
    detect_paper=detect_paper, deskew=deskew, method=method, crop=crop)))
st.subheader("Lines")
for i, (t, line_img) in enumerate(zip(texts, seg.crops), 1):
    c1, c2 = st.columns([1, 2])
    c1.image(line_img, width="stretch", clamp=True)
    c2.markdown(f"**{i}.** {t if t else '*(nothing recognised)*'}")
with st.expander("Raw model output (before any display cleanup)"):
    st.code("\n".join(raw_texts) or "(empty)", language=None)

joined = "\n".join(texts)
st.subheader("Text")
edited = st.text_area("Recognised text (you can edit it before downloading)", joined, height=220)

stem = Path(uploaded.name).stem or "handwriting"
pdf, replaced = export.make_pdf(edited, meta=f"Model: {label} | {time.strftime('%Y-%m-%d %H:%M')}")
c1, c2 = st.columns(2)
c1.download_button("Download .txt", export.text_bytes(edited), f"{stem}.txt", "text/plain; charset=utf-8",
                    on_click="ignore")
c2.download_button("Download PDF", pdf, f"{stem}.pdf", "application/pdf", on_click="ignore")
if replaced:
    st.caption(f"{replaced} character(s) are not in the PDF font and appear as '?' in the PDF "
               "(the .txt keeps them).")
