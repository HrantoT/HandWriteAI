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
    "CRNN (trained from scratch)": ("crnn", "Trained from scratch by us on IAM-line (no pretrained weights)."),
    "TrOCR base handwritten (pretrained, already fine-tuned on IAM by Microsoft)":
        ("trocr", "Pretrained: Microsoft's released checkpoint, used as-is (not trained by us). "
                  "Downloaded on first use (about 1.3 GB)."),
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
    single_line = st.checkbox("Treat whole image as a single line", value=False)
    deskew = st.checkbox("Deskew before splitting lines", value=False, disabled=single_line)
    method = st.radio("Threshold", ["adaptive", "otsu"], horizontal=True, disabled=single_line,
                      help="Adaptive copes better with shadows on phone photos; Otsu suits clean scans.")

uploaded = st.file_uploader("Image (jpg, jpeg, png)", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.stop()

image = read_upload(uploaded)
if image is None:
    st.error("This file could not be read as an image.")
    st.stop()
st.image(image, caption="Uploaded image", width="stretch")

with st.spinner(f"Loading {label} ..."):
    model, problem, load_s = load_model(model_key)
if problem:
    st.error(problem)
    st.stop()
if model_key == "crnn" and model.info.get("limit"):
    st.warning(f"This CRNN checkpoint comes from a --limit smoke run ({model.info['limit']} lines); "
               "expect poor text. Use the full training run's best.pt.")

seg = sg.segment(image, method=method, deskew=deskew, single_line=single_line)
with st.expander(f"Detected lines ({len(seg.boxes)}; {seg.note})"):
    if seg.boxes:
        st.image(sg.draw_boxes(seg), width="stretch",
                 caption=f"Line boxes{f', deskewed by {seg.angle:+.2f} deg' if seg.angle else ''}")
    else:
        st.write("No lines found.")
if not seg.boxes:
    st.warning("No text was found in this image (it looks blank). Try another photo, or tick "
               "'Treat whole image as a single line'.")
    st.stop()

# Results are kept in the session (in memory) so download clicks do not recompute them.
key = (hashlib.sha256(uploaded.getvalue()).hexdigest(), model_key, single_line, deskew, method)
if st.session_state.get("result_key") != key:
    texts, bar = [], st.progress(0.0, text="Recognising lines ...")
    t0 = time.perf_counter()
    with st.spinner("Recognising ..."):
        for i, crop in enumerate(seg.crops, 1):
            texts.append(model.predict(crop))
            bar.progress(i / len(seg.boxes), text=f"Line {i} of {len(seg.boxes)}")
    elapsed = time.perf_counter() - t0
    bar.empty()
    st.session_state.update(result_key=key, texts=texts, elapsed=elapsed)
texts, elapsed = st.session_state["texts"], st.session_state["elapsed"]

st.success(f"{len(texts)} line(s) in {elapsed:.2f} s on {str(model.device).upper()} "
           f"(model loading excluded; loading took {load_s:.1f} s once)")
st.subheader("Lines")
for i, (t, crop) in enumerate(zip(texts, seg.crops), 1):
    c1, c2 = st.columns([1, 2])
    c1.image(crop, width="stretch", clamp=True)
    c2.markdown(f"**{i}.** {t if t else '*(nothing recognised)*'}")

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
