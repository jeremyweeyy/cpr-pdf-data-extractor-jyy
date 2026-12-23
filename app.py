import io
import re

import fitz
import pandas as pd
import pytesseract
import streamlit as st
from PIL import Image
from pytesseract import Output

st.set_page_config(page_title="CPR PDF Data Extractor", page_icon="📊", layout="wide")

COLUMNS = [
    "Source PDF", "Page", "Session / Participant Filename", "CPR Score", "Stopwatch Timing",
    "Mean Depth", "Total Compressions", "Good Release (%)", "Good Depth (%)",
    "Compression Error", "Average Rate", "Total Ventilations", "Average Volume",
    "Longest Pause", "Low Volume", "Good Volume", "High Volume", "Check",
]

# field: (label printed on the report, where the value sits, expected format)
FIELDS = {
    "CPR Score": ("CPR Score", "above", r"\d{1,3}%?"),
    "Mean Depth": ("Mean depth", "above", r"\d+ ?mm"),
    "Total Compressions": ("total compressions", "left", r"\d+"),
    "Good Release (%)": ("Good release", "left", r"\d{1,3}%"),
    "Good Depth (%)": ("Good depth", "left", r"\d{1,3}%"),
    "Average Rate": ("Average rate", "above", r"\d+ ?/min"),
    "Total Ventilations": ("total ventilations", "left", r"\d+"),
    "Average Volume": ("Average volume", "above", r"\d+ ?ml"),
    "Longest Pause": ("Longest pause", "above", r"\d{2}:\d{2}"),
    "Low Volume": ("Low volume", "above", r"\d+"),
    "Good Volume": ("Good volume", "above", r"\d+"),
    "High Volume": ("High volume", "above", r"\d+"),
}


def clean(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def group_rows(words):
    """Group (x0, y0, x1, y1, text) words into lines, each sorted left to right."""
    rows = []
    for w in sorted(words, key=lambda w: (w[1] + w[3]) / 2):
        if rows and abs((w[1] + w[3]) / 2 - (rows[-1][0][1] + rows[-1][0][3]) / 2) < 6:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r) for r in rows]


def pdf_words(page):
    return [tuple(w[:5]) for w in page.get_text("words")]


def ocr_words(page, dpi=300):
    """Fallback for scanned pages. Positions are converted back to PDF points."""
    scale = dpi / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    d = pytesseract.image_to_data(img, output_type=Output.DICT, config="--psm 11")
    return [
        (d["left"][i] / scale, d["top"][i] / scale,
         (d["left"][i] + d["width"][i]) / scale, (d["top"][i] + d["height"][i]) / scale,
         d["text"][i].strip())
        for i in range(len(d["text"])) if d["text"][i].strip()
    ]


def find_label(rows, label):
    target = clean(label)
    for row in rows:
        for i in range(len(row)):
            joined = ""
            for j in range(i, len(row)):
                joined += clean(row[j][4])
                if joined == target:
                    part = row[i:j + 1]
                    box = (part[0][0], min(w[1] for w in part), part[-1][2], max(w[3] for w in part))
                    return row, i, box
    return None


def get_value(rows, label, where):
    found = find_label(rows, label)
    if not found:
        return ""
    row, i, (x0, y0, x1, y1) = found
    if where == "left":
        if i > 0 and x0 - row[i - 1][2] < 80:
            return row[i - 1][4]
        return ""
    best = []
    for r in rows:
        near = [w for w in r
                if -4 <= y0 - w[3] < 25 and x0 - 10 <= (w[0] + w[2]) / 2 <= x1 + 10]
        if near:
            best = near  # rows run top to bottom, so the last match is the closest
    return " ".join(w[4] for w in best)


def ocr_volume_counts(page, rows, record):
    """Lone digits are often skipped by full-page OCR, so read each one on its own."""
    for field in ("Low Volume", "Good Volume", "High Volume"):
        found = find_label(rows, field)
        if record[field] or not found:
            continue
        x0, y0, x1, _ = found[2]
        mid = (x0 + x1) / 2
        clip = fitz.Rect(mid - 15, y0 - 27, mid + 15, y0 - 2)
        pix = page.get_pixmap(matrix=fitz.Matrix(6, 6), clip=clip, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(
            img, config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
        if text.isdigit():
            record[field] = text


def parse_words(words, page=None):
    rows = group_rows(words)
    record = {c: "" for c in COLUMNS}
    problems = []

    # Filename: the top line, leaving out the "Page 1 of 2" marker on the right.
    if rows:
        top = " ".join(w[4] for w in rows[0])
        top = re.split(r"\s*(?:Page\s*)?\d+\s*of\s*\d+\s*$", top)[0]
        record["Session / Participant Filename"] = re.sub(r"\s*_\s*", "_", top).strip()

    # Stopwatch: the mm:ss that follows "CPR" on the session line.
    for row in rows:
        m = re.search(r"CPR\s+\D{0,4}?(\d{2}:\d{2})\b", " ".join(w[4] for w in row))
        if m:
            record["Stopwatch Timing"] = m.group(1)
            break
    if not record["Stopwatch Timing"]:
        problems.append("Stopwatch Timing")

    for field, (label, where, pattern) in FIELDS.items():
        value = get_value(rows, label, where)
        if re.fullmatch(pattern, value, re.I):
            record[field] = value
        else:
            problems.append(field)

    if page is not None:
        ocr_volume_counts(page, rows, record)
        problems = [f for f in problems if not record[f]]

    record["Check"] = ", ".join(problems)
    return record


def extract_record(pdf_name, page_index, page):
    words = pdf_words(page)
    method = "PDF text"
    if len(words) < 20:  # no usable text layer, so this is a scan
        words, method = ocr_words(page), "OCR"
    record = parse_words(words, page if method == "OCR" else None)
    record["Source PDF"] = pdf_name
    record["Page"] = page_index + 1
    log = f"Page {page_index + 1} ({method}): " + " ".join(w[4] for w in words)[:1200]
    return record, log


def process_pdf(upload):
    rows, logs = [], []
    with fitz.open(stream=upload.getvalue(), filetype="pdf") as doc:
        # Each entry occupies two pages: process pages 1, 3, 5, ...
        for idx in range(0, len(doc), 2):
            record, log = extract_record(upload.name, idx, doc[idx])
            rows.append(record)
            logs.append(log)
    return rows, logs


st.title("CPR PDF Data Extractor")
st.caption("Upload CPR report PDFs, review the results, then export to Excel or CSV.")

with st.expander("Extraction rules"):
    st.markdown("""
- Each entry occupies **two pages**; only pages 1, 3, 5… are read.
- PDF text is read directly. OCR is used only for scanned pages.
- **Check** lists fields that could not be read. Blank does not mean zero.
- Compression Error is left blank on purpose.
""")

uploads = st.file_uploader("Upload one or more PDF files", type=["pdf"], accept_multiple_files=True)

if uploads and st.button("Extract data", type="primary"):
    all_rows, all_logs, errors = [], [], []
    progress = st.progress(0.0)
    for i, upload in enumerate(uploads):
        try:
            rows, logs = process_pdf(upload)
            all_rows.extend(rows)
            all_logs.extend(f"{upload.name}: {x}" for x in logs)
        except Exception as exc:
            errors.append(f"{upload.name}: {exc}")
        progress.progress((i + 1) / len(uploads))
    st.session_state.update(records=all_rows, logs=all_logs, errors=errors)

if st.session_state.get("errors"):
    st.error("Some files could not be processed:\n\n" + "\n\n".join(st.session_state["errors"]))

if st.session_state.get("records"):
    df = pd.DataFrame(st.session_state["records"], columns=COLUMNS)
    st.subheader(f"Extracted records ({len(df)})")
    st.info("Click a cell to correct it. Verify values against the original PDF.")
    edited = st.data_editor(df, hide_index=True, num_rows="dynamic", key="review_table")

    xlsx = io.BytesIO()
    with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
        edited.to_excel(writer, index=False, sheet_name="CPR Data")
    c1, c2 = st.columns(2)
    c1.download_button("Download Excel (.xlsx)", xlsx.getvalue(), "cpr_extracted_data.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    c2.download_button("Download CSV (.csv)", edited.to_csv(index=False).encode("utf-8-sig"),
                       "cpr_extracted_data.csv", "text/csv")

    with st.expander("Diagnostics"):
        st.caption("May contain participant information.")
        for log in st.session_state.get("logs", []):
            st.text(log)
elif "records" in st.session_state:
    st.warning("No records were extracted.")
