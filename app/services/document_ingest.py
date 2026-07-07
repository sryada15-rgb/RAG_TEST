import csv
import io
from pathlib import Path
from typing import Optional


def extract_text_from_upload(file_obj) -> str:
    filename = (getattr(file_obj, "filename", "") or "").lower()
    content = file_obj.file.read() if hasattr(file_obj, "file") else b""
    if not content:
        return ""

    if filename.endswith(".csv"):
        return parse_csv_bytes(content)

    if filename.endswith(".pdf"):
        return parse_pdf_bytes(content)

    return content.decode("utf-8", errors="ignore")


def parse_csv_bytes(content: bytes) -> str:
    text_stream = io.StringIO(content.decode("utf-8", errors="ignore"))
    reader = csv.reader(text_stream)
    rows = list(reader)
    if not rows:
        return ""
    return "\n".join([", ".join(row) for row in rows])


def parse_pdf_bytes(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        return "PDF parsing is not available because the pypdf package is not installed."

    try:
        reader = PdfReader(io.BytesIO(content))
        pages = []
        for page in reader.pages:
            text = page.extract_text() or ""
            pages.append(text)
        return "\n\n".join(pages).strip()
    except Exception as exc:
        return f"Unable to parse PDF: {exc}"
