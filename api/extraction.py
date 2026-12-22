"""PDF and DOCX validation and text extraction helpers."""

from __future__ import annotations

import io
import re
import zipfile

import pymupdf
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def validate_signature(file_bytes: bytes, extension: str) -> None:
    expected = b"%PDF-" if extension == "pdf" else b"PK"
    if not file_bytes.startswith(expected):
        raise ValueError(f"The file extension says {extension.upper()}, but the file signature is invalid.")


def extract_pdf(file_bytes: bytes) -> list[dict[str, str]]:
    """Extract one text block per page, retaining page numbers for later citations."""
    with pymupdf.open(stream=file_bytes, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("This PDF is password-protected. Remove its password and upload it again.")
        sections = [
            {"reference": f"Page {number}", "text": page.get_text("text").strip()}
            for number, page in enumerate(document, 1)
        ]
    if not any(section["text"] for section in sections):
        raise ValueError(
            "No selectable text was found. This PDF may be scanned; OCR support is not included yet."
        )
    return sections


def extract_docx(file_bytes: bytes) -> list[dict[str, str]]:
    """Extract DOCX paragraphs and tables in reading order, anchored to headings."""
    # DOCX is a ZIP package; check its main content part before parsing.
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("The DOCX package is missing its document content.")

    document = Document(io.BytesIO(file_bytes))
    sections: list[dict[str, str]] = []
    current_heading = "Document"
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = clean_text(paragraph.text)
            if not text:
                continue
            if paragraph.style and paragraph.style.name.lower().startswith("heading"):
                current_heading = text
            sections.append({"reference": current_heading, "text": text})
        elif tag == "tbl":
            table = Table(child, document)
            rows = [" | ".join(clean_text(cell.text) for cell in row.cells) for row in table.rows]
            table_text = "\n".join(row for row in rows if row.strip(" |"))
            if table_text:
                sections.append({"reference": f"{current_heading} · Table", "text": table_text})

    if not sections:
        raise ValueError("No readable text was found in this DOCX document.")
    return sections


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
