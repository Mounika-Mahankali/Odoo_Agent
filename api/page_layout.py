"""Page numbers for the proposal's table of contents, read from a PDF that LibreOffice lays out.

python-docx cannot lay out pages, and a table of contents that Word updates on open numbers every entry 1 (a
downloaded file opens in Protected View, and Word updates the field before it has laid out the pages). So the draft is
rendered once with LibreOffice (headless) and the page of every heading is read from the PDF's bookmarks, which
LibreOffice writes for each heading. The same rendering gives the PDF the consultant can send.

Without LibreOffice (a local run outside Docker) `to_pdf` returns None: the entries stay without page numbers and the
consultant updates the field in Word."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = int(os.getenv("PROPOSAL_PDF_TIMEOUT_SECONDS", "300"))


def soffice() -> str | None:
    return shutil.which("soffice") or shutil.which("libreoffice")


def to_pdf(docx: bytes) -> bytes | None:
    """The document as LibreOffice lays it out, or None when LibreOffice is missing or fails."""
    binary = soffice()
    if not binary:
        return None
    with tempfile.TemporaryDirectory(prefix="proposal-pdf-") as folder:
        source = Path(folder) / "proposal.docx"
        source.write_bytes(docx)
        # A profile of its own, so two drafts can render at the same time.
        profile = (Path(folder) / "profile").as_uri()
        try:
            subprocess.run(
                [binary, f"-env:UserInstallation={profile}", "--headless", "--norestore", "--nologo",
                 "--convert-to", "pdf", "--outdir", folder, str(source)],
                check=True, capture_output=True, timeout=TIMEOUT_SECONDS,
            )
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning("Could not render the proposal as PDF: %s", error)
            return None
        target = Path(folder) / "proposal.pdf"
        return target.read_bytes() if target.is_file() else None


def heading_pages(pdf: bytes) -> list[tuple[str, int]]:
    """(heading text, page number counted from the cover as page 1) for every bookmark, in document order."""
    import pymupdf

    with pymupdf.open(stream=pdf, filetype="pdf") as document:
        return [(str(entry[1]), int(entry[2])) for entry in document.get_toc(simple=True) if entry[2] > 0]


def _key(text: str) -> str:
    return re.sub(r"\W+", " ", (text or "").casefold()).strip()


def match_pages(entries: Sequence[str], headings: Sequence[tuple[str, int]]) -> list[int | None]:
    """The page of each table-of-contents entry: the next heading with the same text, in document order.

    Matching in order keeps two headings with the same text (a module and a chapter, say) on their own pages; an entry
    without a match gets None."""
    pages: list[int | None] = []
    start = 0
    for entry in entries:
        key, found = _key(entry), None
        for position in range(start, len(headings)):
            if _key(headings[position][0]) == key:
                found, start = headings[position][1], position + 1
                break
        pages.append(found)
    return pages
