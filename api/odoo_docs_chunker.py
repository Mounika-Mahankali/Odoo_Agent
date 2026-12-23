"""Create heading-aware, source-linked search chunks from the crawled JSONL pages."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

from api.text_cleanup import repair_text

ROOT = Path(os.environ.get("ODOO_KB_DIR", "/data/knowledge_base"))
PAGES = ROOT / "odoo-20.0-pages.jsonl"
CHUNKS = ROOT / "odoo-20.0-chunks.jsonl"
MAX_CHARS = int(os.environ.get("ODOO_KB_CHUNK_CHARS", "1800"))
OVERLAP_CHARS = int(os.environ.get("ODOO_KB_CHUNK_OVERLAP", "180"))


def make_chunks(page: dict) -> list[dict]:
    # Repair pages crawled with the wrong character set before chunking and hashing.
    page = {**page, "title": repair_text(page.get("title", "")), "content": repair_text(page.get("content", ""))}
    units = [line.strip() for line in page.get("content", "").splitlines() if line.strip()]
    result, buffer, headings = [], [], []
    size = 0

    def emit():
        nonlocal buffer, size
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        index = len(result)
        stable = f"{page.get('source_url','')}|{index}|{text}"
        result.append({
            "chunk_id": hashlib.sha256(stable.encode("utf-8")).hexdigest(),
            "page_title": page.get("title", ""),
            "application": page.get("application"),
            "version": page.get("version", "20.0"),
            "section_path": page.get("section_path", []),
            "heading_path": list(headings),
            "content": text,
            "source_url": page["source_url"],
            "chunk_index": index,
        })
        overlap = []
        remain = OVERLAP_CHARS
        for old in reversed(buffer):
            if remain <= 0:
                break
            overlap.insert(0, old[-remain:])
            remain -= len(overlap[0])
        buffer, size = overlap, sum(map(len, overlap))

    for unit in units:
        match = re.match(r"<h([1-6])>\s*(.*)", unit)
        if match:
            emit()
            level, heading = int(match.group(1)), match.group(2).strip()
            headings = headings[:max(0, level - 1)]
            headings.append(heading)
        if size and size + len(unit) + 1 > MAX_CHARS:
            emit()
        if len(unit) > MAX_CHARS:
            for start in range(0, len(unit), MAX_CHARS):
                part = unit[start:start + MAX_CHARS]
                buffer.append(part)
                size += len(part)
                emit()
        else:
            buffer.append(unit)
            size += len(unit) + 1
    emit()
    return result


def main() -> None:
    if not PAGES.exists():
        raise SystemExit(f"Crawl file not found: {PAGES}")
    temporary = CHUNKS.with_suffix(".jsonl.tmp")
    pages = chunks = 0
    with PAGES.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as output:
        for line in source:
            try:
                page = json.loads(line)
            except json.JSONDecodeError:
                continue
            if page.get("crawl_status") != "ok" or not page.get("content"):
                continue
            page_chunks = make_chunks(page)
            for chunk in page_chunks:
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            pages += 1
            chunks += len(page_chunks)
    temporary.replace(CHUNKS)
    print(f"Chunked {pages} pages into {chunks} source-linked chunks: {CHUNKS}")


if __name__ == "__main__":
    main()
