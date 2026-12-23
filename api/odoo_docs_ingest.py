"""Load crawled Odoo pages and their chunks into PostgreSQL with page/chunk links."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import psycopg

from api.storage import connect

from api.text_cleanup import repair_text

DATA = Path(os.environ.get("ODOO_KB_DIR", "/data/knowledge_base"))
PAGES = DATA / "odoo-20.0-pages.jsonl"
CHUNKS = DATA / "odoo-20.0-chunks.jsonl"


def initialize() -> None:
    with connect() as db:
        # pgvector keeps vector search beside the documentation metadata in PostgreSQL.
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("""CREATE TABLE IF NOT EXISTS odoo_doc_pages (
            page_id TEXT PRIMARY KEY, source_url TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
            application TEXT, version TEXT NOT NULL, section_path JSONB NOT NULL,
            content TEXT NOT NULL, content_hash TEXT NOT NULL, crawled_at TIMESTAMPTZ NOT NULL DEFAULT NOW())""")
        db.execute("""CREATE TABLE IF NOT EXISTS odoo_doc_chunks (
            chunk_id TEXT PRIMARY KEY, page_id TEXT NOT NULL REFERENCES odoo_doc_pages(page_id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL, heading_path JSONB NOT NULL, content TEXT NOT NULL,
            embedding VECTOR(384),
            embedding_model TEXT,
            search_vector TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            UNIQUE(page_id, chunk_index))""")
        # Existing chunk tables are upgraded in place; their vectors are filled by odoo_docs_embed.
        db.execute("ALTER TABLE odoo_doc_chunks ADD COLUMN IF NOT EXISTS embedding VECTOR(384)")
        db.execute("ALTER TABLE odoo_doc_chunks ADD COLUMN IF NOT EXISTS embedding_model TEXT")
        db.execute("CREATE INDEX IF NOT EXISTS idx_odoo_chunks_search ON odoo_doc_chunks USING GIN(search_vector)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_odoo_chunks_page ON odoo_doc_chunks(page_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_odoo_chunks_embedding ON odoo_doc_chunks USING hnsw (embedding vector_cosine_ops)")



def main() -> None:
    if not PAGES.is_file() or not CHUNKS.is_file():
        raise SystemExit("Run the crawler and chunker first; expected pages and chunks JSONL files.")
    initialize()
    page_ids: dict[str, str] = {}
    pages = 0
    with PAGES.open(encoding="utf-8") as source, connect() as db:
        existing = db.execute("SELECT page_id, source_url FROM odoo_doc_pages").fetchall()
        page_id_by_url = {item["source_url"]: item["page_id"] for item in existing}
        url_by_page_id = {item["page_id"]: item["source_url"] for item in existing}
        for line in source:
            try: row = json.loads(line)
            except json.JSONDecodeError: continue
            if row.get("crawl_status") != "ok" or not row.get("source_url"): continue
            url = row["source_url"]
            # Reuse stored IDs when ingesting an existing URL. For a legacy ID already
            # occupied by another URL, derive a deterministic collision-safe ID.
            page_id = page_id_by_url.get(url) or hashlib.sha256(url.encode("utf-8")).hexdigest()
            if url_by_page_id.get(page_id) not in (None, url):
                suffix = 1
                while True:
                    candidate = hashlib.sha256(f"{url}::odoo-doc-page::{suffix}".encode("utf-8")).hexdigest()
                    if candidate not in url_by_page_id or url_by_page_id[candidate] == url:
                        page_id = candidate
                        break
                    suffix += 1
            page_ids[url] = page_id
            content = repair_text(row.get("content", ""))
            row["title"] = repair_text(row.get("title", ""))
            db.execute("""INSERT INTO odoo_doc_pages(page_id,source_url,title,application,version,section_path,content,content_hash)
                VALUES(%s,%s,%s,%s,%s,%s::jsonb,%s,%s) ON CONFLICT(page_id) DO UPDATE SET
                source_url=EXCLUDED.source_url,
                title=EXCLUDED.title, application=EXCLUDED.application, version=EXCLUDED.version,
                section_path=EXCLUDED.section_path, content=EXCLUDED.content, content_hash=EXCLUDED.content_hash,
                crawled_at=NOW()""", (page_id,url,row.get("title", ""),row.get("application"),row.get("version","20.0"),json.dumps(row.get("section_path",[])),content,hashlib.sha256(content.encode()).hexdigest()))
            page_id_by_url[url] = page_id
            url_by_page_id[page_id] = url
            pages += 1
    chunks = 0
    rows_by_page: dict[str, list[dict]] = {}
    with CHUNKS.open(encoding="utf-8") as source:
        for line in source:
            try: row = json.loads(line)
            except json.JSONDecodeError: continue
            page_id = page_ids.get(row.get("source_url"))
            if page_id:
                rows_by_page.setdefault(page_id, []).append(row)
    with connect() as db:
        # Chunk IDs hash the chunk text, so changed text yields new IDs. Remove a page's
        # chunks that the current chunk file no longer produces before inserting, or the
        # (page_id, chunk_index) uniqueness rule would reject the new rows.
        stale = 0
        for page_id, page_rows in rows_by_page.items():
            stale += db.execute(
                "DELETE FROM odoo_doc_chunks WHERE page_id = %s AND NOT (chunk_id = ANY(%s))",
                (page_id, [row["chunk_id"] for row in page_rows]),
            ).rowcount
        print(f"Removed {stale} chunks whose text changed or no longer exists.")
        for row in (row for page_rows in rows_by_page.values() for row in page_rows):
            page_id = page_ids[row["source_url"]]
            db.execute("""INSERT INTO odoo_doc_chunks(chunk_id,page_id,chunk_index,heading_path,content)
                VALUES(%s,%s,%s,%s::jsonb,%s) ON CONFLICT(chunk_id) DO UPDATE SET
                page_id=EXCLUDED.page_id, chunk_index=EXCLUDED.chunk_index,
                heading_path=EXCLUDED.heading_path,
                embedding=CASE WHEN odoo_doc_chunks.content IS DISTINCT FROM EXCLUDED.content THEN NULL ELSE odoo_doc_chunks.embedding END,
                content=EXCLUDED.content""",
                (row["chunk_id"],page_id,row["chunk_index"],json.dumps(row.get("heading_path",[])),row["content"]))
            chunks += 1
    with connect() as db:
        counts = db.execute("SELECT (SELECT count(*) FROM odoo_doc_pages) AS page_count, (SELECT count(*) FROM odoo_doc_chunks) AS chunk_count").fetchone()
    print(f"Loaded {pages} pages and {chunks} chunks. Database totals: {counts['page_count']} pages, {counts['chunk_count']} chunks.")
    # Derive area/category/app/localisation columns from each page URL.
    from api.odoo_catalog import ensure_page_metadata
    print(f"Updated catalog metadata for {ensure_page_metadata()} pages.")


if __name__ == "__main__":
    main()
