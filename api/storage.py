"""PostgreSQL persistence and one-time migration from the intake prototype's SQLite store."""

from __future__ import annotations

import json
import hashlib
import os
import re
import sqlite3
from pathlib import Path, PureWindowsPath
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg import sql


DATA_DIR = Path(os.environ.get("RFP_DATA_DIR", "/data"))
UPLOAD_DIR = DATA_DIR / "uploads"
LEGACY_DATABASE = DATA_DIR / "rfp_records.sqlite3"
DATABASE_NAME = os.environ.get("PGDATABASE", "odoo_agent")
LEGACY_POSTGRES_DATABASE = os.environ.get("PGLEGACYDATABASE", "rfp_agent")
DATABASE_USER = os.environ.get("PGUSER", "rfp_app")


def connect() -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("PGHOST", "db"),
        port=int(os.environ.get("PGPORT", "5432")),
        dbname=DATABASE_NAME,
        user=DATABASE_USER,
        password=os.environ.get("PGPASSWORD", "rfp_local_only_change_me"),
        row_factory=dict_row,
    )


def visible_storage_key(document_id: str, original_name: str, extension: str) -> str:
    """Include a safe version of the upload name so files are recognizable on the host."""
    basename = PureWindowsPath(original_name).name
    stem = Path(basename).stem
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:80] or "rfp"
    return f"uploads/{document_id}_{safe_stem}.{extension}"


def ensure_application_database() -> None:
    """Create the shared application database when upgrading an existing PG volume."""
    with psycopg.connect(
        host=os.environ.get("PGHOST", "db"),
        port=int(os.environ.get("PGPORT", "5432")),
        dbname="postgres",
        user=DATABASE_USER,
        password=os.environ.get("PGPASSWORD", "rfp_local_only_change_me"),
        autocommit=True,
    ) as connection:
        exists = connection.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (DATABASE_NAME,)
        ).fetchone()
        if not exists:
            connection.execute(
                sql.SQL("CREATE DATABASE {} OWNER {}").format(
                    sql.Identifier(DATABASE_NAME), sql.Identifier(DATABASE_USER)
                )
            )


def initialize_database() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    ensure_application_database()
    with connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS rfp_documents (
                id TEXT PRIMARY KEY,
                original_name TEXT NOT NULL,
                extension TEXT NOT NULL CHECK (extension IN ('pdf', 'docx')),
                size_bytes BIGINT NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                uploaded_at TIMESTAMPTZ NOT NULL,
                storage_key TEXT NOT NULL,
                extracted_text TEXT NOT NULL,
                sections JSONB NOT NULL
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_rfp_documents_uploaded_at "
            "ON rfp_documents (uploaded_at DESC)"
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS rfp_requirement_extractions (
                id TEXT PRIMARY KEY,
                rfp_id TEXT NOT NULL UNIQUE REFERENCES rfp_documents(id) ON DELETE CASCADE,
                extraction_model TEXT NOT NULL,
                requirements JSONB NOT NULL DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )"""
        )
        # Placeholder -> original name map from local redaction (never sent to the LLM), and
        # model output that could not be found verbatim in the RFP, kept for consultant review.
        connection.execute(
            """ALTER TABLE rfp_requirement_extractions
               ADD COLUMN IF NOT EXISTS redaction_map JSONB NOT NULL DEFAULT '{}'::jsonb,
               ADD COLUMN IF NOT EXISTS unverified_passages JSONB NOT NULL DEFAULT '[]'::jsonb,
               ADD COLUMN IF NOT EXISTS keep_terms JSONB NOT NULL DEFAULT '[]'::jsonb"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS rfp_comparison_items (
                id TEXT PRIMARY KEY,
                rfp_id TEXT NOT NULL REFERENCES rfp_documents(id) ON DELETE CASCADE,
                source_requirement_id TEXT NOT NULL,
                item JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (rfp_id, id)
            )"""
        )
        migrate_requirement_rows_to_bundles(connection)
    migrate_legacy_postgres()


def normalize_upload_filenames() -> int:
    """Rename legacy UUID-only upload names and update their database keys."""
    with connect() as connection:
        records = connection.execute(
            "SELECT id, original_name, extension, storage_key, sha256 FROM rfp_documents"
        ).fetchall()

    updated = 0
    for record in records:
        new_key = visible_storage_key(record["id"], record["original_name"], record["extension"])
        old_key = record["storage_key"]
        if new_key == old_key:
            continue
        old_path = UPLOAD_DIR / Path(old_key).name
        new_path = UPLOAD_DIR / Path(new_key).name
        if old_path.is_file():
            if new_path.exists():
                existing_hash = hashlib.sha256(new_path.read_bytes()).hexdigest()
                if existing_hash != record["sha256"]:
                    raise RuntimeError(f"Upload filename collision for document {record['id']}.")
                old_path.unlink()
            else:
                os.replace(old_path, new_path)
        if new_path.is_file():
            with connect() as connection:
                connection.execute(
                    "UPDATE rfp_documents SET storage_key = %s WHERE id = %s",
                    (new_key, record["id"]),
                )
            updated += 1
    return updated


def migrate_legacy_postgres() -> int:
    """Copy RFP rows from the earlier rfp_agent database, leaving it intact for rollback."""
    if LEGACY_POSTGRES_DATABASE == DATABASE_NAME:
        return 0
    with psycopg.connect(
        host=os.environ.get("PGHOST", "db"),
        port=int(os.environ.get("PGPORT", "5432")),
        dbname="postgres",
        user=DATABASE_USER,
        password=os.environ.get("PGPASSWORD", "rfp_local_only_change_me"),
        row_factory=dict_row,
    ) as maintenance:
        legacy_exists = maintenance.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (LEGACY_POSTGRES_DATABASE,)
        ).fetchone()
    if not legacy_exists:
        return 0

    with psycopg.connect(
        host=os.environ.get("PGHOST", "db"),
        port=int(os.environ.get("PGPORT", "5432")),
        dbname=LEGACY_POSTGRES_DATABASE,
        user=DATABASE_USER,
        password=os.environ.get("PGPASSWORD", "rfp_local_only_change_me"),
        row_factory=dict_row,
    ) as legacy_connection:
        columns = {
            row["column_name"]
            for row in legacy_connection.execute(
                """SELECT column_name FROM information_schema.columns
                   WHERE table_schema = 'public' AND table_name = 'rfp_documents'"""
            ).fetchall()
        }
        if not columns:
            return 0
        if {"storage_key", "sections"}.issubset(columns):
            rows = legacy_connection.execute(
                """SELECT id, original_name, extension, size_bytes, sha256, uploaded_at,
                          storage_key, extracted_text, sections FROM rfp_documents"""
            ).fetchall()
        elif {"original_path", "sections_json"}.issubset(columns):
            rows = legacy_connection.execute(
                """SELECT id, original_name, extension, size_bytes, sha256, uploaded_at,
                          original_path, extracted_text, sections_json FROM rfp_documents"""
            ).fetchall()
        else:
            return 0

    migrated = 0
    with connect() as connection:
        for row in rows:
            legacy_sections = row.get("sections", row.get("sections_json"))
            if isinstance(legacy_sections, str):
                legacy_sections = json.loads(legacy_sections)
            sections = [
                section if isinstance(section, dict)
                else {"reference": section[0], "text": section[1]}
                for section in legacy_sections
            ]
            storage_key = row.get("storage_key") or f"uploads/{Path(row['original_path']).name}"
            storage_key = f"uploads/{Path(storage_key).name}"
            inserted = connection.execute(
                """INSERT INTO rfp_documents
                   (id, original_name, extension, size_bytes, sha256, uploaded_at,
                    storage_key, extracted_text, sections)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                   ON CONFLICT (sha256) DO NOTHING""",
                (
                    row["id"], row["original_name"], row["extension"], row["size_bytes"],
                    row["sha256"], row["uploaded_at"], storage_key, row["extracted_text"],
                    json.dumps(sections, ensure_ascii=False),
                ),
            )
            migrated += inserted.rowcount
    return migrated


def migrate_legacy_sqlite() -> int:
    """Copy old prototype metadata into PostgreSQL while retaining its files in the shared volume."""
    if not LEGACY_DATABASE.exists():
        return 0

    legacy = sqlite3.connect(LEGACY_DATABASE)
    legacy.row_factory = sqlite3.Row
    try:
        rows = legacy.execute(
            """SELECT id, original_name, extension, size_bytes, sha256, uploaded_at,
                      original_path, extracted_text, sections_json FROM rfp_documents"""
        ).fetchall()
    except sqlite3.Error:
        return 0
    finally:
        legacy.close()

    migrated = 0
    with connect() as connection:
        for row in rows:
            old_path = Path(row["original_path"])
            storage_key = f"uploads/{old_path.name}"
            legacy_sections: Any = json.loads(row["sections_json"])
            sections = [
                section
                if isinstance(section, dict)
                else {"reference": section[0], "text": section[1]}
                for section in legacy_sections
            ]
            result = connection.execute(
                """INSERT INTO rfp_documents
                   (id, original_name, extension, size_bytes, sha256, uploaded_at,
                    storage_key, extracted_text, sections)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                   ON CONFLICT (sha256) DO NOTHING""",
                (
                    row["id"], row["original_name"], row["extension"], row["size_bytes"],
                    row["sha256"], row["uploaded_at"], storage_key, row["extracted_text"],
                    json.dumps(sections, ensure_ascii=False),
                ),
            )
            migrated += result.rowcount
    return migrated


def get_by_hash(content_hash: str) -> dict[str, Any] | None:
    with connect() as connection:
        return connection.execute(
            "SELECT * FROM rfp_documents WHERE sha256 = %s", (content_hash,)
        ).fetchone()


def insert_document(record: dict[str, Any]) -> dict[str, Any]:
    with connect() as connection:
        inserted = connection.execute(
            """INSERT INTO rfp_documents
               (id, original_name, extension, size_bytes, sha256, uploaded_at,
                storage_key, extracted_text, sections)
               VALUES (%(id)s, %(original_name)s, %(extension)s, %(size_bytes)s,
                       %(sha256)s, %(uploaded_at)s, %(storage_key)s, %(extracted_text)s,
                       %(sections)s::jsonb)
               ON CONFLICT (sha256) DO NOTHING
               RETURNING id""",
            {**record, "sections": json.dumps(record["sections"], ensure_ascii=False)},
        ).fetchone()
        return {"id": inserted["id"], "created": True} if inserted else {
            "id": connection.execute(
                "SELECT id FROM rfp_documents WHERE sha256 = %s", (record["sha256"],)
            ).fetchone()["id"],
            "created": False,
        }


def list_documents() -> list[dict[str, Any]]:
    with connect() as connection:
        return connection.execute(
            """SELECT id, original_name, extension, size_bytes, uploaded_at
               FROM rfp_documents ORDER BY uploaded_at DESC"""
        ).fetchall()


def get_document(document_id: str) -> dict[str, Any] | None:
    with connect() as connection:
        return connection.execute(
            "SELECT * FROM rfp_documents WHERE id = %s", (document_id,)
        ).fetchone()


def migrate_requirement_rows_to_bundles(connection: psycopg.Connection) -> None:
    """Move legacy per-requirement rows into one JSONB bundle per RFP, then remove the old table."""
    legacy_exists = connection.execute(
        "SELECT to_regclass('public.rfp_requirements') AS table_name"
    ).fetchone()["table_name"]
    if not legacy_exists:
        return

    rfp_ids = connection.execute(
        "SELECT DISTINCT rfp_id FROM rfp_requirements ORDER BY rfp_id"
    ).fetchall()
    for row in rfp_ids:
        rfp_id = row["rfp_id"]
        candidates = connection.execute(
            """SELECT id, requirement_id, source_requirement_id, record_kind,
                      requirement_type, module, priority, requirement_text, source_quote,
                      source_reference, confidence, review_status
               FROM rfp_requirements WHERE rfp_id = %s ORDER BY sequence_number""",
            (rfp_id,),
        ).fetchall()
        extraction_model = connection.execute(
            "SELECT extraction_model FROM rfp_requirements WHERE rfp_id = %s "
            "ORDER BY sequence_number LIMIT 1",
            (rfp_id,),
        ).fetchone()["extraction_model"]
        connection.execute(
            """INSERT INTO rfp_requirement_extractions
               (id, rfp_id, extraction_model, requirements)
               VALUES (%s, %s, %s, %s::jsonb)
               ON CONFLICT (rfp_id) DO NOTHING""",
            (uuid_hex(), rfp_id, extraction_model, json.dumps(candidates, ensure_ascii=False)),
        )
    connection.execute("DROP TABLE rfp_requirements")


def uuid_hex() -> str:
    import uuid
    return uuid.uuid4().hex


def list_requirements(rfp_id: str) -> list[dict[str, Any]]:
    with connect() as connection:
        bundle = connection.execute(
            "SELECT rfp_id, extraction_model, requirements FROM rfp_requirement_extractions WHERE rfp_id = %s",
            (rfp_id,),
        ).fetchone()
        if not bundle:
            return []
        return [
            {
                "review_status": "pending_review",
                **item,
                "rfp_id": bundle["rfp_id"],
                "extraction_model": bundle["extraction_model"],
            }
            for item in bundle["requirements"]
        ]


def insert_requirements(
    rfp_id: str,
    model: str,
    candidates: list[dict[str, Any]],
    *,
    redaction_map: dict[str, str] | None = None,
    unverified_passages: list[str] | None = None,
    keep_terms: list[str] | None = None,
) -> int:
    with connect() as connection:
        connection.execute(
            """INSERT INTO rfp_requirement_extractions
                   (id, rfp_id, extraction_model, requirements, redaction_map, unverified_passages, keep_terms)
               VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb)
               ON CONFLICT (rfp_id) DO UPDATE SET extraction_model = EXCLUDED.extraction_model,
                   requirements = EXCLUDED.requirements, redaction_map = EXCLUDED.redaction_map,
                   unverified_passages = EXCLUDED.unverified_passages, keep_terms = EXCLUDED.keep_terms,
                   updated_at = NOW()""",
            (
                uuid_hex(), rfp_id, model, json.dumps(candidates, ensure_ascii=False),
                json.dumps(redaction_map or {}, ensure_ascii=False),
                json.dumps(unverified_passages or [], ensure_ascii=False),
                json.dumps(keep_terms or [], ensure_ascii=False),
            ),
        )
    return len(candidates)


def knowledge_base_texts() -> list[str]:
    """All indexed Odoo documentation chunk text, or [] when the knowledge base is not loaded."""
    try:
        with connect() as connection:
            rows = connection.execute("SELECT content FROM odoo_doc_chunks").fetchall()
    except psycopg.errors.UndefinedTable:
        return []
    return [row["content"] for row in rows]


def get_extraction_metadata(rfp_id: str) -> dict[str, Any]:
    """Local-only extraction details: the redaction map and unverifiable model output."""
    with connect() as connection:
        row = connection.execute(
            "SELECT redaction_map, unverified_passages, keep_terms FROM rfp_requirement_extractions "
            "WHERE rfp_id = %s",
            (rfp_id,),
        ).fetchone()
    return dict(row) if row else {"redaction_map": {}, "unverified_passages": [], "keep_terms": []}


def add_requirement(rfp_id: str, record: dict[str, Any]) -> dict[str, Any]:
    """Append a consultant-entered item with the next free REQ number."""
    with connect() as connection:
        bundle = connection.execute(
            "SELECT requirements FROM rfp_requirement_extractions WHERE rfp_id = %s FOR UPDATE",
            (rfp_id,),
        ).fetchone()
        requirements = bundle["requirements"] if bundle else []
        numbers = [
            int(str(item["requirement_id"]).split("-")[-1])
            for item in requirements
            if str(item.get("requirement_id", "")).split("-")[-1].isdigit()
        ]
        record = {**record, "requirement_id": f"REQ-{max(numbers, default=0) + 1:03d}"}
        requirements.append(record)
        connection.execute(
            """INSERT INTO rfp_requirement_extractions (id, rfp_id, extraction_model, requirements)
               VALUES (%s, %s, 'manual', %s::jsonb)
               ON CONFLICT (rfp_id) DO UPDATE SET requirements = EXCLUDED.requirements, updated_at = NOW()""",
            (uuid_hex(), rfp_id, json.dumps(requirements, ensure_ascii=False)),
        )
    return record


def save_comparison_items(rfp_id: str, items: list[dict[str, Any]]) -> int:
    with connect() as connection:
        connection.execute("DELETE FROM rfp_comparison_items WHERE rfp_id = %s", (rfp_id,))
        for item in items:
            connection.execute(
                "INSERT INTO rfp_comparison_items (id, rfp_id, source_requirement_id, item) VALUES (%s,%s,%s,%s::jsonb)",
                (item["id"], rfp_id, item["source_requirement_id"], json.dumps(item, ensure_ascii=False)),
            )
    return len(items)


def list_comparison_items(rfp_id: str) -> list[dict[str, Any]]:
    with connect() as connection:
        # Items are saved in one transaction, so created_at ties; order by requirement ID instead.
        rows = connection.execute(
            "SELECT item FROM rfp_comparison_items WHERE rfp_id = %s "
            "ORDER BY created_at, item->>'requirement_id', id",
            (rfp_id,),
        ).fetchall()
    return [row["item"] for row in rows]


def save_comparison_results(rfp_id: str, results: list[dict[str, Any]]) -> int:
    with connect() as connection:
        for item in results:
            connection.execute(
                "UPDATE rfp_comparison_items SET item = %s::jsonb WHERE rfp_id = %s AND id = %s",
                (json.dumps(item, ensure_ascii=False), rfp_id, item["id"]),
            )
    return len(results)


def save_requirement_reviews(rfp_id: str, updates: list[dict[str, Any]]) -> int:
    with connect() as connection:
        bundle = connection.execute(
            "SELECT requirements FROM rfp_requirement_extractions WHERE rfp_id = %s FOR UPDATE",
            (rfp_id,),
        ).fetchone()
        if not bundle:
            if updates:
                raise ValueError("No extracted requirement bundle exists for this RFP.")
            return 0

        update_by_id = {item["id"]: item for item in updates}
        requirements = bundle["requirements"]
        matched: set[str] = set()
        for candidate in requirements:
            update = update_by_id.get(candidate["id"])
            if update is None:
                continue
            candidate.update(
                requirement_text=update["requirement_text"],
                record_kind=update["record_kind"],
                requirement_type=update.get("requirement_type"),
                module=update.get("module"),
                priority=update.get("priority"),
                derived_requirement=update.get("derived_requirement"),
                review_status=update["review_status"],
            )
            matched.add(update["id"])
        if matched != set(update_by_id):
            raise ValueError("One or more requirement rows do not belong to this RFP.")
        connection.execute(
            "UPDATE rfp_requirement_extractions SET requirements = %s::jsonb, updated_at = NOW() WHERE rfp_id = %s",
            (json.dumps(requirements, ensure_ascii=False), rfp_id),
        )
    return len(matched)
