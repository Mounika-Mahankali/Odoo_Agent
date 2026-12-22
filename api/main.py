"""FastAPI service for validated RFP uploads and extraction persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from api import extraction, requirements_extraction, storage


MAX_FILE_MB = int(os.environ.get("RFP_MAX_UPLOAD_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.initialize_database()
    storage.migrate_legacy_sqlite()
    storage.normalize_upload_filenames()
    yield


app = FastAPI(title="Odoo Pre-Sales RFP API", version="0.2.0", lifespan=lifespan)


class RequirementReviewUpdate(BaseModel):
    id: str
    requirement_text: str = Field(min_length=1, max_length=20_000)
    record_kind: str = Field(min_length=1, max_length=120)
    requirement_type: str | None = Field(default=None, max_length=120)
    module: str | None = Field(default=None, max_length=120)
    priority: str | None = Field(default=None, max_length=120)
    review_status: Literal["pending_review", "approved", "rejected"]


class RequirementExtractionRequest(BaseModel):
    approved_text: str = Field(min_length=1, max_length=2_000_000)
    replace_existing: bool = False


class ComparisonItem(BaseModel):
    source_requirement_id: str
    comparison_text: str
    comparison_kind: str
    module: str | None = None


class ComparisonBatch(BaseModel):
    items: list[ComparisonItem]


@app.get("/health")
def health() -> dict[str, str | bool]:
    try:
        with storage.connect() as connection:
            connection.execute("SELECT 1")
        return {
            "status": "healthy",
            "database": "connected",
            "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
        }
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="PostgreSQL is unavailable") from error


@app.post("/api/rfps", status_code=201)
async def upload_rfp(file: UploadFile = File(...)) -> dict[str, object]:
    extension = Path(file.filename or "").suffix.lower().lstrip(".")
    if extension not in {"pdf", "docx"}:
        raise HTTPException(status_code=415, detail="Choose a PDF or DOCX document.")

    file_bytes = await file.read(MAX_FILE_BYTES + 1)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="This file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"This file exceeds the {MAX_FILE_MB} MB upload limit.",
        )

    try:
        extraction.validate_signature(file_bytes, extension)
        sections = (
            extraction.extract_pdf(file_bytes)
            if extension == "pdf"
            else extraction.extract_docx(file_bytes)
        )
    except Exception as error:
        # Parser libraries raise different exceptions for damaged, encrypted, and invalid files.
        raise HTTPException(status_code=422, detail=str(error) or "The document could not be read.") from error

    extracted_text = "\n\n".join(
        f"{section['reference']}\n{section['text']}" for section in sections
    )
    if not extracted_text.strip():
        raise HTTPException(status_code=422, detail="No readable text was found in this document.")

    content_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = storage.get_by_hash(content_hash)
    if existing:
        existing_path = (storage.DATA_DIR / existing["storage_key"]).resolve()
        if existing_path.parent != storage.UPLOAD_DIR.resolve():
            raise HTTPException(status_code=500, detail="The stored RFP file path is invalid.")
        restored_original = not existing_path.is_file()
        if restored_original:
            temporary_path = existing_path.with_suffix(existing_path.suffix + ".tmp")
            temporary_path.write_bytes(file_bytes)
            os.replace(temporary_path, existing_path)
        return {
            "id": existing["id"],
            "created": False,
            "restored_original": restored_original,
            "original_name": existing["original_name"],
        }

    document_id = uuid.uuid4().hex
    storage_key = storage.visible_storage_key(
        document_id, Path(file.filename or f"rfp.{extension}").name, extension
    )
    original_path = storage.DATA_DIR / storage_key
    temporary_path = original_path.with_suffix(original_path.suffix + ".tmp")
    temporary_path.write_bytes(file_bytes)
    os.replace(temporary_path, original_path)

    try:
        result = storage.insert_document(
            {
                "id": document_id,
                "original_name": Path(file.filename or f"rfp.{extension}").name,
                "extension": extension,
                "size_bytes": len(file_bytes),
                "sha256": content_hash,
                "uploaded_at": datetime.now(timezone.utc),
                "storage_key": storage_key,
                "extracted_text": extracted_text,
                "sections": sections,
            }
        )
    except Exception:
        original_path.unlink(missing_ok=True)
        raise

    if not result["created"]:
        original_path.unlink(missing_ok=True)
        existing = storage.get_document(str(result["id"]))
        return {"id": result["id"], "created": False, "original_name": existing["original_name"]}

    return {
        "id": result["id"],
        "created": True,
        "restored_original": False,
        "original_name": Path(file.filename or "rfp").name,
    }


@app.get("/api/rfps")
def list_rfps() -> list[dict[str, object]]:
    return storage.list_documents()


@app.get("/api/rfps/{document_id}")
def read_rfp(document_id: str) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    return {
        "id": record["id"],
        "original_name": record["original_name"],
        "extension": record["extension"],
        "uploaded_at": record["uploaded_at"],
        "extracted_text": record["extracted_text"],
        "sections": record["sections"],
    }


@app.get("/api/rfps/{document_id}/requirements")
def read_requirements(document_id: str) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    return {"items": storage.list_requirements(document_id)}


@app.get("/api/rfps/{document_id}/comparison-items")
def get_comparison_items(document_id: str) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    return {"items": storage.list_comparison_items(document_id)}


@app.post("/api/rfps/{document_id}/comparison-items/prepare")
def prepare_comparison_items(document_id: str) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    passages = [item for item in storage.list_requirements(document_id) if item.get("review_status") != "rejected"]
    if not passages:
        raise HTTPException(status_code=422, detail="No source passages are available.")
    # Reuse existing model output. Preparing the comparison layer is a local
    # projection and must not spend another provider request or alter source text.
    output = [
        {
            "id": uuid.uuid4().hex,
            "source_requirement_id": item["requirement_id"],
            "comparison_text": item["requirement_text"],
            "comparison_kind": item.get("record_kind") or "unspecified",
            "module": item.get("module"),
            "source_reference": item.get("source_reference", "Document"),
            "source_context": item.get("source_context", ""),
            "source_review_status": item.get("review_status", "pending_review"),
            "comparison_status": "awaiting_knowledge_base",
            "fit_status": None,
            "odoo_evidence": [],
        }
        for item in passages
    ]
    storage.save_comparison_items(document_id, output)
    return {"items": output, "count": len(output)}


@app.get("/api/rfps/{document_id}/requirements/redacted-preview")
def redacted_requirements_preview(document_id: str) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    try:
        redacted_text, blocks = requirements_extraction.redact_sections(record["sections"])
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Local redaction is unavailable: {error}") from error
    return {"redacted_text": redacted_text, "source_blocks": len(blocks)}


@app.get("/api/rfps/{document_id}/requirements/source-check")
def check_requirement_sources(document_id: str) -> dict[str, object]:
    """Verify saved passage wording against the same local redaction of source sections."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    try:
        _preview, source_blocks = requirements_extraction.redact_sections(record["sections"])
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Local redaction is unavailable: {error}") from error
    by_index = {int(block["source_index"]): block for block in source_blocks}
    results = []
    for item in storage.list_requirements(document_id):
        index = item.get("source_index")
        block = by_index.get(int(index)) if index is not None else None
        if block is None:
            block = next((candidate for candidate in source_blocks if candidate["reference"] == item.get("source_reference")), None)
        source = requirements_extraction._comparison_text(block["text"]) if block else ""
        passage = requirements_extraction._comparison_text(item["requirement_text"])
        results.append({"requirement_id": item["requirement_id"], "source_reference": item.get("source_reference", "Document"), "matched": bool(passage and passage in source)})
    return {"total": len(results), "matched": sum(row["matched"] for row in results), "unmatched": [row for row in results if not row["matched"]]}


@app.post("/api/rfps/{document_id}/requirements/extract")
def extract_requirements(
    document_id: str, request: RequirementExtractionRequest
) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")

    # Avoid accidental duplicate API calls or overwriting a consultant's review.
    existing = storage.list_requirements(document_id)
    if existing and not request.replace_existing:
        return {"created": False, "items": existing}

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Groq is not configured. Add GROQ_API_KEY to the local .env file and recreate the API container.",
        )

    try:
        _redacted_text, canonical_blocks = requirements_extraction.redact_sections(record["sections"])
        redacted_blocks = requirements_extraction.parse_approved_preview(
            request.approved_text, canonical_blocks
        )
        candidates, unverified_count = requirements_extraction.extract_requirement_candidates(
            redacted_blocks,
            api_key=api_key,
            model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        provider_code = getattr(error, "code", None)
        # Log provider diagnostics only; never log request headers, the API key, or RFP content.
        logger.warning("Groq extraction request failed: status=%s code=%s", status, provider_code)
        if status in {401, 403}:
            detail = "Groq rejected the API key. Check GROQ_API_KEY in .env and recreate the API container."
        elif status == 404:
            detail = "Groq did not recognize this model. Check GROQ_MODEL in .env."
        elif status == 429:
            detail = "Groq rate limit or free-tier quota reached. Wait for the limit to reset, then retry."
        elif status in {400, 413}:
            detail = "Groq rejected the request. The RFP may exceed its current token limit or the model may not accept the output schema."
        else:
            detail = f"Groq request failed (HTTP {status or 'unknown'}). Check Groq service status and API configuration."
        raise HTTPException(status_code=502, detail=detail) from error
    except OSError as error:
        raise HTTPException(status_code=503, detail="The local redaction model is unavailable.") from error

    if not candidates:
        if unverified_count:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Groq returned {unverified_count} candidate(s), but none could be verified against "
                    "the RFP wording. Check the redacted preview and try again."
                ),
            )
        raise HTTPException(status_code=422, detail="No requirement candidates were found in this RFP.")

    records = []
    for sequence, candidate in enumerate(candidates, start=1):
        records.append(
            {
                "id": uuid.uuid4().hex,
                "requirement_id": f"REQ-{sequence:03d}",
                "source_requirement_id": candidate.source_requirement_id,
                "record_kind": candidate.record_kind,
                "requirement_type": candidate.requirement_type,
                "module": candidate.module,
                "priority": candidate.priority,
                "requirement_text": candidate.requirement_text,
                "source_context": candidate.source_context,
                "source_reference": candidate.source_reference,
                "source_index": candidate.source_index,
                "review_flags": candidate.review_flags,
                "review_status": "pending_review",
                "confidence": candidate.confidence,
            }
        )

    try:
        storage.insert_requirements(
            document_id, os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"), records
        )
    except psycopg.Error as error:
        raise HTTPException(status_code=500, detail="Could not save extracted requirement candidates.") from error
    return {
        "created": True,
        "items": storage.list_requirements(document_id),
        "unverified_count": unverified_count,
    }


@app.put("/api/rfps/{document_id}/requirements")
def review_requirements(
    document_id: str, updates: list[RequirementReviewUpdate]
) -> dict[str, int]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    try:
        saved = storage.save_requirement_reviews(
            document_id, [item.model_dump() for item in updates]
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {"updated": saved}


@app.get("/api/rfps/{document_id}/original")
def download_original(document_id: str) -> FileResponse:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    path = (storage.DATA_DIR / record["storage_key"]).resolve()
    if path.parent != storage.UPLOAD_DIR.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Original RFP file is unavailable.")
    media_type = (
        "application/pdf"
        if record["extension"] == "pdf"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return FileResponse(path, media_type=media_type, filename=record["original_name"])
