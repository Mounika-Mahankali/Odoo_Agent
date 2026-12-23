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
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from api import embeddings, extraction, requirements_extraction, storage


MAX_FILE_MB = int(os.environ.get("RFP_MAX_UPLOAD_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
logger = logging.getLogger(__name__)
ODOO_EVIDENCE_MIN_SCORE = float(os.environ.get("ODOO_EVIDENCE_MIN_SCORE", "0.35"))
if not 0.0 <= ODOO_EVIDENCE_MIN_SCORE <= 1.0:
    raise RuntimeError("ODOO_EVIDENCE_MIN_SCORE must be between 0 and 1.")
ODOO_SEMANTIC_CANDIDATE_LIMIT = int(os.environ.get("ODOO_SEMANTIC_CANDIDATE_LIMIT", "20"))
ODOO_KEYWORD_CANDIDATE_LIMIT = int(os.environ.get("ODOO_KEYWORD_CANDIDATE_LIMIT", "20"))
ODOO_EVIDENCE_RETURN_LIMIT = int(os.environ.get("ODOO_EVIDENCE_RETURN_LIMIT", "5"))
ODOO_RRF_K = int(os.environ.get("ODOO_RRF_K", "60"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.initialize_database()
    storage.migrate_legacy_sqlite()
    storage.normalize_upload_filenames()
    yield


app = FastAPI(title="Odoo Pre-Sales RFP API", version="0.2.0", lifespan=lifespan)

_vocabulary: requirements_extraction.Vocabulary | None = None


def reference_vocabulary() -> requirements_extraction.Vocabulary:
    """Ordinary vocabulary learned from the Odoo documentation, used to avoid redacting terms."""
    global _vocabulary
    if _vocabulary is None:
        texts = storage.knowledge_base_texts()
        vocabulary = requirements_extraction.build_vocabulary(texts)
        if not texts:
            # The knowledge base may be loaded later; do not cache an empty vocabulary.
            return vocabulary
        _vocabulary = vocabulary
    return _vocabulary


def redact_document(
    record: dict[str, object], keep_terms: list[str] | None = None
) -> requirements_extraction.RedactionResult:
    try:
        return requirements_extraction.redact_sections(
            record["sections"], reference_vocabulary(), keep_terms or []
        )
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Local redaction is unavailable: {error}") from error


class RequirementReviewUpdate(BaseModel):
    id: str
    requirement_text: str = Field(min_length=1, max_length=20_000)
    record_kind: str = Field(min_length=1, max_length=120)
    requirement_type: str | None = Field(default=None, max_length=120)
    module: str | None = Field(default=None, max_length=300)
    priority: str | None = Field(default=None, max_length=120)
    derived_requirement: str | None = Field(default=None, max_length=4_000)
    review_status: Literal["pending_review", "approved", "rejected"]


RecordKind = Literal[tuple(requirements_extraction.RECORD_KINDS)]  # type: ignore[valid-type]
RequirementType = Literal[requirements_extraction.REQUIREMENT_TYPES]  # type: ignore[valid-type]


class ManualRequirement(BaseModel):
    requirement_text: str = Field(min_length=1, max_length=20_000)
    record_kind: RecordKind
    requirement_type: RequirementType | None = None
    module: str | None = Field(default=None, max_length=300)
    derived_requirement: str | None = Field(default=None, max_length=4_000)
    source_reference: str = Field(default="Added by consultant", max_length=300)


class RequirementExtractionRequest(BaseModel):
    approved_text: str = Field(min_length=1, max_length=2_000_000)
    replace_existing: bool = False
    # Terms the consultant chose not to mask for this RFP; must match the preview that was approved.
    keep_terms: list[str] = Field(default_factory=list, max_length=500)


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
    items = storage.list_requirements(document_id)
    metadata = storage.get_extraction_metadata(document_id)
    replacements = metadata.get("redaction_map") or {}
    for item in items:
        # Names restored for local display only; requirement_text stays redacted for LLM steps.
        item["local_text"] = requirements_extraction.restore_redactions(item["requirement_text"], replacements)
    kind_counts: dict[str, int] = {}
    for item in items:
        kind = item.get("record_kind") or "unclassified"
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    return {
        "items": items,
        "kind_counts": kind_counts,
        "unverified_passages": metadata.get("unverified_passages") or [],
        "record_kinds": requirements_extraction.RECORD_KINDS,
        "review_only_kinds": list(requirements_extraction.REVIEW_ONLY_KINDS),
        "requirement_types": list(requirements_extraction.REQUIREMENT_TYPES),
        "comparable_kinds": sorted(requirements_extraction.COMPARABLE_KINDS),
    }


@app.post("/api/rfps/{document_id}/requirements/manual", status_code=201)
def add_manual_requirement(document_id: str, request: ManualRequirement) -> dict[str, object]:
    """Let a consultant add an item the extraction missed; it is approved by its author."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if request.record_kind == "pain_point" and not (request.derived_requirement or "").strip():
        raise HTTPException(status_code=422, detail="A pain point needs a derived requirement.")
    record = storage.add_requirement(document_id, {
        "id": uuid.uuid4().hex,
        "source_requirement_id": None,
        "record_kind": request.record_kind,
        "requirement_type": request.requirement_type,
        "module": request.module,
        "priority": None,
        "derived_requirement": request.derived_requirement if request.record_kind == "pain_point" else None,
        "requirement_text": request.requirement_text,
        "source_context": "",
        "source_reference": request.source_reference,
        "source_index": None,
        "review_flags": ["added manually"],
        "review_status": "approved",
        "confidence": 1.0,
    })
    return record


@app.get("/api/rfps/{document_id}/comparison-items")
def get_comparison_items(document_id: str) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    return {"items": storage.list_comparison_items(document_id)}


@app.post("/api/rfps/{document_id}/comparison-items/prepare")
def prepare_comparison_items(document_id: str) -> dict[str, object]:
    """Copy approved requirements and pain points into the Odoo comparison layer (approval gate)."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    requirements = storage.list_requirements(document_id)
    comparable = [
        item for item in requirements
        if item.get("record_kind") in requirements_extraction.COMPARABLE_KINDS
    ]
    approved = [item for item in comparable if item.get("review_status") == "approved"]
    if not approved:
        raise HTTPException(
            status_code=422,
            detail="Approve at least one requirement or pain point before comparing with Odoo.",
        )
    missing_derived = [
        item["requirement_id"] for item in approved
        if item.get("record_kind") == "pain_point" and not (item.get("derived_requirement") or "").strip()
    ]
    if missing_derived:
        raise HTTPException(
            status_code=422,
            detail=f"Write a derived requirement for these approved pain points first: {', '.join(missing_derived)}.",
        )
    # Local projection only: no provider request, and the source wording is unchanged.
    # The comparison item reuses the requirement's internal ID so it stays linked across re-runs.
    output = [
        {
            "id": item["id"],
            "requirement_id": item["requirement_id"],
            "source_requirement_id": item["requirement_id"],
            "comparison_text": (
                item["derived_requirement"] if item.get("record_kind") == "pain_point" else item["requirement_text"]
            ),
            "source_text": item["requirement_text"],
            "comparison_kind": item["record_kind"],
            "requirement_type": item.get("requirement_type"),
            "module": item.get("module"),
            "source_reference": item.get("source_reference", "Document"),
            "source_context": item.get("source_context", ""),
            "comparison_status": "awaiting_knowledge_base",
            "fit_status": None,
            "odoo_evidence": [],
        }
        for item in approved
    ]
    storage.save_comparison_items(document_id, output)
    return {
        "items": output,
        "count": len(output),
        "awaiting_approval": sum(item.get("review_status", "pending_review") == "pending_review" for item in comparable),
    }


@app.post("/api/rfps/{document_id}/comparison-items/search-odoo")
def search_odoo_evidence(document_id: str) -> dict[str, object]:
    """Fuse semantic and keyword Odoo evidence rankings; this is not an AI fit verdict."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    items = storage.list_comparison_items(document_id)
    if not items:
        raise HTTPException(status_code=422, detail="Prepare comparison items first.")
    with storage.connect() as connection:
        indexed = connection.execute(
            "SELECT count(*) AS n FROM odoo_doc_chunks WHERE embedding_model = %s",
            (embeddings.MODEL_ID,),
        ).fetchone()["n"]
    if not indexed:
        raise HTTPException(status_code=409, detail=f"Odoo documentation embeddings for {embeddings.MODEL_ID} are not prepared yet. Run `docker compose exec api python -m api.odoo_docs_embed` after setting its API key.")

    try:
        query_vectors = embeddings.embed_texts(
            [item["comparison_text"] for item in items], input_type="search_query"
        )
    except embeddings.EmbeddingConfigurationError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except embeddings.EmbeddingProviderError as error:
        logger.warning("Hosted embedding request failed: %s", error)
        raise HTTPException(status_code=502, detail=str(error)) from error

    results = []
    try:
        with storage.connect() as connection:
            for item, query_vector in zip(items, query_vectors):
                rows = connection.execute(
                    """WITH query_input AS (
                           SELECT %s::vector AS query_vector,
                                  query_terms,
                                  (SELECT to_tsquery('simple', string_agg(quote_literal(term), ' | '))
                                   FROM unnest(query_terms) AS lexemes(term)) AS keyword_query
                           FROM (SELECT tsvector_to_array(to_tsvector('english', %s)) AS query_terms) terms
                       ), semantic_hits AS (
                           SELECT c.chunk_id,
                                  row_number() OVER (ORDER BY c.embedding <=> q.query_vector) AS semantic_rank,
                                  1 - (c.embedding <=> q.query_vector) AS semantic_score
                           FROM odoo_doc_chunks c CROSS JOIN query_input q
                           WHERE c.embedding_model = %s
                           ORDER BY c.embedding <=> q.query_vector
                           LIMIT %s
                       ), keyword_hits AS (
                           SELECT c.chunk_id, matched.matching_terms,
                                  matched.matching_terms::float / cardinality(q.query_terms) AS keyword_overlap,
                                  row_number() OVER (
                                      ORDER BY matched.matching_terms DESC,
                                               ts_rank_cd(c.search_vector, q.keyword_query) DESC, c.chunk_id
                                  ) AS keyword_rank,
                                  ts_rank_cd(c.search_vector, q.keyword_query) AS keyword_score
                           FROM odoo_doc_chunks c CROSS JOIN query_input q
                           CROSS JOIN LATERAL (
                               SELECT cardinality(ARRAY(
                                   SELECT term FROM unnest(q.query_terms) AS query_lexemes(term)
                                   INTERSECT
                                   SELECT term FROM unnest(tsvector_to_array(c.search_vector)) AS chunk_lexemes(term)
                               )) AS matching_terms
                           ) matched
                           WHERE q.keyword_query IS NOT NULL
                             AND c.search_vector @@ q.keyword_query
                             AND cardinality(q.query_terms) > 0
                             AND matched.matching_terms >= CASE
                                   WHEN cardinality(q.query_terms) <= 2 THEN 1
                                   ELSE 2
                                 END
                           ORDER BY matched.matching_terms DESC,
                                    ts_rank_cd(c.search_vector, q.keyword_query) DESC, c.chunk_id
                           LIMIT %s
                       ), semantic_best AS (
                           SELECT max(semantic_score) AS best_semantic_score FROM semantic_hits
                       )
                       SELECT c.chunk_id, p.title, p.source_url, c.heading_path, c.content,
                              s.semantic_rank, s.semantic_score,
                              k.keyword_rank, k.keyword_score, k.matching_terms, k.keyword_overlap,
                              sb.best_semantic_score,
                              COALESCE(1.0 / (%s + s.semantic_rank), 0.0)
                                + COALESCE(1.0 / (%s + k.keyword_rank), 0.0) AS rrf_score
                       FROM odoo_doc_chunks c
                       JOIN odoo_doc_pages p USING(page_id)
                       CROSS JOIN semantic_best sb
                       LEFT JOIN semantic_hits s USING(chunk_id)
                       LEFT JOIN keyword_hits k USING(chunk_id)
                       WHERE s.chunk_id IS NOT NULL OR k.chunk_id IS NOT NULL
                       ORDER BY rrf_score DESC, COALESCE(s.semantic_score, 0.0) DESC
                       LIMIT %s""",
                    (embeddings.vector_literal(query_vector), item["comparison_text"],
                     embeddings.MODEL_ID, ODOO_SEMANTIC_CANDIDATE_LIMIT,
                     ODOO_KEYWORD_CANDIDATE_LIMIT, ODOO_RRF_K, ODOO_RRF_K,
                     ODOO_EVIDENCE_RETURN_LIMIT),
                ).fetchall()
                evidence = [{
                    "chunk_id": row["chunk_id"],
                    "title": row["title"],
                    "source_url": row["source_url"],
                    "heading_path": row["heading_path"],
                    "excerpt": row["content"],
                    "semantic_rank": int(row["semantic_rank"]) if row["semantic_rank"] is not None else None,
                    "semantic_score": float(row["semantic_score"]) if row["semantic_score"] is not None else None,
                    "keyword_rank": int(row["keyword_rank"]) if row["keyword_rank"] is not None else None,
                    "keyword_score": float(row["keyword_score"]) if row["keyword_score"] is not None else None,
                    "keyword_matching_terms": int(row["matching_terms"]) if row["matching_terms"] is not None else None,
                    "keyword_overlap": float(row["keyword_overlap"]) if row["keyword_overlap"] is not None else None,
                    "rrf_score": float(row["rrf_score"]),
                } for row in rows]
                item["odoo_evidence"] = evidence
                best_score = float(rows[0]["best_semantic_score"]) if rows and rows[0]["best_semantic_score"] is not None else None
                top_fused_semantic_score = evidence[0]["semantic_score"] if evidence else None
                item["best_semantic_score"] = best_score
                item["top_fused_semantic_score"] = top_fused_semantic_score
                item["comparison_status"] = (
                    "retrieval_candidate"
                    if top_fused_semantic_score is not None and top_fused_semantic_score >= ODOO_EVIDENCE_MIN_SCORE
                    else "weak_retrieval_similarity" if top_fused_semantic_score is not None
                    else "keyword_only_match" if evidence
                    else "no_retrieved_match"
                )
                # Retrieval finds related documentation; a future comparison step assesses fit.
                item["fit_status"] = None
                results.append(item)
    except psycopg.Error as error:
        raise HTTPException(status_code=503, detail="Odoo documentation search index is unavailable. Run the documentation ingest step.") from error
    storage.save_comparison_results(document_id, results)
    candidate_count = sum(item["comparison_status"] == "retrieval_candidate" for item in results)
    return {
        "items": results,
        "count": len(results),
        "retrieval_candidate_count": candidate_count,
        "weak_retrieval_count": sum(item["comparison_status"] == "weak_retrieval_similarity" for item in results),
        "keyword_only_count": sum(item["comparison_status"] == "keyword_only_match" for item in results),
        "no_retrieved_match_count": sum(item["comparison_status"] == "no_retrieved_match" for item in results),
        "similarity_threshold": ODOO_EVIDENCE_MIN_SCORE,
        "status_basis": "top_fused_passage_semantic_score",
    }


@app.get("/api/rfps/{document_id}/requirements/redacted-preview")
def redacted_requirements_preview(
    document_id: str, keep: list[str] = Query(default_factory=list)
) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    redaction = redact_document(record, keep)
    return {
        "redacted_text": redaction.text,
        "source_blocks": len(redaction.blocks),
        # Shown only in the local UI so the consultant can check what is masked and what is kept.
        "redactions": [
            {"placeholder": placeholder, "original": original}
            for placeholder, original in redaction.replacements.items()
        ],
        "kept_terms": redaction.kept_terms,
    }


@app.get("/api/rfps/{document_id}/requirements/source-check")
def check_requirement_sources(document_id: str) -> dict[str, object]:
    """Verify saved passage wording against the same local redaction of source sections."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    keep_terms = storage.get_extraction_metadata(document_id).get("keep_terms") or []
    source_blocks = redact_document(record, keep_terms).blocks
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

    redaction = redact_document(record, request.keep_terms)
    try:
        redacted_blocks = requirements_extraction.parse_approved_preview(
            request.approved_text, redaction.blocks
        )
        candidates, unverified = requirements_extraction.extract_requirement_candidates(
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
        if unverified:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Groq returned {len(unverified)} candidate(s), but none could be verified against "
                    "the RFP wording. Check the redacted preview and try again."
                ),
            )
        raise HTTPException(status_code=422, detail="No requirement candidates were found in this RFP.")

    # Candidates arrive in document order, so REQ numbers follow the RFP's own reading order.
    records = [
        {
            "id": uuid.uuid4().hex,
            "requirement_id": f"REQ-{sequence:03d}",
            "source_requirement_id": candidate.source_requirement_id,
            "record_kind": candidate.record_kind,
            "requirement_type": candidate.requirement_type,
            "module": candidate.module,
            "priority": candidate.priority,
            "derived_requirement": candidate.derived_requirement,
            "requirement_text": candidate.requirement_text,
            "source_context": candidate.source_context,
            "source_reference": candidate.source_reference,
            "source_index": candidate.source_index,
            "review_flags": candidate.review_flags,
            "review_status": "pending_review",
            "confidence": candidate.confidence,
        }
        for sequence, candidate in enumerate(candidates, start=1)
    ]

    try:
        storage.insert_requirements(
            document_id,
            os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            records,
            redaction_map=redaction.replacements,
            unverified_passages=unverified,
            keep_terms=request.keep_terms,
        )
    except psycopg.Error as error:
        raise HTTPException(status_code=500, detail="Could not save extracted requirement candidates.") from error
    return {
        "created": True,
        "items": storage.list_requirements(document_id),
        "unverified_count": len(unverified),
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
