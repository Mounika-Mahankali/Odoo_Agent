"""FastAPI service for validated RFP uploads and extraction persistence."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import psycopg
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from openai import OpenAIError
from pydantic import BaseModel, Field

from api import (
    effort_estimate, embeddings, extraction, llm, odoo_catalog, odoo_classify, odoo_search, page_layout, pdf_template,
    proposal,
    requirements_extraction, storage, transcript_intake, workshop_analysis, workshop_answers, workshop_outputs,
    workshop_review, workshop_rounds,
)


MAX_FILE_MB = int(os.environ.get("RFP_MAX_UPLOAD_MB", "100"))
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    storage.initialize_database()
    storage.migrate_legacy_sqlite()
    storage.normalize_upload_filenames()
    odoo_catalog.ensure_page_metadata()
    _seed_library()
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
            "groq_configured": bool(llm.api_key()),
            "llm_provider": llm.provider_label(),
            "llm_key_name": llm.key_name(),
            "llm_model": llm.model_name(),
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
    items = storage.list_comparison_items(document_id)
    for item in items:
        if item.get("classification"):
            # The evidence or wording changed after this verdict was made.
            item["classification_stale"] = (
                item["classification"].get("key") != odoo_classify.classification_key(item)
            )
        if item.get("estimate"):
            # The wording, approved fit, gaps or apps changed after this estimate was made.
            item["estimate_stale"] = item["estimate"].get("key") != effort_estimate.estimate_key(item)
    return {"items": items}


@app.post("/api/rfps/{document_id}/comparison-items/prepare")
def prepare_comparison_items(document_id: str) -> dict[str, object]:
    """Copy approved requirements and pain points into the Odoo comparison layer (approval gate)."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    return _prepare_comparison(document_id)


def _prepare_comparison(document_id: str) -> dict[str, object]:
    """Build the comparison items from the approved requirements. A requirement changed in a phase-2 workshop is
    compared with its workshop wording, and items carry the client's approved workshop answers."""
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
    # Items split out of one listing sentence ("invoicing", "payroll") are compared as that sentence with
    # the list replaced by the element, so the verb and purpose are not lost.
    statements = requirements_extraction.list_statements(requirements)
    output = [
        {
            "id": item["id"],
            "requirement_id": item["requirement_id"],
            "source_requirement_id": item["requirement_id"],
            "comparison_text": (
                (item.get("workshop_update") or {}).get("text")
                or (item["derived_requirement"] if item.get("record_kind") == "pain_point"
                    else statements.get(item["id"], item["requirement_text"]))
            ),
            "workshop_update": bool((item.get("workshop_update") or {}).get("text")),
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
    # Keep earlier rewrites, evidence, classifications and reviews for items whose wording has not
    # changed, so preparing again after approving more items does not repeat paid work.
    previous = {item["id"]: item for item in storage.list_comparison_items(document_id)}
    carried = ("odoo_evidence", "comparison_status", "fit_status")
    workshops = bool(storage.get_document(document_id).get("workshop_questions"))
    for index, item in enumerate(output):
        old = previous.get(item["id"])
        if old and odoo_search.rewrite_key(old) == odoo_search.rewrite_key(item):
            output[index] = {**item, **{key: value for key, value in old.items() if key not in item or key in carried}}
        elif old and workshops:
            # The workshop changed the wording: remember the fit and hours from before, for the comparison.
            output[index]["before_workshops"] = before_workshops(old)
    by_requirement = workshop_review.clarifications_by_requirement(
        _approved_workshop_answers(storage.get_document(document_id)))
    for item in output:
        item.pop("clarifications", None)
        if by_requirement.get(str(item["requirement_id"])):
            item["clarifications"] = by_requirement[str(item["requirement_id"])]
    storage.save_comparison_items(document_id, output)
    return {
        "items": output,
        "count": len(output),
        "awaiting_approval": sum(item.get("review_status", "pending_review") == "pending_review" for item in comparable),
    }


SEARCH_JOB = "odoo_search"
CLASSIFY_JOB = "odoo_classify"
ESTIMATE_JOB = "effort_estimate"
REVIEW_STATUSES = ("pending_review", "approved", "rejected")
FitCategory = Literal[tuple(odoo_classify.FIT_CATEGORIES)]  # type: ignore[valid-type]
ReviewStatus = Literal[REVIEW_STATUSES]  # type: ignore[valid-type]


class SearchSettings(BaseModel):
    countries: list[str] = Field(default_factory=list, max_length=50)


def _job_public(job: dict[str, object]) -> dict[str, object]:
    return {key: job[key] for key in ("id", "rfp_id", "kind", "status", "progress", "total", "message", "result",
                                      "created_at", "updated_at")}


def _client_countries(record: dict[str, object]) -> list[str]:
    """The consultant's saved countries, or ones detected from the RFP text (then saved)."""
    if record.get("client_countries") is not None:
        return list(record["client_countries"])
    detected = odoo_catalog.detect_countries(str(record["extracted_text"]), odoo_catalog.available_localizations())
    storage.set_client_countries(str(record["id"]), detected)
    return detected


def _index_status() -> dict[str, int]:
    with storage.connect() as connection:
        row = connection.execute(
            """SELECT count(*) AS total, count(*) FILTER (WHERE embedding_model = %s) AS embedded
               FROM odoo_doc_chunks""",
            (embeddings.MODEL_ID,),
        ).fetchone()
    return {"total_chunks": int(row["total"]), "embedded_chunks": int(row["embedded"])}


class ClassificationReview(BaseModel):
    id: str
    fit: FitCategory
    status: ReviewStatus
    note: str = Field(default="", max_length=4_000)
    # Odoo app identifiers the consultant chose (None: keep the classifier's).
    apps: list[str] | None = Field(default=None, max_length=20)


def _search_key(item: dict, countries: list[str]) -> str:
    return f"{odoo_search.rewrite_key(item)}|{','.join(sorted(countries))}"


WORKSHOP_REFRESH_JOB = "workshop_refresh"
JOB_NAMES = {SEARCH_JOB: "search", CLASSIFY_JOB: "classification", ESTIMATE_JOB: "estimate",
             WORKSHOP_REFRESH_JOB: "fit-gap update"}


def before_workshops(item: dict) -> dict:
    """The approved fit and hours of an item as they were before the workshops changed it. Set once: a later
    re-run keeps the first value, so the comparison is always with the phase-1 decision."""
    if "before_workshops" in item:
        return item["before_workshops"]
    fit = effort_estimate.item_fit(item)
    estimate_approved = (item.get("estimate_review") or {}).get("status") == "approved" and item.get("estimate")
    return {"fit": fit, "hours": round(effort_estimate.item_hours(item)[0], 1) if estimate_approved else None,
            "text": item.get("comparison_text", "")}


def _ensure_no_other_job(document_id: str, kind: str) -> None:
    """Search, classification and estimation all rewrite comparison items, so never run them together."""
    for other in (SEARCH_JOB, CLASSIFY_JOB, ESTIMATE_JOB, WORKSHOP_REFRESH_JOB):
        job = storage.latest_job(document_id, other) if other != kind else None
        if job and job["status"] in ("queued", "running"):
            raise HTTPException(status_code=409, detail=f"Wait for the running {JOB_NAMES[other]} job to finish.")


def _not_configured() -> str:
    return f"{llm.provider_label()} is not configured. Add {llm.key_name()} to .env."


def _job_error_message(error: Exception, activity: str = "searching") -> str:
    if isinstance(error, OpenAIError):
        status = getattr(error, "status_code", None)
        if status == 429:
            return (f"{llm.provider_label()} rate limit or quota reached while {activity}. Wait, then start it "
                    "again; finished items are kept.")
        if status in {401, 403}:
            return f"{llm.provider_label()} rejected the API key while {activity}. Check {llm.key_name()} in .env."
        if status == 404:
            return (f"{llm.provider_label()} did not recognise the model {llm.model_name()}. Check "
                    f"{llm.model_variable()} in .env.")
        return f"{llm.provider_label()} request failed while {activity} (HTTP {status or 'unknown'})."
    if isinstance(error, (odoo_search.RerankProviderError, odoo_search.SearchConfigurationError,
                          embeddings.EmbeddingConfigurationError, embeddings.EmbeddingProviderError)):
        return str(error)[:500]
    if isinstance(error, psycopg.Error):
        return f"Database error while {activity}. Check that the documentation index is loaded."
    return f"Failed unexpectedly while {activity}. Check the API logs."


def run_odoo_search_job(job_id: str, document_id: str, all_items: bool = False) -> None:
    """Background job: rewrite queries (cached per requirement wording), retrieve, rerank, save.

    Only items not yet searched with their current wording and countries are processed,
    unless `all_items` is set.
    """
    try:
        storage.update_job(job_id, status="running", message="Preparing searches")
        record = storage.get_document(document_id)
        countries = _client_countries(record)
        items = [
            item for item in storage.list_comparison_items(document_id)
            if all_items or item.get("search_key") != _search_key(item, countries)
        ]
        storage.update_job(job_id, total=len(items))
        notes: list[str] = []

        rewrites: dict[str, dict] = {}
        pending = []
        for item in items:
            cached = item.get("search_rewrite") or {}
            if cached.get("key") == odoo_search.rewrite_key(item):
                rewrites[item["id"]] = cached
            else:
                pending.append(item)
        reused = len(rewrites)
        api_key = llm.api_key()
        if pending and api_key:
            storage.update_job(job_id, message=f"Rewriting {len(pending)} requirement(s) into Odoo terminology")
            fresh = odoo_search.rewrite_queries(
                pending, odoo_catalog.app_catalog(),
                api_key=api_key, model=llm.model_name(),
            )
            for item in pending:
                if item["id"] in fresh:
                    rewrites[item["id"]] = {"key": odoo_search.rewrite_key(item), **fresh[item["id"]]}
        elif pending:
            notes.append(f"{llm.key_name()} is not set, so requirements were searched with their own wording only.")
        if not odoo_search.rerank_available():
            notes.append("Reranking is off (COHERE_API_KEY missing or ODOO_RERANK_PROVIDER=none).")

        done = 0

        def save_item(updated: dict) -> None:
            nonlocal done
            updated["search_rewrite"] = rewrites.get(updated["id"])
            updated["search_key"] = _search_key(updated, countries)
            updated["searched_at"] = datetime.now(timezone.utc).isoformat()
            storage.save_comparison_results(document_id, [updated])
            done += 1
            storage.update_job(job_id, progress=done, message=f"Searched {done} of {len(items)} item(s)")

        storage.update_job(job_id, message="Searching the Odoo documentation")
        results = odoo_search.search_items(
            items, odoo_search.SearchOptions(countries=countries), rewrites=rewrites, on_item=save_item
        )
        status_counts: dict[str, int] = {}
        for item in results:
            status_counts[item["comparison_status"]] = status_counts.get(item["comparison_status"], 0) + 1
        storage.update_job(
            job_id, status="succeeded", progress=len(results), message="Search finished",
            result={"status_counts": status_counts, "countries": countries,
                    "rewrites_reused": reused, "notes": notes},
        )
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Odoo documentation search job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error))


def _fallback_notes(models: list[str | None]) -> list[str]:
    """Say when a fallback model answered because the main model's daily allowance ran out."""
    primary = llm.model_name()
    counts: dict[str, int] = {}
    for model in models:
        if model and model != primary:
            counts[model] = counts.get(model, 0) + 1
    return [
        f"{count} item(s) were answered by {model} because the daily {llm.provider_label()} allowance for "
        f"{primary} ran out. "
        "Review them with extra care, or run again with \u201call\u201d ticked once the main model is available."
        for model, count in counts.items()
    ]


def run_classify_job(job_id: str, document_id: str, all_items: bool = False) -> None:
    """Background job: classify searched items whose wording or evidence changed since last time."""
    try:
        storage.update_job(job_id, status="running", message="Preparing classification")
        items = [
            item for item in storage.list_comparison_items(document_id)
            if item.get("search_key") and (
                all_items or (item.get("classification") or {}).get("key") != odoo_classify.classification_key(item)
            )
        ]
        storage.update_job(job_id, total=len(items), message=f"Classifying {len(items)} item(s)")
        workshops = bool(storage.get_document(document_id).get("workshop_questions"))
        done = 0

        def save_batch(batch: list[tuple[dict, dict]]) -> None:
            nonlocal done
            updated = []
            for item, classification in batch:
                classification["classified_at"] = datetime.now(timezone.utc).isoformat()
                # A new verdict needs a new consultant decision.
                updated.append({
                    **({"before_workshops": before_workshops(item)} if workshops else {}),
                    **item,
                    "classification": classification,
                    "classification_review": {"status": "pending_review", "fit": classification["fit"], "note": ""},
                    "fit_status": classification["fit"],
                })
            storage.save_comparison_results(document_id, updated)
            done += len(batch)
            storage.update_job(job_id, progress=done, message=f"Classified {done} of {len(items)} item(s)")

        results = odoo_classify.classify_items(
            items,
            api_key=llm.api_key(),
            model=llm.model_name(),
            version=odoo_catalog.docs_version(),
            valid_apps={str(entry["app"]) for entry in odoo_catalog.app_catalog()},
            on_batch=save_batch,
        )
        fit_counts: dict[str, int] = {}
        for _item, classification in results:
            fit_counts[classification["fit"]] = fit_counts.get(classification["fit"], 0) + 1
        storage.update_job(
            job_id, status="succeeded", progress=len(results), message="Classification finished",
            result={"fit_counts": fit_counts,
                    "downgraded": sum(1 for _i, c in results if c["model_fit"] != c["fit"]),
                    "notes": _fallback_notes([c.get("model") for _i, c in results])},
        )
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Classification job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "classifying"))


@app.post("/api/rfps/{document_id}/comparison-items/classify", status_code=202)
def classify_comparison_items(
    document_id: str, background_tasks: BackgroundTasks, all: bool = False
) -> dict[str, object]:
    """Start (or return the running) classification job. `all=true` redoes unchanged items too."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured())
    searched = [item for item in storage.list_comparison_items(document_id) if item.get("search_key")]
    if not searched:
        raise HTTPException(status_code=422, detail="Search the Odoo documentation first.")
    _ensure_no_other_job(document_id, CLASSIFY_JOB)
    job, created = storage.start_job(document_id, CLASSIFY_JOB, len(searched))
    if created:
        background_tasks.add_task(run_classify_job, str(job["id"]), document_id, all)
    return {**_job_public(job), "created": created}


@app.put("/api/rfps/{document_id}/comparison-items/review")
def review_classifications(document_id: str, reviews: list[ClassificationReview]) -> dict[str, int]:
    """Record the consultant's fit decision. The consultant's fit wins over the model's."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_other_job(document_id, "review")
    by_id = {item["id"]: item for item in storage.list_comparison_items(document_id)}
    unknown = [review.id for review in reviews if review.id not in by_id]
    if unknown:
        raise HTTPException(status_code=400, detail="One or more items do not belong to this RFP.")
    unclassified = [review.id for review in reviews if not by_id[review.id].get("classification")]
    if unclassified:
        raise HTTPException(status_code=422, detail="Classify these items before reviewing them.")
    known = set(_app_sections()) | set(_app_names()) | set(_app_options())
    updated = []
    for review in reviews:
        item = by_id[review.id]
        model_apps = list(item["classification"].get("apps") or [])
        apps = None
        if review.apps is not None:
            apps = list(dict.fromkeys(
                re.sub(r"[\s-]+", "_", app.strip().lower()) for app in review.apps if app.strip()))
            unknown_apps = [app for app in apps if known and app not in known and app not in model_apps]
            if unknown_apps:
                raise HTTPException(
                    status_code=422,
                    detail=f"{item.get('requirement_id') or 'A row'}: unknown Odoo app(s) {', '.join(unknown_apps)}. "
                           "Use the documentation's app identifiers, for example quality, maintenance, "
                           "field_service, accounting.")
            if apps == model_apps:
                apps = None
        item["classification_review"] = {
            "status": review.status,
            "fit": review.fit,
            "note": review.note.strip(),
            "overridden": review.fit != item["classification"]["fit"],
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
            **({"apps": apps} if apps is not None else {}),
        }
        item["fit_status"] = review.fit
        updated.append(item)
    storage.save_comparison_results(document_id, updated)
    # An estimate made for another fit (or before approval) no longer calibrates anything.
    storage.delete_effort_history([
        item["id"] for item in updated
        if item.get("estimate") and item["estimate"].get("key") != effort_estimate.estimate_key(item)
    ])
    return {"updated": len(updated)}


class EstimateReview(BaseModel):
    id: str
    status: ReviewStatus
    hours: float | None = Field(default=None, ge=0, le=100_000)
    note: str = Field(default="", max_length=4_000)


class EstimateSettings(BaseModel):
    allowances: dict[str, float] = Field(default_factory=dict, max_length=20)
    hours_per_day: float = Field(default=effort_estimate.DEFAULT_HOURS_PER_DAY, gt=0, le=24)
    app_hours: dict[str, float] = Field(default_factory=dict, max_length=200)


def _estimate_settings(record: dict[str, object]) -> dict:
    return {**effort_estimate.default_settings(), **(record.get("estimate_settings") or {})}


def _context_lines(document_id: str) -> list[str]:
    """Project facts and requested services from the RFP (redacted wording), unless rejected, plus the client's
    approved workshop answers about an app or the project as a whole."""
    return [
        item["requirement_text"] for item in storage.list_requirements(document_id)
        if item.get("record_kind") in ("project_context", "service_requirement")
        and item.get("review_status") != "rejected"
    ] + workshop_review.project_context_lines(_approved_workshop_answers(storage.get_document(document_id)))


def _workshop_review(record: dict) -> dict:
    return {"answers": {}, "changes": {}, "conflicts": {}, **(record.get("workshop_review") or {})}


def _approved_workshop_answers(record: dict | None) -> list[dict]:
    """The consultant's approved answers and assumptions for the frozen questions (empty before phase 2)."""
    frozen = (record or {}).get("workshop_questions")
    if not frozen:
        return []
    return workshop_review.approved_answers(frozen["questions"], _workshop_review(record)["answers"])


def _app_sections() -> dict[str, str]:
    """Documentation section of each app (finance, general, productivity...), from the indexed docs."""
    try:
        return {str(row["app"]): str(row["category"]) for row in odoo_catalog.app_catalog() if row.get("category")}
    except Exception:  # The sections only add context to the prompt.
        logger.warning("Could not read the app catalog for the base-setup estimate", exc_info=True)
        return {}


def _app_names() -> dict[str, str]:
    """The documentation's own app names (crm: CRM, accounting: Accounting and Invoicing)."""
    try:
        return {str(row["app"]): str(row["name"]).split(" \u2014 ")[0].strip()
                for row in odoo_catalog.app_catalog() if row.get("name")}
    except Exception:  # Names are cosmetic; fall back to the identifiers.
        logger.warning("Could not read the app catalog names", exc_info=True)
        return {}


def _refresh_client_questions(document_id: str, api_key: str, model: str, force: bool = False) -> dict | None:
    """Merge the estimate's client questions by topic when they changed since the last merge (or when forced).
    Once phase 2 froze the questions sent to the client, the list is final and is never rebuilt."""
    record = storage.get_document(document_id)
    if record.get("workshop_questions"):
        return None
    summary = _estimate_summary(record, storage.list_comparison_items(document_id))
    raw = (summary or {}).get("client_questions") or []
    key = effort_estimate.questions_key(raw)
    stored = record.get("client_questions") or {}
    if not force and stored.get("key") == key:
        return None
    merged = effort_estimate.consolidate_questions(raw, api_key=api_key, model=model) if raw else []
    result = {"key": key, "questions": merged, "source_count": len(raw),
              "merged_at": datetime.now(timezone.utc).isoformat()}
    storage.set_client_questions(document_id, result)
    return result


ESTIMATE_PARTS = ("all", "app_setup", "questions")


def run_estimate_job(job_id: str, document_id: str, all_items: bool = False, part: str = "all") -> None:
    """Background job: estimate approved, estimable items that are new or changed, then the apps' base setup,
    then merge the client questions. `part` redoes only the base setup or only the question list."""
    try:
        storage.update_job(job_id, status="running", message="Preparing estimates")
        all_compared = storage.list_comparison_items(document_id)
        eligible = [item for item in all_compared if effort_estimate.item_fit(item) in effort_estimate.ESTIMABLE_FITS]
        items = [
            item for item in eligible
            if part == "all"
            and (all_items or (item.get("estimate") or {}).get("key") != effort_estimate.estimate_key(item))
        ]
        context = _context_lines(document_id)
        api_key = llm.api_key()
        model = llm.model_name()
        version = odoo_catalog.docs_version()
        storage.update_job(job_id, total=len(items) + 2, message=f"Estimating {len(items)} item(s)")
        references = {
            item["id"]: storage.similar_effort_history(
                odoo_search.requirement_query(item), effort_estimate.item_fit(item) or "", document_id
            )
            for item in items
        }
        done = 0

        def save_batch(batch: list[tuple[dict, dict]]) -> None:
            nonlocal done
            updated = []
            for item, estimate in batch:
                estimate["estimated_at"] = datetime.now(timezone.utc).isoformat()
                estimate["references"] = [ref["id"] for ref in references.get(item["id"], [])]
                # A new estimate needs a new consultant decision before it calibrates anything.
                updated.append({**({"before_workshops": before_workshops(item)} if workshops else {}),
                                **item, "estimate": estimate,
                                "estimate_review": {"status": "pending_review", "hours": None, "note": ""}})
            storage.save_comparison_results(document_id, updated)
            storage.delete_effort_history([item["id"] for item, _ in batch])
            done += len(batch)
            storage.update_job(job_id, progress=done, message=f"Estimated {done} of {len(items)} item(s)")

        ask_questions = not storage.get_document(document_id).get("workshop_questions")
        workshops = not ask_questions
        results = effort_estimate.estimate_items(
            items, context_lines=context, references=references,
            api_key=api_key, model=model, version=version, on_batch=save_batch, ask_questions=ask_questions,
        ) if items else []

        usage = effort_estimate.app_usage(storage.list_comparison_items(document_id))
        setup = {}
        setup_redone = 0
        if part in ("all", "app_setup"):
            record = storage.get_document(document_id)
            setup = record.get("app_setup_estimate") or {}
            setup_key = effort_estimate.app_setup_key(usage, context)
            redo_all = all_items or part == "app_setup" or setup.get("key") != setup_key
            # Apps the model skipped last time are asked again without redoing the rest.
            todo = list(usage) if redo_all else effort_estimate.missing_setup(setup.get("apps") or {})
            if usage and todo:
                storage.update_job(job_id, message=f"Estimating base setup of {len(todo)} app(s)")
                apps = effort_estimate.estimate_app_setup(
                    usage, context_lines=context, api_key=api_key, model=model, version=version,
                    sections=_app_sections(), only=todo, ask_questions=ask_questions,
                )
                if not redo_all:
                    apps = {**(setup.get("apps") or {}), **apps}
                setup = {"key": setup_key, "apps": apps, "usage": usage,
                         "estimated_at": datetime.now(timezone.utc).isoformat()}
                storage.set_app_setup_estimate(document_id, setup)
                setup_redone = len(todo)
            elif not usage:
                setup = {"key": setup_key, "apps": {}, "usage": {}}
                storage.set_app_setup_estimate(document_id, setup)
        storage.update_job(job_id, progress=len(items) + 1, message="Merging the questions for the client")
        notes = _fallback_notes([estimate.get("model") for _item, estimate in results])
        try:
            questions = _refresh_client_questions(document_id, api_key, model, force=part == "questions")
        except Exception as error:
            if part == "questions":
                raise
            # The estimates are saved; only the merged list is missing, and it can be redone on its own.
            logger.exception("Merging client questions failed for %s", document_id)
            questions = None
            notes = [*notes, _job_error_message(error, "merging the client questions")
                     + " The estimates are saved; use Merge questions to try again."]
        storage.update_job(
            job_id, status="succeeded", progress=len(items) + 2, message="Estimate finished",
            result={"part": part, "estimated": len(results),
                    "flagged": sum(1 for _item, estimate in results if estimate["flags"]),
                    "goals": sum(1 for _item, estimate in results if estimate.get("goal")),
                    "with_references": sum(1 for item in items if references.get(item["id"])),
                    "app_setup_redone": setup_redone, "apps": len(usage),
                    "apps_missing": len(effort_estimate.missing_setup(setup.get("apps") or {})),
                    "questions": len(questions["questions"]) if questions else None,
                    "questions_from": questions["source_count"] if questions else None,
                    "notes": notes},
        )
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Estimate job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "estimating"))


@app.post("/api/rfps/{document_id}/comparison-items/estimate", status_code=202)
def estimate_comparison_items(
    document_id: str, background_tasks: BackgroundTasks, all: bool = False, part: str = "all"
) -> dict[str, object]:
    """Start (or return the running) estimate job. `all=true` redoes unchanged items too.
    `part=app_setup` redoes only the apps' base setup; `part=questions` only merges the client questions."""
    if part not in ESTIMATE_PARTS:
        raise HTTPException(status_code=400, detail=f"part must be one of {', '.join(ESTIMATE_PARTS)}.")
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured())
    eligible = [
        item for item in storage.list_comparison_items(document_id)
        if effort_estimate.item_fit(item) in effort_estimate.ESTIMABLE_FITS
    ]
    if not eligible:
        raise HTTPException(
            status_code=422,
            detail="Approve at least one classification with a fit other than Needs review or Not software first.",
        )
    _ensure_no_other_job(document_id, ESTIMATE_JOB)
    job, created = storage.start_job(document_id, ESTIMATE_JOB, len(eligible) + 2)
    if created:
        background_tasks.add_task(run_estimate_job, str(job["id"]), document_id, all, part)
    return {**_job_public(job), "created": created}


@app.put("/api/rfps/{document_id}/comparison-items/estimate-review")
def review_estimates(document_id: str, reviews: list[EstimateReview]) -> dict[str, int]:
    """Record the consultant's decision and hours. Approved estimates become references for later RFPs."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_other_job(document_id, "review")
    by_id = {item["id"]: item for item in storage.list_comparison_items(document_id)}
    if any(review.id not in by_id for review in reviews):
        raise HTTPException(status_code=400, detail="One or more items do not belong to this RFP.")
    if any(not by_id[review.id].get("estimate") for review in reviews):
        raise HTTPException(status_code=422, detail="Estimate these items before reviewing them.")
    updated, withdrawn = [], []
    for review in reviews:
        item = by_id[review.id]
        estimate = item["estimate"]
        item["estimate_review"] = {
            "status": review.status,
            "hours": review.hours,
            "note": review.note.strip(),
            "overridden": review.hours is not None and round(review.hours, 1) != estimate["expected_hours"],
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        }
        updated.append(item)
        if review.status == "approved" and estimate.get("key") == effort_estimate.estimate_key(item):
            storage.save_effort_history({
                "id": item["id"], "rfp_id": document_id,
                "requirement_text": odoo_search.requirement_query(item), "fit": estimate["fit"],
                "apps": effort_estimate.item_apps(item), "tasks": estimate["tasks"],
                "model_hours": estimate["expected_hours"],
                "approved_hours": review.hours if review.hours is not None else estimate["expected_hours"],
                "note": review.note.strip(),
            })
        else:
            withdrawn.append(item["id"])
    storage.save_comparison_results(document_id, updated)
    storage.delete_effort_history(withdrawn)
    return {"updated": len(updated)}


@app.get("/api/rfps/{document_id}/estimate")
def read_estimate(document_id: str) -> dict[str, object]:
    """Totals, breakdowns, app setup and client questions for the current estimates."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    items = storage.list_comparison_items(document_id)
    settings = _estimate_settings(record)
    setup = record.get("app_setup_estimate") or {}
    context = _context_lines(document_id)
    usage = effort_estimate.app_usage(items)
    return {
        "settings": settings,
        "summary": _estimate_summary(record, items)
        or effort_estimate.summarize(items, setup.get("apps") or {}, settings),
        "app_setup": setup.get("apps") or {},
        "app_setup_missing": effort_estimate.missing_setup(setup.get("apps") or {}),
        "app_setup_stale": bool(setup) and setup.get("key") != effort_estimate.app_setup_key(usage, context),
        "activities": effort_estimate.ACTIVITIES,
        "history_size": storage.effort_history_count(),
    }


@app.put("/api/rfps/{document_id}/estimate-settings")
def save_estimate_settings(document_id: str, settings: EstimateSettings) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if any(not 0 <= value <= 200 for value in settings.allowances.values()):
        raise HTTPException(status_code=422, detail="Allowances must be between 0 and 200 percent.")
    if any(value < 0 for value in settings.app_hours.values()):
        raise HTTPException(status_code=422, detail="App hours cannot be negative.")
    cleaned = settings.model_dump()
    storage.set_estimate_settings(document_id, cleaned)
    return cleaned


PROPOSAL_JOB = "proposal"
PROPOSAL_DIR = storage.DATA_DIR / "proposals"
TEMPLATE_PATH = storage.DATA_DIR / "templates" / "proposal_template.docx"
# The company's own library and template, kept with the code so a new installation starts with them.
DEFAULTS_DIR = Path(__file__).resolve().parent / "defaults"
DEFAULT_LIBRARY = DEFAULTS_DIR / "company_library.json"
DEFAULT_TEMPLATE = DEFAULTS_DIR / "proposal_template.docx"
# The company's proposal structure and its feature list (with diagram) per Odoo app; images are read from DEFAULTS_DIR.
DEFAULT_BLUEPRINT = DEFAULTS_DIR / "proposal_blueprint.json"
DEFAULT_APP_FEATURES = DEFAULTS_DIR / "app_features.json"
LEGACY_DEFAULT_TITLE = "Odoo ERP implementation proposal"


class ProposalSettings(BaseModel):
    client_name: str = Field(default="", max_length=200)
    title: str = Field(default="", max_length=200)
    currency: str = Field(default="", max_length=20)
    day_rate: float | None = Field(default=None, gt=0, le=10_000_000)
    team_size: float = Field(default=3, gt=0, le=100)
    licence_users: int | None = Field(default=None, gt=0, le=1_000_000)
    edition: Literal["", "community", "enterprise"] = ""
    hosting: Literal["", "odoo_online", "odoo_sh", "on_premise", "partner_cloud"] = ""
    prepared_by: str = Field(default="", max_length=500)
    client_contact: str = Field(default="", max_length=500)
    # company: the company's standard structure (blueprint) with the RFP's requests placed in it;
    # rfp: the structure the RFP prescribes.
    structure: Literal["company", "rfp"] = "company"
    licence_price: float | None = Field(default=None, gt=0, le=100_000_000)
    hosting_price: float | None = Field(default=None, gt=0, le=1_000_000_000)
    # Modules shown in the modules chapter; empty means derived from the approved verdicts.
    modules: list[str] = Field(default_factory=list, max_length=80)


def _load_json(path: Path) -> dict:
    """A bundled defaults file; a missing or broken file gives {} so the draft still builds."""
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        logger.exception("Could not read %s", path.name)
        return {}


def _seed_library() -> None:
    """Fill empty library entries from the bundled company library; entries the team edited are kept."""
    if not DEFAULT_LIBRARY.is_file():
        return
    try:
        defaults = json.loads(DEFAULT_LIBRARY.read_text(encoding="utf-8"))
        current = storage.get_library()
        missing = {key: str(value).strip() for key, value in defaults.items()
                   if key in proposal.LIBRARY_KEYS and str(value).strip() and not (current.get(key) or "").strip()}
        if missing:
            storage.save_library(missing)
            logger.info("Company library: filled %d empty entries from %s", len(missing), DEFAULT_LIBRARY.name)
    except Exception:  # A broken defaults file must not stop the API.
        logger.exception("Could not read the bundled company library")


def _template() -> tuple[Path | None, str]:
    """The uploaded template, else the bundled one."""
    if TEMPLATE_PATH.is_file():
        return TEMPLATE_PATH, "uploaded"
    if DEFAULT_TEMPLATE.is_file():
        return DEFAULT_TEMPLATE, "built_in"
    return None, ""


def _guess_client_name(requirements: list[dict], replacements: dict[str, str]) -> str:
    """The organisation most often named in the RFP's requirements is usually the client (local only)."""
    token = proposal.client_token(requirements)
    return replacements.get(token, "") if token else ""


def _proposal_settings(record: dict, requirements: list[dict], replacements: dict[str, str]) -> dict:
    saved = record.get("proposal_settings") or {}
    settings = {**ProposalSettings().model_dump(), **saved}
    if not settings["client_name"]:
        settings["client_name"] = _guess_client_name(requirements, replacements)
        settings["client_name_guessed"] = bool(settings["client_name"])
    return settings


def _estimate_summary(record: dict, items: list[dict]) -> dict | None:
    """Totals for the estimate, plus the client questions merged by topic while they are current."""
    if not any(item.get("estimate") for item in items):
        return None
    setup = record.get("app_setup_estimate") or {}
    summary = effort_estimate.summarize(items, setup.get("apps") or {}, _estimate_settings(record))
    frozen = record.get("workshop_questions")
    if frozen:
        # Phase 2: the questions sent to the client are final; the proposal shows what became of each.
        summary["merged_questions"] = frozen["questions"]
        summary["merged_questions_stale"] = False
        summary["questions_frozen"] = True
        answers = _workshop_review(record)["answers"]
        if any(decision.get("status") == "approved" for decision in answers.values()):
            summary["workshop_clarifications"] = workshop_review.proposal_clarifications(frozen["questions"], answers)
        return summary
    stored = record.get("client_questions") or {}
    current = bool(stored) and stored.get("key") == effort_estimate.questions_key(summary["client_questions"])
    summary["merged_questions"] = stored.get("questions") if current else None
    summary["merged_questions_stale"] = bool(stored) and not current
    return summary


def run_proposal_job(job_id: str, document_id: str, rewrite: bool = False) -> None:
    """Background job: plan the outline, write the AI sections (cached), build the DOCX files."""
    try:
        storage.update_job(job_id, status="running", message="Collecting reviewed data")
        record = storage.get_document(document_id)
        requirements = storage.list_requirements(document_id)
        items = storage.list_comparison_items(document_id)
        replacements = _all_placeholders(document_id)
        library = storage.get_library()
        settings = _proposal_settings(record, requirements, replacements)
        state = record.get("proposal_state") or {}
        api_key = llm.api_key()
        model = llm.model_name()
        version = odoo_catalog.docs_version()

        inputs = proposal.outline_inputs(requirements)
        key = proposal.outline_key(inputs)
        base_outline = state.get("base_outline") or state.get("outline")
        if state.get("outline_key") == key and base_outline and not rewrite:
            outline = base_outline
        else:
            storage.update_job(job_id, message="Planning the outline from the RFP's instructions")
            outline = proposal.plan_outline(inputs, api_key=api_key, model=model)
        base_outline = outline
        blueprint = _load_json(DEFAULT_BLUEPRINT)
        if settings.get("structure", "company") == "company" and blueprint.get("sections"):
            outline = proposal.company_outline(blueprint, outline)
        # Library sections the structure has no place for (support, data protection) become appendices.
        outline = proposal.complete_outline(outline, library)

        # Rows rejected in the classification review are left out of the proposal entirely.
        excluded = [item for item in items if effort_estimate.is_excluded(item)]
        items = [item for item in items if not effort_estimate.is_excluded(item)]
        summary = _estimate_summary(record, items)
        open_clarifications = _open_clarifications(document_id, record)
        if summary is not None and open_clarifications is not None:
            summary["open_clarifications"] = open_clarifications
        plan = proposal.phase_plan(summary, float(settings["team_size"])) if summary else []
        names = _app_names()
        modules = proposal.modules_in_scope(items, summary, _app_sections(), settings.get("modules") or [], names)
        app_features = _load_json(DEFAULT_APP_FEATURES)
        facts = proposal.build_facts(items, requirements, summary, plan, version,
                                     client=proposal.client_token(requirements), edition=settings["edition"],
                                     hosting=settings["hosting"], in_scope=modules)
        facts_text = proposal.facts_text(facts)
        context_lines = facts["context"] + facts["services_requested"]

        # Modules the company's feature library does not cover get a feature list written from the docs.
        missing = [module for module in modules if not (app_features.get(module["app"]) or {}).get("features")]
        topics = odoo_catalog.app_topics([module["app"] for module in missing]) if missing else {}
        for module in missing:
            module["topics"] = topics.get(module["app"], [])
            module["requirements"] = [
                item["comparison_text"] for item in items
                if effort_estimate.item_fit(item) and module["app"] in effort_estimate.item_apps(item)
            ][:12]
        # Requirements that connect Odoo to other systems: their systems are named for the architecture diagram.
        integrations = [
            item["comparison_text"] for item in items
            if effort_estimate.item_fit(item) == "third_party"
            or (effort_estimate.item_fit(item) and any(task.get("activity") == "integration"
                                                       for task in (item.get("estimate") or {}).get("tasks") or []))
        ]
        requests = proposal.section_requests(outline, library, missing, integrations)
        previous = state.get("written") or {}
        written, pending = {}, []
        for request in requests:
            request_key = proposal.writing_key(request, facts_text)
            old = previous.get(request["id"])
            if old and old.get("key") == request_key and (old.get("text") or "").strip() and not rewrite:
                written[request["id"]] = old
            else:
                pending.append({**request, "key": request_key})
        licence = state.get("licence")
        storage.update_job(job_id, total=len(pending) + 2, progress=1,
                           message=f"Writing {len(pending)} section(s)")
        if pending:
            fresh, found = proposal.write_sections(pending, facts_text, context_lines,
                                                   api_key=api_key, model=model, version=version)
            for request in pending:
                written[request["id"]] = {**fresh[request["id"]], "key": request["key"]}
            licence = found or (None if rewrite else licence)

        storage.update_job(job_id, progress=len(pending) + 1, message="Building the documents")
        enterprise = any((item.get("classification") or {}).get("edition") == "enterprise"
                         for item in items if effort_estimate.item_fit(item))
        edition = proposal.EDITIONS.get(settings["edition"])
        if edition:
            edition_note = f"Edition: {edition}."
        elif enterprise:
            edition_note = "Some cited features need Odoo Enterprise."
        else:
            edition_note = "Odoo edition (Community or Enterprise) to be confirmed."
        notes = proposal.review_notes(outline=outline, items=items, requirements=requirements, summary=summary,
                                      written=written, library=library, settings=settings, licence=licence,
                                      modules=modules, app_features=app_features)
        if excluded:
            notes.append(f"{len(excluded)} requirement(s) were rejected in the classification review and are left "
                         "out: " + ", ".join(str(item.get("requirement_id")) for item in excluded))
        if settings.get("client_name_guessed"):
            notes.insert(0, f"Client name \u201c{settings['client_name']}\u201d was guessed from the RFP. Confirm it.")
        notes.extend(_open_clarification_notes(open_clarifications))
        draft = proposal.DraftInputs(
            title=(settings["title"] if settings["title"] not in ("", LEGACY_DEFAULT_TITLE) else "")
            or str(blueprint.get("title") or LEGACY_DEFAULT_TITLE),
            client_name=settings["client_name"],
            company_name=(library.get("company_name") or "").strip(),
            outline=outline, items=items, summary=summary, plan=plan, written=written, library=library,
            replacements=replacements, settings=settings,
            licence_users=(licence or {}).get("count"),
            edition_note=edition_note,
            review_notes=notes,
            modules=modules, app_features=app_features, assets_dir=DEFAULTS_DIR, app_names=names,
            statements=requirements_extraction.list_statements(requirements),
        )
        storage.update_job(job_id, progress=len(pending) + 1,
                           message="Building the documents and laying out the pages for the table of contents")
        documents = proposal.build_documents(draft, _template()[0], render_pdf=page_layout.to_pdf)
        if "proposal_pdf" not in documents:
            notes.append(proposal.TOC_UPDATE_NOTE)
        folder = PROPOSAL_DIR / document_id
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        files = {}
        for kind, content in documents.items():
            name = f"{kind.removesuffix('_pdf')}_{stamp}.{'pdf' if kind.endswith('_pdf') else 'docx'}"
            (folder / name).write_bytes(content)
            files[kind] = name
        generated_at = datetime.now(timezone.utc).isoformat()
        # One version per workshop round: v1 before the workshops, v2 after round 1... Drafting again within the
        # same round replaces that round's version; earlier versions keep their files for the comparison.
        completed = _completed_round(document_id)
        versions = [entry for entry in state.get("versions") or [] if entry.get("version") != completed + 1]
        versions.append({"version": completed + 1, "round": completed, "generated_at": generated_at,
                         "files": files, "snapshot": proposal.version_snapshot(draft)})
        versions.sort(key=lambda entry: entry["version"])
        kept = {name for entry in versions for name in (entry.get("files") or {}).values()}
        for old_file in [*folder.glob("*.docx"), *folder.glob("*.pdf")]:
            if old_file.name not in kept:
                old_file.unlink()
        storage.set_proposal_state(document_id, {
            "outline_key": key, "outline": outline, "base_outline": base_outline, "written": written,
            "licence": licence, "files": files, "modules": [module["app"] for module in modules],
            "notes": notes, "generated_at": generated_at, "version": completed + 1, "versions": versions,
        })
        storage.update_job(
            job_id, status="succeeded", progress=len(pending) + 2, message="Proposal draft ready",
            result={"sections": len(outline["sections"]), "written": len(pending),
                    "reused": len(requests) - len(pending), "review_notes": len(notes), "files": sorted(files),
                    "outline_source": outline.get("source")},
        )
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Proposal job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "drafting the proposal"))


def _open_clarifications(document_id: str, record: dict) -> dict | None:
    """The questions still open for the client, for the proposal's annexure: None before the workshops (the
    phase-1 questions are used); then the next round's draft (its included questions), or the questions sent for
    a round whose workshop is not processed yet. {"state": "draft"|"sent"|"closed"|"not_checked", "rows", "stale"}."""
    frozen = record.get("workshop_questions")
    if not frozen:
        return None
    view = _workshop_view(document_id)
    points, discoveries, _frozen = _round_targets(document_id, view)
    draft = frozen.get("draft")
    if draft:
        rows = [{"topic": row.get("topic") or "General", "question": row["question"]}
                for row in draft.get("questions") or [] if row.get("include") and row.get("question")]
        unticked = sum(1 for row in draft.get("questions") or []
                       if row.get("impact") == "high" and not row.get("include") and row.get("question"))
        return {"state": "draft" if rows else "closed", "rows": rows, "unticked_high": unticked,
                "stale": sum(workshop_rounds.unchecked(points, discoveries, draft))}
    awaiting = [{"topic": row["topic"], "question": row["question"]} for row in view["questions"] if row["awaiting"]]
    if awaiting:
        return {"state": "sent", "rows": awaiting, "stale": 0}
    return {"state": "not_checked" if points or discoveries else "closed", "rows": [], "stale": 0}


def _open_clarification_notes(state: dict | None) -> list[str]:
    if not state:
        return []
    if state["state"] == "not_checked":
        return ["The next round's questions are not drafted yet, so the open clarifications annexure has a "
                "placeholder: draft them in Phase 2, step 5, then draft the proposal again."]
    notes = []
    if state["stale"]:
        notes.append(f"{state['stale']} point(s) changed since the next round's questions were drafted: draft the "
                     "questions again in Phase 2, step 5, then the proposal.")
    if state["state"] == "closed" and state.get("unticked_high"):
        notes.append(f"{state['unticked_high']} high-impact question(s) in the next round's draft are unticked, so "
                     "this version has no open clarifications and relies on its assumptions for them. Tick the ones "
                     "the client must still answer (Phase 2, step 5) and draft the proposal again.")
    elif state["state"] == "closed":
        notes.append("All clarifications are closed, so the open clarifications annexure is left out: this version "
                     "can be treated as final once the client accepts the assumptions it states.")
    return notes


def _completed_round(document_id: str) -> int:
    """The latest workshop round with a processed transcript (0 before the workshops)."""
    results = storage.list_workshop_results(document_id)
    return workshop_rounds.completed_round([
        {"workshop_round": transcript.get("workshop_round") or 1,
         "processed": bool((results.get(str(transcript["id"])) or {}).get("answers")
                           or (results.get(str(transcript["id"])) or {}).get("analysis"))}
        for transcript in storage.approved_transcripts(document_id)])


def _version_label(number: int) -> str:
    return f"v{number}"


def _version_changes(state: dict, number: int | None, replacements: dict[str, str]) -> dict | None:
    """What changed in a version since the previous saved version, names restored; None without one to compare."""
    versions = state.get("versions") or []
    current = next((entry for entry in versions if entry["version"] == number), versions[-1] if versions else None)
    if not current:
        return None
    earlier = [entry for entry in versions if entry["version"] < current["version"]]
    if not earlier:
        return {"version": current["version"], "previous": None, "comparison": None}
    previous = earlier[-1]
    comparison = workshop_rounds.compare_snapshots(previous.get("snapshot") or {}, current.get("snapshot") or {})

    def restore(value):
        if isinstance(value, str):
            return _restore(value, replacements)
        if isinstance(value, list):
            return [restore(entry) for entry in value]
        if isinstance(value, dict):
            return {key: restore(entry) for key, entry in value.items()}
        return value

    return {"version": current["version"], "previous": previous["version"], "comparison": restore(comparison)}


@app.post("/api/rfps/{document_id}/proposal", status_code=202)
def draft_proposal(document_id: str, background_tasks: BackgroundTasks, rewrite: bool = False) -> dict[str, object]:
    """Start (or return the running) proposal job. `rewrite=true` rewrites every AI section."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured())
    items = storage.list_comparison_items(document_id)
    if not any(effort_estimate.item_fit(item) for item in items):
        raise HTTPException(status_code=422, detail="Approve at least one classification before drafting the proposal.")
    job, created = storage.start_job(document_id, PROPOSAL_JOB, 2)
    if created:
        background_tasks.add_task(run_proposal_job, str(job["id"]), document_id, rewrite)
    return {**_job_public(job), "created": created}


@app.get("/api/rfps/{document_id}/proposal")
def read_proposal(document_id: str) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    requirements = storage.list_requirements(document_id)
    replacements = _all_placeholders(document_id)
    state = record.get("proposal_state") or {}
    written = {
        key: {"text": requirements_extraction.restore_redactions(value.get("text"), replacements),
              "flags": value.get("flags") or []}
        for key, value in (state.get("written") or {}).items()
    }
    return {
        "settings": _proposal_settings(record, requirements, replacements),
        "outline": state.get("outline"),
        "written": written,
        "notes": [requirements_extraction.restore_redactions(note, replacements) for note in state.get("notes") or []],
        "files": state.get("files") or {},
        "generated_at": state.get("generated_at"),
        "version": state.get("version"),
        "versions": [{key: entry.get(key) for key in ("version", "round", "generated_at", "files")}
                     for entry in state.get("versions") or []],
        "next_version": _completed_round(document_id) + 1,
        "changes": _version_changes(state, state.get("version"), replacements),
        "template": _template()[1],
        "modules": state.get("modules") or [],
        "derived_modules": _derived_modules(document_id, record),
        "app_options": _app_options(),
        # Masked names and contacts with their originals: shown locally to fill the client name and contact.
        "client_details": proposal.client_details(requirements, replacements),
    }


def _derived_modules(document_id: str, record: dict) -> list[str]:
    """The modules the approved rows give, before any choice in the proposal settings."""
    items = [item for item in storage.list_comparison_items(document_id) if not effort_estimate.is_excluded(item)]
    try:
        summary = _estimate_summary(record, items)
    except Exception:  # the list is a starting point for the settings; never block the page on it
        summary = None
    return [module["app"] for module in proposal.modules_in_scope(items, summary, _app_sections())]


def _app_options() -> list[str]:
    """Apps the modules chapter can list: the documentation's business apps plus those in the feature library."""
    sections = _app_sections()
    apps = {app for app, category in sections.items() if category not in proposal.PLATFORM_CATEGORIES}
    return sorted(apps | set(_load_json(DEFAULT_APP_FEATURES)))


@app.get("/api/rfps/{document_id}/proposal/file")
def download_proposal(document_id: str,
                      kind: Literal["proposal", "commercial", "proposal_pdf"] = "proposal",
                      version: int | None = Query(default=None, ge=1)) -> FileResponse:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    state = record.get("proposal_state") or {}
    files = state.get("files") or {}
    if version is not None:
        files = next((entry.get("files") or {} for entry in state.get("versions") or []
                      if entry.get("version") == version), {})
    name = files.get(kind)
    folder = (PROPOSAL_DIR / document_id).resolve()
    path = (folder / name).resolve() if name else None
    if not path or path.parent != folder or not path.is_file():
        raise HTTPException(status_code=404, detail="No draft of this document yet.")
    stem = Path(record["original_name"]).stem
    number = version or state.get("version")
    label = f" {_version_label(number)}" if number else ""
    if kind == "proposal_pdf":
        return FileResponse(path, filename=f"Proposal{label} - {stem}.pdf", media_type="application/pdf")
    return FileResponse(
        path, filename=f"{kind.capitalize()}{label} - {stem}.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.get("/api/rfps/{document_id}/proposal/changes.docx")
def download_proposal_changes(document_id: str, version: int | None = Query(default=None, ge=1)) -> Response:
    """The "What changed" note of a proposal version against the version before it."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    state = record.get("proposal_state") or {}
    changes = _version_changes(state, version or state.get("version"), _all_placeholders(document_id))
    if not changes or not changes["comparison"]:
        raise HTTPException(status_code=404, detail="There is no earlier proposal version to compare with.")
    old_label, new_label = _version_label(changes["previous"]), _version_label(changes["version"])
    requirements = storage.list_requirements(document_id)
    client = (_proposal_settings(record, requirements, _all_placeholders(document_id)).get("client_name")
              or _export_stem(record))
    content = workshop_rounds.changes_docx(changes["comparison"], old_label=old_label, new_label=new_label,
                                           title=client, template=_template()[0])
    return _attachment(content, f"What changed {old_label} to {new_label} - {_export_stem(record)}.docx", DOCX_TYPE)


@app.put("/api/rfps/{document_id}/proposal-settings")
def save_proposal_settings(document_id: str, settings: ProposalSettings) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    cleaned = settings.model_dump()
    storage.set_proposal_settings(document_id, cleaned)
    return cleaned


@app.get("/api/proposal-library")
def read_library() -> dict[str, object]:
    return {"keys": proposal.LIBRARY_KEYS, "entries": storage.get_library(), "template": _template()[1]}


@app.put("/api/proposal-library")
def save_library(entries: dict[str, str]) -> dict[str, int]:
    unknown = sorted(set(entries) - set(proposal.LIBRARY_KEYS))
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown library entries: {', '.join(unknown)}.")
    if any(len(value) > 50_000 for value in entries.values()):
        raise HTTPException(status_code=422, detail="Each library entry is limited to 50,000 characters.")
    storage.save_library({key: value.strip() for key, value in entries.items()})
    return {"saved": len(entries)}


@app.put("/api/proposal-template")
async def upload_template(file: UploadFile = File(...)) -> dict[str, object]:
    """A Word document whose styles, headers and footers every draft reuses (its body text is dropped), or a
    branded PDF from which such a template is built: page size, margins, header, footer, cover logo, fonts."""
    content = await file.read()
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="The template is limited to 20 MB.")
    summary = None
    if content[:5] == b"%PDF-":
        try:
            content, summary = pdf_template.template_from_pdf(content)
        except Exception as error:
            logger.exception("Could not build a template from %s", file.filename)
            raise HTTPException(status_code=422, detail="Could not build a template from this PDF.") from error
    else:
        try:
            from docx import Document

            Document(io.BytesIO(content))
        except Exception as error:
            raise HTTPException(status_code=422, detail="This is not a readable .docx or .pdf file.") from error
    TEMPLATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEMPLATE_PATH.write_bytes(content)
    return {"template": "uploaded", "source": "pdf" if summary else "docx", "extracted": summary}


@app.get("/api/proposal-template")
def download_template() -> FileResponse:
    path, _source = _template()
    if not path:
        raise HTTPException(status_code=404, detail="No template in use.")
    return FileResponse(path, filename="proposal_template.docx",
                        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")


@app.delete("/api/proposal-template")
def delete_template() -> dict[str, object]:
    """Remove the uploaded template; the bundled one (if any) is used again."""
    TEMPLATE_PATH.unlink(missing_ok=True)
    return {"template": _template()[1]}


@app.get("/api/rfps/{document_id}/search-settings")
def get_search_settings(document_id: str) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    available = odoo_catalog.available_localizations()
    detected = odoo_catalog.detect_countries(str(record["extracted_text"]), available)
    saved = record.get("client_countries")
    return {
        "countries": list(saved) if saved is not None else detected,
        "saved": saved is not None,
        "detected": detected,
        "available": available,
        "apps_in_catalog": len(odoo_catalog.app_catalog()),
        "rerank_enabled": odoo_search.rerank_available(),
        "rewrite_enabled": bool(llm.api_key()),
        **_index_status(),
    }


@app.put("/api/rfps/{document_id}/search-settings")
def save_search_settings(document_id: str, settings: SearchSettings) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    available = set(odoo_catalog.available_localizations())
    unknown = sorted(set(settings.countries) - available)
    if unknown:
        raise HTTPException(status_code=422, detail=f"No Odoo localisation documentation for: {', '.join(unknown)}.")
    storage.set_client_countries(document_id, sorted(set(settings.countries)))
    return {"countries": sorted(set(settings.countries))}


@app.post("/api/rfps/{document_id}/comparison-items/search-odoo", status_code=202)
def search_odoo_evidence(
    document_id: str, background_tasks: BackgroundTasks, all: bool = False
) -> dict[str, object]:
    """Start (or return the running) background search. `all=true` searches unchanged items again."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    items = storage.list_comparison_items(document_id)
    if not items:
        raise HTTPException(status_code=422, detail="Prepare comparison items first.")
    if not _index_status()["embedded_chunks"]:
        raise HTTPException(
            status_code=409,
            detail=f"Odoo documentation embeddings for {embeddings.MODEL_ID} are not prepared yet. "
                   "Run `docker compose exec api python -m api.odoo_docs_embed` after setting its API key.",
        )
    _ensure_no_other_job(document_id, SEARCH_JOB)
    job, created = storage.start_job(document_id, SEARCH_JOB, len(items))
    if created:
        background_tasks.add_task(run_odoo_search_job, str(job["id"]), document_id, all)
    return {**_job_public(job), "created": created}


@app.get("/api/jobs/{job_id}")
def read_job(job_id: str) -> dict[str, object]:
    job = storage.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return _job_public(job)


@app.get("/api/rfps/{document_id}/jobs/latest")
def read_latest_job(document_id: str, kind: str = SEARCH_JOB) -> dict[str, object] | None:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    job = storage.latest_job(document_id, kind)
    return _job_public(job) if job else None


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

    api_key = llm.api_key()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail=_not_configured() + " Then recreate the API container.",
        )

    redaction = redact_document(record, request.keep_terms)
    try:
        redacted_blocks = requirements_extraction.parse_approved_preview(
            request.approved_text, redaction.blocks
        )
        candidates, unverified = requirements_extraction.extract_requirement_candidates(
            redacted_blocks,
            api_key=api_key,
            model=llm.model_name(),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        provider_code = getattr(error, "code", None)
        # Log provider diagnostics only; never log request headers, the API key, or RFP content.
        name = llm.provider_label()
        logger.warning("%s extraction request failed: status=%s code=%s", name, status, provider_code)
        if status in {401, 403}:
            detail = f"{name} rejected the API key. Check {llm.key_name()} in .env and recreate the API container."
        elif status == 404:
            detail = f"{name} did not recognize the model {llm.model_name()}. Check {llm.model_variable()} in .env."
        elif status == 429:
            detail = f"{name} rate limit or quota reached. Wait for the limit to reset, then retry."
        elif status in {400, 413}:
            detail = (f"{name} rejected the request. The RFP may exceed its current token limit or the model may "
                      "not accept the output schema.")
        else:
            detail = f"{name} request failed (HTTP {status or 'unknown'}). Check its service status and API configuration."
        raise HTTPException(status_code=502, detail=detail) from error
    except OSError as error:
        raise HTTPException(status_code=503, detail="The local redaction model is unavailable.") from error

    if not candidates:
        if unverified:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{llm.provider_label()} returned {len(unverified)} candidate(s), but none could be verified against "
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
            llm.model_name(),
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


# --- Phase 2: client workshop transcripts ---

class TranscriptApproval(BaseModel):
    approved_text: str = Field(min_length=1, max_length=2_000_000)
    # Terms the consultant chose not to mask; must match the preview that was approved.
    keep_terms: list[str] = Field(default_factory=list, max_length=500)


def _transcript_or_404(document_id: str, transcript_id: str) -> dict:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    transcript = storage.get_transcript(document_id, transcript_id)
    if not transcript:
        raise HTTPException(status_code=404, detail="Transcript not found.")
    return transcript


def _known_placeholders(document_id: str, exclude_transcript: str | None = None) -> dict[str, str]:
    """Placeholders already used for this RFP: the RFP's own, then its other approved transcripts'."""
    known = dict(storage.get_extraction_metadata(document_id).get("redaction_map") or {})
    for transcript in storage.approved_transcripts(document_id):
        if transcript["id"] != exclude_transcript:
            for placeholder, original in (transcript.get("redaction_map") or {}).items():
                known.setdefault(placeholder, original)
    return known


def _all_placeholders(document_id: str) -> dict[str, str]:
    """Every placeholder of the RFP and its approved transcripts (one numbering), to restore names locally."""
    return _known_placeholders(document_id)


def redact_transcript(transcript: dict, keep_terms: list[str] | None = None) -> requirements_extraction.RedactionResult:
    try:
        return transcript_intake.redact_transcript(
            transcript["segments"], reference_vocabulary(), keep_terms or [],
            known=_known_placeholders(str(transcript["rfp_id"]), exclude_transcript=str(transcript["id"])))
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=503, detail=f"Local redaction is unavailable: {error}") from error


@app.post("/api/rfps/{document_id}/transcripts", status_code=201)
async def upload_transcript(
    document_id: str,
    file: UploadFile = File(...),
    title: str = Form(default="", max_length=300),
    meeting_date: str = Form(default=""),
    workshop_round: int = Form(default=0, ge=0, le=99),
) -> dict[str, object]:
    """Parse a workshop transcript (TXT, VTT, SRT, DOCX or PDF) into speaker segments. Audio is not accepted.
    The transcript belongs to the latest round unless an earlier one is given."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    latest_round = workshop_rounds.current_round(record.get("workshop_questions"))
    workshop_round = min(workshop_round or latest_round, latest_round)
    extension = Path(file.filename or "").suffix.lower().lstrip(".")
    if extension not in transcript_intake.TRANSCRIPT_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Choose a TXT, VTT, SRT, DOCX or PDF transcript.")
    try:
        date_value = datetime.strptime(meeting_date.strip(), "%Y-%m-%d").date() if meeting_date.strip() else None
    except ValueError as error:
        raise HTTPException(status_code=422, detail="Give the meeting date as YYYY-MM-DD.") from error

    file_bytes = await file.read(MAX_FILE_BYTES + 1)
    if not file_bytes:
        raise HTTPException(status_code=400, detail="This file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail=f"This file exceeds the {MAX_FILE_MB} MB upload limit.")
    try:
        segments = transcript_intake.parse_transcript(file_bytes, extension)
    except Exception as error:
        # Parser libraries raise different exceptions for damaged, encrypted and invalid files.
        raise HTTPException(status_code=422, detail=str(error) or "The transcript could not be read.") from error

    transcript_id = uuid.uuid4().hex
    original_name = Path(file.filename or f"transcript.{extension}").name
    storage_key = storage.transcript_storage_key(transcript_id, original_name, extension)
    path = storage.DATA_DIR / storage_key
    speakers = transcript_intake.speaker_summary(segments)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_bytes(file_bytes)
    os.replace(temporary_path, path)
    try:
        result = storage.insert_transcript({
            "id": transcript_id, "rfp_id": document_id, "original_name": original_name, "extension": extension,
            "size_bytes": len(file_bytes), "sha256": hashlib.sha256(file_bytes).hexdigest(),
            "uploaded_at": datetime.now(timezone.utc), "storage_key": storage_key, "title": title.strip(),
            "meeting_date": date_value, "segments": segments, "speakers": speakers, "workshop_round": workshop_round,
        })
    except Exception:
        path.unlink(missing_ok=True)
        raise
    if not result["created"]:
        path.unlink(missing_ok=True)
    return {
        "id": result["id"],
        "created": result["created"],
        "original_name": original_name,
        "segment_count": len(segments),
        "speakers": speakers,
        "has_timestamps": any(segment.get("time") for segment in segments),
        "workshop_round": workshop_round,
    }


@app.get("/api/rfps/{document_id}/transcripts")
def list_transcripts(document_id: str) -> list[dict[str, object]]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    return storage.list_transcripts(document_id)


@app.get("/api/rfps/{document_id}/transcripts/{transcript_id}")
def read_transcript(document_id: str, transcript_id: str) -> dict[str, object]:
    """The parsed transcript with original wording (for the local UI only) and, once approved, the redacted text."""
    transcript = _transcript_or_404(document_id, transcript_id)
    return {key: transcript[key] for key in (
        "id", "original_name", "extension", "uploaded_at", "title", "meeting_date", "segments", "speakers",
        "status", "approved_segments", "keep_terms", "approved_at",
    )} | {"workshop_round": int(transcript.get("workshop_round") or 1)}


class TranscriptRound(BaseModel):
    workshop_round: int = Field(ge=1, le=99)


@app.put("/api/rfps/{document_id}/transcripts/{transcript_id}/round")
def set_transcript_round(document_id: str, transcript_id: str, request: TranscriptRound) -> dict[str, object]:
    """Move a transcript to another round (one already sent). Its answers are then matched against that round's
    questions, so a processed transcript shows as out of date until its answers are matched again."""
    _transcript_or_404(document_id, transcript_id)
    latest = workshop_rounds.current_round(storage.get_document(document_id).get("workshop_questions"))
    if request.workshop_round > latest:
        raise HTTPException(status_code=422, detail=f"Round {request.workshop_round} has not started; the latest is "
                                                    f"round {latest}.")
    storage.set_transcript_round(document_id, transcript_id, request.workshop_round)
    return {"workshop_round": request.workshop_round}


@app.get("/api/rfps/{document_id}/transcripts/{transcript_id}/redacted-preview")
def redacted_transcript_preview(
    document_id: str, transcript_id: str, keep: list[str] = Query(default_factory=list)
) -> dict[str, object]:
    transcript = _transcript_or_404(document_id, transcript_id)
    redaction = redact_transcript(transcript, keep)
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


@app.post("/api/rfps/{document_id}/transcripts/{transcript_id}/approve")
def approve_transcript(document_id: str, transcript_id: str, request: TranscriptApproval) -> dict[str, object]:
    """Store the consultant's edited redacted text: only this text is used by the later LLM steps."""
    transcript = _transcript_or_404(document_id, transcript_id)
    redaction = redact_transcript(transcript, request.keep_terms)
    try:
        segments = transcript_intake.approved_segments(request.approved_text, redaction, transcript["segments"])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    storage.approve_transcript(transcript_id, segments, redaction.replacements, request.keep_terms)
    return {"approved": True, "segment_count": len(segments)}


@app.delete("/api/rfps/{document_id}/transcripts/{transcript_id}")
def delete_transcript(document_id: str, transcript_id: str) -> dict[str, bool]:
    _transcript_or_404(document_id, transcript_id)
    storage_key = storage.delete_transcript(document_id, transcript_id)
    if storage_key:
        path = (storage.DATA_DIR / storage_key).resolve()
        if path.parent == storage.TRANSCRIPT_DIR.resolve():
            path.unlink(missing_ok=True)
    return {"deleted": True}


# --- Phase 2, step A: answers to the client questions ---

WORKSHOP_ANSWERS_JOB = "workshop_answers"


def _candidate_questions(record: dict) -> tuple[list[dict], str]:
    """The client questions phase 1 produced: the merged list while it is current, otherwise every question."""
    summary = _estimate_summary(record, storage.list_comparison_items(str(record["id"])))
    if not summary:
        return [], "none"
    merged = summary.get("merged_questions")
    questions = workshop_answers.snapshot_questions(merged, summary.get("client_questions") or [])
    return questions, "merged" if merged else "unmerged"


def _frozen_questions(document_id: str, create: bool = False) -> dict | None:
    """The questions as sent to the client, frozen with ids the first time a transcript is processed."""
    record = storage.get_document(document_id)
    frozen = record.get("workshop_questions")
    if frozen or not create:
        return frozen
    questions, source = _candidate_questions(record)
    if not questions:
        return None
    frozen = {"questions": questions, "source": source, "frozen_at": datetime.now(timezone.utc).isoformat()}
    storage.set_workshop_questions(document_id, frozen)
    return frozen


def run_workshop_answers_job(job_id: str, document_id: str, transcript_id: str) -> None:
    """Background job: find the client's answers to the frozen questions in one approved transcript."""
    try:
        storage.update_job(job_id, status="running", message="Reading the transcript")
        transcript = storage.get_transcript(document_id, transcript_id)
        # A workshop answers the questions sent for its round and every earlier one, not later rounds'.
        questions = workshop_rounds.round_questions((_frozen_questions(document_id) or {}).get("questions") or [],
                                                    int(transcript.get("workshop_round") or 1))
        segments = transcript.get("approved_segments") or []
        total = len(workshop_answers.plan_batches(questions, segments))
        storage.update_job(job_id, total=total, message=f"Matching answers ({total} request(s))")

        def progress(done: int, count: int) -> None:
            storage.update_job(job_id, progress=done, message=f"Read {done} of {count} part(s) of the transcript")

        model = llm.model_name()
        result = workshop_answers.match_answers(questions, segments, api_key=llm.api_key(), model=model,
                                                progress=progress)
        storage.save_workshop_answers(document_id, transcript_id, {
            **result, "key": workshop_answers.results_key(questions, segments), "model": model,
            "workshop_round": int(transcript.get("workshop_round") or 1),
            "processed_at": datetime.now(timezone.utc).isoformat(),
        })
        notes = []
        if result["failed_requests"]:
            notes.append(f"{result['failed_requests']} part(s) of the transcript got no valid answer from the model; "
                         "run it again to retry them.")
        notes.extend(_refresh_conflicts_safely(document_id, model))
        storage.update_job(
            job_id, status="succeeded", progress=total, message="Answers matched",
            result={"transcript_id": transcript_id, **result["counts"], "set_aside": len(result["set_aside"]),
                    "notes": notes},
        )
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Workshop answers job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "matching workshop answers"))


@app.post("/api/rfps/{document_id}/transcripts/{transcript_id}/answers", status_code=202)
def find_workshop_answers(document_id: str, transcript_id: str, background_tasks: BackgroundTasks) -> dict[str, object]:
    """Start (or return the running) answer matching for one approved transcript."""
    transcript = _transcript_or_404(document_id, transcript_id)
    if transcript["status"] != "approved":
        raise HTTPException(status_code=409, detail="Approve the redacted transcript first.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured() + " Then recreate the API container.")
    if not _frozen_questions(document_id, create=True):
        raise HTTPException(status_code=422, detail="There are no client questions yet. Run the phase-1 estimate: it "
                                                    "writes the questions for the client.")
    job, created = storage.start_job(document_id, WORKSHOP_ANSWERS_JOB, 0)
    if created:
        background_tasks.add_task(run_workshop_answers_job, str(job["id"]), document_id, transcript_id)
    return {**_job_public(job), "created": created}


# --- Phase 2: combined answers and the consultant's review (step 3) --------------------------------------------

WORKSHOP_ANALYSIS_JOB = "workshop_analysis"
USER_STORIES_JOB = "user_stories"
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _restore(text: str | None, replacements: dict[str, str]) -> str:
    return requirements_extraction.restore_redactions(text, replacements) or ""


def _mask_known(text: str, replacements: dict[str, str]) -> str:
    """Put the placeholders back for names the consultant typed or kept from the restored view, so the stored text
    (which reaches the AI provider in later prompts) stays redacted. Longest names first."""
    for placeholder, original in sorted(replacements.items(), key=lambda pair: -len(pair[1] or "")):
        if original and len(original) > 1:
            text = re.sub(rf"(?<!\w){re.escape(original)}(?!\w)", lambda _match: placeholder, text)
    return text


def _local_quote(quote: dict, replacements: dict[str, str]) -> dict:
    return {**quote, "local_quote": _restore(quote.get("quote"), replacements),
            "local_speaker": _restore(quote.get("speaker"), replacements)}


def _transcript_title(transcript: dict) -> str:
    return transcript.get("title") or transcript.get("original_name") or "Workshop"


def _workshop_view(document_id: str) -> dict:
    """The frozen questions with the best answer across every processed transcript (local names added)."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    frozen = record.get("workshop_questions")
    replacements = _all_placeholders(document_id)
    approved = storage.approved_transcripts(document_id)
    results = storage.list_workshop_results(document_id)
    if frozen:
        questions = frozen["questions"]
    else:
        questions, _source = _candidate_questions(record)
    transcripts, by_question = [], {}
    for order, transcript in enumerate(approved, 1):
        tid = str(transcript["id"])
        stored = (results.get(tid) or {}).get("answers") or {}
        segments = transcript.get("approved_segments") or []
        processed = bool(stored)
        workshop_round = int(transcript.get("workshop_round") or 1)
        stale = processed and stored.get("key") != workshop_answers.results_key(
            workshop_rounds.round_questions(questions, workshop_round), segments)
        transcripts.append({
            "id": tid, "title": _transcript_title(transcript), "order": order, "workshop_round": workshop_round,
            "meeting_date": str(transcript["meeting_date"]) if transcript.get("meeting_date") else None,
            "processed": processed, "stale": stale, "processed_at": stored.get("processed_at"),
            "counts": stored.get("counts") or {},
            "set_aside": [{**row, "local_answer": _restore(row.get("answer"), replacements),
                           "quotes": [_local_quote(q, replacements) for q in row.get("quotes") or []]}
                          for row in stored.get("set_aside") or []],
        })
        for row in stored.get("answers") or []:
            if row["status"] == workshop_answers.NOT_DISCUSSED:
                continue
            by_question.setdefault(row["question_id"], []).append({
                "transcript_id": tid, "transcript": transcripts[-1]["title"], "order": order,
                "status": row["status"], "answer": row["answer"], "open": row.get("open") or "",
                "local_answer": _restore(row["answer"], replacements),
                "local_open": _restore(row.get("open"), replacements),
                "quotes": [_local_quote(q, replacements) for q in row.get("quotes") or []],
                "mentions": len(row.get("mentions") or []) or 1,
            })
    rows = []
    rounds_asked = workshop_rounds.asked_in(questions)
    follow_ups = workshop_rounds.followed_up(questions)
    answered_round = max([0, *(t["workshop_round"] for t in transcripts if t["processed"])])
    for question in questions:
        sources = by_question.get(question["id"], [])
        best = max(range(len(sources)), default=None,
                   key=lambda i: (workshop_answers.STATUS_RANK[sources[i]["status"]], sources[i]["order"]))
        chosen = sources[best] if best is not None else {}
        question_round = workshop_rounds.question_round(question)
        rows.append({
            "question_id": question["id"], "topic": question.get("topic") or "General",
            "question": question["question"], "local_question": _restore(question["question"], replacements),
            "about": list(question.get("about") or []),
            "round": question_round, "kind": question.get("kind") or "rfp", "parent": question.get("parent"),
            "asked_in": rounds_asked.get(question["id"], [question_round]),
            "followed_up_by": follow_ups.get(question["id"]),
            # Sent for a round whose workshop is not processed yet: nothing can be found or assumed for it now.
            "awaiting": not sources and question_round > answered_round,
            "status": chosen.get("status", workshop_answers.NOT_DISCUSSED),
            "answer": chosen.get("answer", ""), "open": chosen.get("open", ""),
            "local_answer": chosen.get("local_answer", ""), "local_open": chosen.get("local_open", ""),
            "sources": sources, "best_source": best,
        })
    return {"record": record, "frozen": bool(frozen), "frozen_at": (frozen or {}).get("frozen_at"),
            "source": (frozen or {}).get("source"), "questions": rows, "transcripts": transcripts,
            "replacements": replacements, "approved": approved, "results": results}


@app.get("/api/rfps/{document_id}/workshop-answers")
def get_workshop_answers(document_id: str) -> dict[str, object]:
    """Every frozen question with its best answer, the consultant's review and the suggestion (local names added)."""
    view = _workshop_view(document_id)
    replacements = view["replacements"]
    rows = workshop_review.answer_review_rows(view["questions"], _workshop_review(view["record"])["answers"])
    for row in rows:
        for part in (row["review"], row["suggestion"]):
            part["local_answer"] = _restore(part.get("answer"), replacements)
            part["local_assumption"] = _restore(part.get("assumption"), replacements)
    reviewed = {status: sum(row["review"]["status"] == status for row in rows)
                for status in workshop_review.REVIEW_STATUSES}
    frozen = view["record"].get("workshop_questions")
    return {"frozen": view["frozen"], "frozen_at": view["frozen_at"], "source": view["source"], "questions": rows,
            "counts": workshop_answers.status_counts([row for row in view["questions"] if not row["awaiting"]]),
            "awaiting": sum(row["awaiting"] for row in view["questions"]), "reviewed": reviewed,
            "transcripts": view["transcripts"], "current_round": workshop_rounds.current_round(frozen)}


class AnswerReviewUpdate(BaseModel):
    question_id: str = Field(max_length=20)
    status: Literal["pending", "approved", "rejected"]
    answer: str = Field(default="", max_length=4_000)
    assumption: str = Field(default="", max_length=4_000)
    # Ask the client again in the next workshop round (a follow-up question for the open part).
    needs_clarity: bool = False


class AnswerReviewRequest(BaseModel):
    updates: list[AnswerReviewUpdate] = Field(max_length=500)


def _apply_clarifications(document_id: str) -> int:
    """Attach the approved answers to the comparison items they concern; their classification and estimate keys
    change, so those items show as out of date and the next run redoes exactly them."""
    by_requirement = workshop_review.clarifications_by_requirement(
        _approved_workshop_answers(storage.get_document(document_id)))
    changed = workshop_review.with_clarifications(storage.list_comparison_items(document_id), by_requirement)
    return storage.save_comparison_results(document_id, changed) if changed else 0


@app.put("/api/rfps/{document_id}/workshop-answers/review")
def review_workshop_answers(document_id: str, request: AnswerReviewRequest) -> dict[str, object]:
    """Save the consultant's answers and assumptions, then attach the approved ones to the requirements."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not record.get("workshop_questions"):
        raise HTTPException(status_code=409, detail="Match the answers of a transcript first.")
    _ensure_no_other_job(document_id, "")
    view = _workshop_view(document_id)
    replacements = view["replacements"]
    review = _workshop_review(record)
    updates = [{**update.model_dump(), "answer": _mask_known(update.answer, replacements),
                "assumption": _mask_known(update.assumption, replacements)} for update in request.updates]
    try:
        review["answers"] = workshop_review.save_answer_reviews(review["answers"], updates, view["questions"])
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    storage.set_workshop_review(document_id, review)
    updated = _apply_clarifications(document_id)
    return {"saved": len(updates), "items_updated": updated}


# --- Phase 2: requirement changes and summary (step 4) ---------------------------------------------------------

def _analysis_requirements(document_id: str) -> list[dict]:
    """The requirements a workshop statement can confirm, change or remove."""
    return [record for record in storage.list_requirements(document_id)
            if record.get("record_kind") in ("requirement", "pain_point") and record.get("review_status") != "rejected"]


def _segments_key(segments: list[dict]) -> str:
    return workshop_answers.results_key([], segments)


def run_workshop_analysis_job(job_id: str, document_id: str, transcript_id: str) -> None:
    """Background job: requirement changes and the workshop summary for one approved transcript."""
    try:
        storage.update_job(job_id, status="running", message="Reading the transcript")
        transcript = storage.get_transcript(document_id, transcript_id)
        segments = transcript.get("approved_segments") or []
        requirements = _analysis_requirements(document_id)
        total = len(workshop_analysis.plan_chunks(segments)) + 1
        storage.update_job(job_id, total=total, message=f"Reading {total - 1} part(s) of the transcript")

        def progress(done: int, count: int) -> None:
            storage.update_job(job_id, progress=done, message=f"Read {done} of {count} part(s); then matching "
                                                              "statements to the requirements")

        model = llm.model_name()
        result = workshop_analysis.analyse_transcript(segments, requirements, api_key=llm.api_key(), model=model,
                                                      progress=progress)
        storage.save_workshop_analysis(document_id, transcript_id, {
            **result, "key": workshop_analysis.analysis_key(segments, requirements),
            "segments_key": _segments_key(segments), "model": model,
            "processed_at": datetime.now(timezone.utc).isoformat(),
        })
        notes = []
        if result["failed_requests"]:
            notes.append(f"{result['failed_requests']} request(s) got no valid answer from the model; run it again "
                         "to retry them.")
        notes.extend(_refresh_conflicts_safely(document_id, model))
        storage.update_job(job_id, status="succeeded", progress=total, message="Workshop analysed",
                           result={"transcript_id": transcript_id, **result["counts"],
                                   "statements": result["statements"], "notes": notes})
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Workshop analysis job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "analysing the workshop"))


@app.post("/api/rfps/{document_id}/transcripts/{transcript_id}/analysis", status_code=202)
def analyse_workshop(document_id: str, transcript_id: str, background_tasks: BackgroundTasks) -> dict[str, object]:
    """Start (or return the running) requirement analysis and summary for one approved transcript."""
    transcript = _transcript_or_404(document_id, transcript_id)
    if transcript["status"] != "approved":
        raise HTTPException(status_code=409, detail="Approve the redacted transcript first.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured() + " Then recreate the API container.")
    if not _analysis_requirements(document_id):
        raise HTTPException(status_code=422, detail="There are no requirements to compare the workshop with.")
    job, created = storage.start_job(document_id, WORKSHOP_ANALYSIS_JOB, 0)
    if created:
        background_tasks.add_task(run_workshop_analysis_job, str(job["id"]), document_id, transcript_id)
    return {**_job_public(job), "created": created}


def _finding_fingerprint(finding: dict) -> list:
    return [finding["type"], finding.get("requirement_id"), finding.get("proposed_text", "")]


def _local_summary(summary: list[dict], replacements: dict[str, str]) -> list[dict]:
    return [{**topic, **{kind: [{**note, "text": _restore(note["text"], replacements)}
                                for note in topic.get(kind) or []] for kind in workshop_analysis.NOTE_KINDS}}
            for topic in summary]


def _changes_view(document_id: str, view: dict | None = None) -> dict:
    """Findings of every analysed transcript with the consultant's decisions, and the workshop summaries."""
    view = view or _workshop_view(document_id)
    replacements = view["replacements"]
    stored = _workshop_review(view["record"])["changes"]
    requirements = _analysis_requirements(document_id)
    transcripts, findings = [], []
    for order, transcript in enumerate(view["approved"], 1):
        tid = str(transcript["id"])
        analysis = (view["results"].get(tid) or {}).get("analysis") or {}
        segments = transcript.get("approved_segments") or []
        title = _transcript_title(transcript)
        transcripts.append({
            "id": tid, "title": title, "order": order,
            "meeting_date": str(transcript["meeting_date"]) if transcript.get("meeting_date") else None,
            "segments": len(segments), "analysed": bool(analysis), "processed_at": analysis.get("processed_at"),
            "stale": bool(analysis) and analysis.get("segments_key") != _segments_key(segments),
            "requirements_changed": bool(analysis) and analysis.get("key") != workshop_analysis.analysis_key(
                segments, requirements),
            "counts": analysis.get("counts") or {}, "statements": analysis.get("statements", 0),
            "summary": _local_summary(analysis.get("summary") or [], replacements),
        })
        for finding in analysis.get("findings") or []:
            findings.append({
                **finding, "id": f"{tid}:{finding['id']}", "label": f"W{order}·{finding['id']}",
                "transcript_id": tid, "transcript": title,
                "local": {field: _restore(finding.get(field), replacements)
                          for field in ("requirement_text", "rfp_says", "workshop_says", "proposed_text")},
                "quotes": [_local_quote(quote, replacements) for quote in finding.get("quotes") or []],
            })
    valid = {}
    for finding in findings:
        decision = stored.get(finding["id"])
        if decision and (decision.get("applied") or decision.get("finding") in (None, _finding_fingerprint(finding))):
            valid[finding["id"]] = decision
    rows = workshop_review.change_review_rows(findings, valid)
    for row in rows:
        row["review"]["local_text"] = _restore(row["review"]["text"], replacements)
    return {"transcripts": transcripts, "findings": rows}


@app.get("/api/rfps/{document_id}/workshop-changes")
def get_workshop_changes(document_id: str) -> dict[str, object]:
    view = _changes_view(document_id)
    counts = {kind: sum(row["type"] == kind for row in view["findings"]) for kind in workshop_analysis.FINDING_TYPES}
    return {**view, "counts": counts}


class ChangeReviewUpdate(BaseModel):
    id: str = Field(max_length=80)
    status: Literal["pending", "approved", "rejected"]
    text: str = Field(default="", max_length=4_000)


class ChangeReviewRequest(BaseModel):
    updates: list[ChangeReviewUpdate] = Field(max_length=500)


@app.put("/api/rfps/{document_id}/workshop-changes/review")
def review_workshop_changes(document_id: str, request: ChangeReviewRequest) -> dict[str, object]:
    """Save the decisions on requirement findings and apply the accepted ones to the requirements once:
    a change sets the workshop wording, a removal rejects the requirement, a new need is added (approved)."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_other_job(document_id, "")
    view = _workshop_view(document_id)
    replacements = view["replacements"]
    findings = {row["id"]: row for row in _changes_view(document_id, view)["findings"]}
    review = _workshop_review(record)
    for update in request.updates:
        finding = findings.get(update.id)
        if not finding:
            raise HTTPException(status_code=422, detail=f"{update.id} is not a current finding.")
        if finding["review"]["applied"]:
            continue  # Applied once; the requirement itself is edited in phase 1 from now on.
        review["changes"][update.id] = {"status": update.status, "text": _mask_known(update.text, replacements),
                                        "finding": _finding_fingerprint(finding), "applied": False}
    requirements = storage.list_requirements(document_id)
    modifications, added, applied = {}, [], 0
    for key, decision in review["changes"].items():
        finding = findings.get(key)
        plan = workshop_review.plan_change(finding, decision, requirements) if finding else None
        if not plan:
            continue
        quote = (finding.get("quotes") or [{}])[0]
        source = f"Workshop: {finding['transcript']}" + (f" · {quote['segment']}" if quote.get("segment") else "")
        if plan["action"] == "update":
            modifications[plan["id"]] = {"workshop_update": {
                "text": plan["text"], "finding_id": key, "transcript_id": finding["transcript_id"],
                "quote": quote.get("quote", ""), "source": source}, "add_flag": "changed in a workshop"}
        elif plan["action"] == "reject":
            modifications[plan["id"]] = {"review_status": "rejected", "add_flag": "removed in a workshop"}
        elif plan["action"] == "add":
            if not plan["text"]:
                continue
            new = storage.add_requirement(document_id, {
                "id": uuid.uuid4().hex, "source_requirement_id": None, "record_kind": "requirement",
                "requirement_type": plan["requirement_type"]
                if plan["requirement_type"] in requirements_extraction.REQUIREMENT_TYPES else "functional",
                "module": plan["module"], "priority": None, "derived_requirement": None,
                "requirement_text": plan["text"], "source_context": quote.get("quote", ""),
                "source_reference": source, "source_index": None, "review_flags": ["added in a workshop"],
                "review_status": "approved", "confidence": 1.0,
            })
            added.append(new["requirement_id"])
            decision["applied_requirement_id"] = new["requirement_id"]
        decision["applied"] = True
        applied += 1
    storage.modify_requirements(document_id, modifications)
    storage.set_workshop_review(document_id, review)
    if applied:
        _prepare_comparison(document_id)
    return {"saved": len(request.updates), "applied": applied, "added": added}


# --- Phase 2: contradictions and gaps --------------------------------------------------------------------------

def _conflict_candidates(document_id: str, view: dict | None = None) -> list[dict]:
    view = view or _workshop_view(document_id)
    frozen = view["record"].get("workshop_questions") or {}
    answers, findings, titles = {}, {}, {}
    for transcript in view["approved"]:
        tid = str(transcript["id"])
        titles[tid] = _transcript_title(transcript)
        result = view["results"].get(tid) or {}
        if result.get("answers"):
            answers[tid] = {row["question_id"]: row for row in result["answers"].get("answers") or []}
        if result.get("analysis"):
            findings[tid] = result["analysis"].get("findings") or []
    return workshop_analysis.conflict_candidates(frozen.get("questions") or [], answers, findings, titles)


def _refresh_conflicts(document_id: str, model: str) -> None:
    """Ask the model which subjects different workshops disagree on, when what they said changed."""
    candidates = _conflict_candidates(document_id)
    key = workshop_analysis.conflicts_key(candidates)
    stored = storage.get_document(document_id).get("workshop_conflicts") or {}
    if stored.get("key") == key:
        return
    conflicts = workshop_analysis.check_consistency(
        candidates, client=workshop_analysis.llm_client(llm.api_key()), model=model) if candidates else []
    storage.set_workshop_conflicts(document_id, {"key": key, "conflicts": conflicts, "candidates": len(candidates),
                                                 "checked_at": datetime.now(timezone.utc).isoformat(), "model": model})


def _refresh_conflicts_safely(document_id: str, model: str) -> list[str]:
    try:
        _refresh_conflicts(document_id, model)
        return []
    except Exception:  # The job's own result is saved; the check runs again after the next transcript job.
        logger.exception("Workshop consistency check failed for %s", document_id)
        return ["The check for contradictions between workshops failed; it runs again after the next job."]


@app.get("/api/rfps/{document_id}/workshop-contradictions")
def get_workshop_contradictions(document_id: str) -> dict[str, object]:
    """RFP-versus-workshop differences, disagreements between workshops, and the assumptions that remain."""
    view = _workshop_view(document_id)
    replacements = view["replacements"]
    review = _workshop_review(view["record"])
    changes = _changes_view(document_id, view)
    rfp_vs_workshop = [row for row in changes["findings"] if row["type"] in ("changed", "removed")]
    stored = view["record"].get("workshop_conflicts") or {}
    current_key = workshop_analysis.conflicts_key(_conflict_candidates(document_id, view))
    between = []
    for conflict in stored.get("conflicts") or []:
        decision = review["conflicts"].get(conflict["conflict_id"]) or {}
        between.append({
            **conflict, "local_label": _restore(conflict.get("label"), replacements),
            "local_summary": _restore(conflict.get("summary"), replacements),
            "statements": [{**statement, "local_text": _restore(statement["text"], replacements)}
                           for statement in conflict["statements"]],
            "review": {"status": decision.get("status", "open"),
                       "note": _restore(decision.get("note", ""), replacements)},
        })
    rows = workshop_review.answer_review_rows(view["questions"], review["answers"])
    assumptions = [{"question_id": row["question_id"], "topic": row["topic"],
                    "question": row["local_question"], "status": row["status"],
                    "assumption": _restore(row["review"]["assumption"], replacements),
                    "approved": row["review"]["status"] == "approved"}
                   for row in rows if row["review"]["assumption"] and row["review"]["status"] != "rejected"]
    return {"rfp_vs_workshop": rfp_vs_workshop, "between_workshops": between,
            "checked_at": stored.get("checked_at"),
            "conflicts_stale": stored.get("key", "") != current_key if (stored or current_key) else False,
            "assumptions": assumptions,
            "not_discussed": sum(row["status"] == workshop_answers.NOT_DISCUSSED for row in view["questions"])}


class ConflictReviewUpdate(BaseModel):
    conflict_id: str = Field(max_length=80)
    status: Literal["open", "resolved"]
    note: str = Field(default="", max_length=4_000)


class ConflictReviewRequest(BaseModel):
    updates: list[ConflictReviewUpdate] = Field(max_length=500)


@app.put("/api/rfps/{document_id}/workshop-contradictions/review")
def review_workshop_contradictions(document_id: str, request: ConflictReviewRequest) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    replacements = _all_placeholders(document_id)
    review = _workshop_review(record)
    for update in request.updates:
        review["conflicts"][update.conflict_id] = {"status": update.status,
                                                   "note": _mask_known(update.note, replacements)}
    storage.set_workshop_review(document_id, review)
    return {"saved": len(request.updates)}


@app.post("/api/rfps/{document_id}/workshop-contradictions/check")
def check_workshop_contradictions(document_id: str) -> dict[str, object]:
    """Run the check between workshops now (normally it runs at the end of every transcript job)."""
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured() + " Then recreate the API container.")
    notes = _refresh_conflicts_safely(document_id, llm.model_name())
    if notes:
        raise HTTPException(status_code=502, detail=notes[0])
    return {"checked": True}


# --- Phase 2: workshop rounds (questions for the next workshop) -------------------------------------------------

NEXT_QUESTIONS_JOB = "next_questions"


def _round_transcripts(view: dict) -> list[dict]:
    """Approved transcripts with their round; processed when their answers were matched or they were analysed."""
    return [{"id": entry["id"], "title": entry["title"], "workshop_round": entry["workshop_round"],
             "processed": entry["processed"] or bool((view["results"].get(entry["id"]) or {}).get("analysis"))}
            for entry in view["transcripts"]]


def _round_targets(document_id: str, view: dict | None = None) -> tuple[list[dict], list[dict], dict]:
    """(open and answered points not yet looked at for what the workshops said, requirements a workshop added or
    changed not yet looked at in their wording, frozen questions)."""
    view = view or _workshop_view(document_id)
    frozen = view["record"].get("workshop_questions") or {}
    questions = frozen.get("questions") or []
    points = workshop_rounds.point_targets(questions, view["questions"], _workshop_review(view["record"])["answers"],
                                           frozen.get("points_checked") or {})
    known = workshop_review.clarifications_by_requirement(_approved_workshop_answers(view["record"]))
    discoveries = workshop_rounds.discovery_targets(
        storage.list_requirements(document_id), frozen.get("discovery_checked") or {}, questions, known,
        workshop_rounds.item_context(storage.list_comparison_items(document_id)))
    return points, discoveries, frozen


def run_next_questions_job(job_id: str, document_id: str) -> None:
    """Background job: look at every open point, answered point and new or changed requirement, and draft the next
    round's questions where something still matters."""
    try:
        storage.update_job(job_id, status="running", message="Collecting what the workshops reached")
        points, discoveries, frozen = _round_targets(document_id)
        total = len(points) + len(discoveries)
        storage.update_job(job_id, total=total, message=f"Looking at {len(points)} question(s) and "
                                                        f"{len(discoveries)} new or changed requirement(s)")

        def progress(done: int, count: int) -> None:
            storage.update_job(job_id, progress=done, message=f"Looked at {done} of {count}")

        model = llm.model_name()
        result = workshop_rounds.draft_questions(
            points, discoveries, [question["question"] for question in frozen.get("questions") or []],
            api_key=llm.api_key(), model=model, progress=progress)
        latest = storage.get_document(document_id).get("workshop_questions") or frozen
        latest["draft"] = {"round": workshop_rounds.current_round(latest) + 1, "questions": result["questions"],
                           "checked_points": result["checked_points"], "checked": result["checked"],
                           "counts": result["counts"], "model": model,
                           "generated_at": datetime.now(timezone.utc).isoformat()}
        storage.set_workshop_questions(document_id, latest)
        counts = result["counts"]
        notes = []
        if counts["failed"]:
            notes.append(f"{counts['failed']} point(s) got no answer from the model; draft again to retry them.")
        if not result["questions"]:
            notes.append("No question needed: everything is clarified or covered by agreed assumptions.")
        if counts["repeats"]:
            notes.append(f"{counts['repeats']} question(s) were left out because they repeat one already asked.")
        storage.update_job(job_id, status="succeeded", progress=total, message="Questions drafted",
                           result={**counts, "notes": notes})
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Next questions job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "drafting the questions"))


@app.get("/api/rfps/{document_id}/workshop-rounds")
def get_workshop_rounds(document_id: str) -> dict[str, object]:
    """The rounds so far, what is still to ask, and the draft of the next round's questions (names restored)."""
    view = _workshop_view(document_id)
    replacements = view["replacements"]
    frozen = view["record"].get("workshop_questions")
    points, discoveries, _frozen = _round_targets(document_id, view)
    transcripts = _round_transcripts(view)
    by_id = {row["question_id"]: row for row in view["questions"]}
    draft = (frozen or {}).get("draft")
    if draft:
        draft = {**draft, "questions": [
            {**row, "local_question": _restore(row["question"], replacements),
             "earlier_question": (by_id.get(row.get("parent") or "") or {}).get("local_question", "")}
            for row in draft["questions"]]}
    return {
        "frozen": bool(frozen), "current_round": workshop_rounds.current_round(frozen),
        "completed_round": workshop_rounds.completed_round(transcripts),
        "rounds": workshop_rounds.round_rows(frozen, transcripts),
        "point_targets": [{**target, "local_question": _restore(target["question"], replacements),
                           "local_answer": _restore(target["answer"], replacements),
                           "local_open": _restore(target["open"], replacements)} for target in points],
        "not_in_draft": dict(zip(("points", "requirements"), workshop_rounds.unchecked(points, discoveries, draft))),
        "discovery_targets": [{"requirement_id": target["requirement_id"], "change": target["change"],
                               "module": target["module"], "local_text": _restore(target["text"], replacements)}
                              for target in discoveries],
        "draft": draft,
    }


@app.post("/api/rfps/{document_id}/workshop-rounds/draft", status_code=202)
def draft_next_questions(document_id: str, background_tasks: BackgroundTasks) -> dict[str, object]:
    """Start (or return the running) drafting of the next round's questions."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not record.get("workshop_questions"):
        raise HTTPException(status_code=409, detail="Match the answers of a workshop transcript first.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured() + " Then recreate the API container.")
    points, discoveries, _frozen = _round_targets(document_id)
    if not points and not discoveries:
        raise HTTPException(status_code=422, detail="Nothing left to look at: every question and every new or "
                                                    "changed requirement was already checked for this round.")
    job, created = storage.start_job(document_id, NEXT_QUESTIONS_JOB, 0)
    if created:
        background_tasks.add_task(run_next_questions_job, str(job["id"]), document_id)
    return {**_job_public(job), "created": created}


class DraftQuestionUpdate(BaseModel):
    id: str | None = Field(default=None, max_length=20)
    question: str = Field(default="", max_length=2_000)
    topic: str = Field(default="", max_length=200)
    include: bool = True
    about: list[str] | None = Field(default=None, max_length=50)


class DraftQuestionsRequest(BaseModel):
    questions: list[DraftQuestionUpdate] = Field(max_length=500)


def _ensure_no_questions_job(document_id: str) -> None:
    job = storage.latest_job(document_id, NEXT_QUESTIONS_JOB)
    if job and job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="Wait for the questions to be drafted.")


@app.put("/api/rfps/{document_id}/workshop-rounds/draft")
def save_next_questions(document_id: str, request: DraftQuestionsRequest) -> dict[str, object]:
    """Save the consultant's edits to the draft (wording, topic, include); rows without an id are added."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_questions_job(document_id)
    frozen = record.get("workshop_questions") or {}
    if not frozen.get("draft"):
        raise HTTPException(status_code=409, detail="Draft the questions first.")
    replacements = _all_placeholders(document_id)
    updates = [{**update.model_dump(), "question": _mask_known(update.question, replacements),
                "topic": _mask_known(update.topic, replacements)} for update in request.questions]
    frozen["draft"] = workshop_rounds.save_draft(frozen["draft"], updates)
    storage.set_workshop_questions(document_id, frozen)
    return {"saved": len(frozen["draft"]["questions"]),
            "included": sum(row["include"] for row in frozen["draft"]["questions"])}


class SendRoundRequest(BaseModel):
    # False starts the next round without questions (a workshop is planned anyway).
    with_questions: bool = True


@app.post("/api/rfps/{document_id}/workshop-rounds/send")
def send_next_round(document_id: str, request: SendRoundRequest) -> dict[str, object]:
    """Start the next round: the draft's included questions join the question list with new ids, and transcripts
    uploaded from now on belong to this round."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_questions_job(document_id)
    frozen = record.get("workshop_questions")
    if not frozen:
        raise HTTPException(status_code=409, detail="Match the answers of a workshop transcript first.")
    draft = frozen.get("draft") if request.with_questions else None
    if request.with_questions and not any(row.get("include") for row in (draft or {}).get("questions") or []):
        raise HTTPException(status_code=422, detail="No question is included in the draft.")
    updated, number, added = workshop_rounds.send_round(frozen, draft,
                                                        sent_at=datetime.now(timezone.utc).isoformat())
    storage.set_workshop_questions(document_id, updated)
    return {"round": number, "added": added}


@app.post("/api/rfps/{document_id}/workshop-rounds/settle")
def settle_next_questions(document_id: str) -> dict[str, object]:
    """Close the draft without a new round: what it looked at stays settled (its assumptions stand) until a later
    workshop changes it. Used when the draft has no question worth asking."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    _ensure_no_questions_job(document_id)
    frozen = record.get("workshop_questions") or {}
    draft = frozen.get("draft")
    if not draft:
        raise HTTPException(status_code=409, detail="There is no draft to close.")
    storage.set_workshop_questions(document_id, workshop_rounds.settle_draft(frozen, draft))
    return {"points": len(draft.get("checked_points") or {}), "requirements": len(draft.get("checked") or {})}


@app.get("/api/rfps/{document_id}/workshop-rounds/{round_number}/questions.docx")
def export_round_questions(document_id: str, round_number: int) -> Response:
    """The questions of one round to send to the client, with what the client said earlier for follow-ups."""
    view = _workshop_view(document_id)
    record, replacements = view["record"], view["replacements"]
    frozen = record.get("workshop_questions") or {}
    if not frozen or round_number < 1 or round_number > workshop_rounds.current_round(frozen):
        raise HTTPException(status_code=404, detail="No such round.")
    by_id = {row["question_id"]: row for row in view["questions"]}
    stored = _workshop_review(record)["answers"]
    rows = []
    for question in frozen.get("questions") or []:
        if workshop_rounds.question_round(question) != round_number:
            continue
        parent = question.get("parent") or ""
        earlier = (stored.get(parent) or {}).get("answer") or (by_id.get(parent) or {}).get("answer") or ""
        rows.append({"id": question["id"], "topic": _restore(question.get("topic") or "General", replacements),
                     "question": _restore(question["question"], replacements),
                     "context": _restore(earlier, replacements)})
    requirements = storage.list_requirements(document_id)
    client = _proposal_settings(record, requirements, replacements).get("client_name") or _export_stem(record)
    content = workshop_rounds.questions_docx(round_number, rows, title=client, template=_template()[0])
    return _attachment(content, f"Questions round {round_number} - {_export_stem(record)}.docx", DOCX_TYPE)


# --- Phase 2: user stories and exports (step 6) ----------------------------------------------------------------

def run_user_stories_job(job_id: str, document_id: str, redo_all: bool) -> None:
    """Background job: user stories with acceptance criteria for the agreed requirements."""
    try:
        storage.update_job(job_id, status="running", message="Writing user stories")
        items = storage.list_comparison_items(document_id)
        stored = (storage.get_document(document_id).get("user_stories") or {}).get("items") or {}
        targets = workshop_outputs.story_items(items)
        storage.update_job(job_id, total=len(targets))

        def progress(done: int, count: int) -> None:
            storage.update_job(job_id, progress=done, message=f"Wrote stories for {done} of {count} requirement(s)")

        model = llm.model_name()
        result, counts = workshop_outputs.write_user_stories(items, stored, api_key=llm.api_key(), model=model,
                                                              redo_all=redo_all, progress=progress)
        storage.set_user_stories(document_id, {"items": result, "model": model,
                                               "written_at": datetime.now(timezone.utc).isoformat()})
        notes = ([f"{counts['failed']} requirement(s) got no valid stories from the model; run it again to retry "
                  "them."] if counts["failed"] else [])
        storage.update_job(job_id, status="succeeded", progress=len(targets), message="User stories written",
                           result={**counts, "notes": notes})
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("User stories job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "writing user stories"))


class UserStoriesRequest(BaseModel):
    redo_all: bool = False


@app.post("/api/rfps/{document_id}/user-stories", status_code=202)
def start_user_stories(document_id: str, request: UserStoriesRequest,
                       background_tasks: BackgroundTasks) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured() + " Then recreate the API container.")
    if not workshop_outputs.story_items(storage.list_comparison_items(document_id)):
        raise HTTPException(status_code=422, detail="There are no prepared requirements to write stories for.")
    job, created = storage.start_job(document_id, USER_STORIES_JOB, 0)
    if created:
        background_tasks.add_task(run_user_stories_job, str(job["id"]), document_id, request.redo_all)
    return {**_job_public(job), "created": created}


def _story_rows(document_id: str, record: dict) -> tuple[list[dict], dict]:
    """User stories with original names restored (local), and how many requirements have current stories."""
    items = storage.list_comparison_items(document_id)
    stored = (record.get("user_stories") or {}).get("items") or {}
    rows = workshop_outputs.story_rows(items, stored)
    targets = workshop_outputs.story_items(items)
    current = [item for item in targets
               if (stored.get(item["id"]) or {}).get("key") == workshop_outputs.story_key(item)]
    counts = {"requirements": len(targets), "stories": len(rows),
              "with_stories": sum(1 for item in current if stored[item["id"]].get("stories")),
              "without_story": sum(1 for item in current if not stored[item["id"]].get("stories")),
              "out_of_date": sum(1 for item in targets if item["id"] in stored) - len(current),
              "missing": sum(1 for item in targets if item["id"] not in stored)}
    replacements = _all_placeholders(document_id)

    def restore(text: str | None) -> str:
        return _restore(text, replacements)

    rows = [{**row, "requirement": restore(row["requirement"]), "role": restore(row["role"]),
             "want": restore(row["want"]), "so_that": restore(row["so_that"]),
             "acceptance_criteria": [restore(criterion) for criterion in row["acceptance_criteria"]],
             "clarifications": [{**entry, "answer": restore(entry.get("answer")),
                                 "assumption": restore(entry.get("assumption")),
                                 "question": restore(entry.get("question"))} for entry in row["clarifications"]]}
            for row in rows]
    return rows, counts


@app.get("/api/rfps/{document_id}/user-stories")
def get_user_stories(document_id: str) -> dict[str, object]:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    rows, counts = _story_rows(document_id, record)
    return {"rows": rows, "counts": counts, "written_at": (record.get("user_stories") or {}).get("written_at")}


def _export_stem(record: dict) -> str:
    return re.sub(r"[^\w\- ]+", "", Path(str(record.get("original_name") or "RFP")).stem)[:80].strip() or "RFP"


def _attachment(content: bytes, filename: str, media_type: str) -> Response:
    return Response(content, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/rfps/{document_id}/user-stories.csv")
def export_user_stories_csv(document_id: str) -> Response:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    rows, _counts = _story_rows(document_id, record)
    return _attachment(workshop_outputs.user_stories_csv(rows), f"User stories - {_export_stem(record)}.csv",
                       "text/csv; charset=utf-8")


@app.get("/api/rfps/{document_id}/user-stories.docx")
def export_user_stories_docx(document_id: str) -> Response:
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    rows, _counts = _story_rows(document_id, record)
    content = workshop_outputs.user_stories_docx(rows, title=_export_stem(record), template=_template()[0])
    return _attachment(content, f"User stories - {_export_stem(record)}.docx", DOCX_TYPE)


XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _compliance_rows(document_id: str) -> list[list]:
    """The compliance matrix from the current reviewed rows (rejected rows left out), names restored."""
    requirements = storage.list_requirements(document_id)
    items = [item for item in storage.list_comparison_items(document_id) if not effort_estimate.is_excluded(item)]
    return proposal.compliance_rows(items, requirements_extraction.list_statements(requirements),
                                    _all_placeholders(document_id), _app_names())


@app.get("/api/rfps/{document_id}/compliance-matrix.xlsx")
def export_compliance_matrix(document_id: str) -> Response:
    """The requirement compliance matrix (the RFP's bidder response list) as Excel, sent with the proposal."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    content = proposal.compliance_xlsx(_compliance_rows(document_id), title=_export_stem(record))
    return _attachment(content, f"Compliance matrix - {_export_stem(record)}.xlsx", XLSX_TYPE)


OUTCOME_LABELS = {"confirmed": "Confirmed", "assumed": "Assumed", "open": "Not reviewed yet"}
CHANGE_LABELS = {"pending": "Not reviewed yet", "approved": "Accepted", "rejected": "Rejected"}
FINDING_LABELS = {"confirmed": "Confirmed", "changed": "Changed", "removed": "Removed", "new": "New need"}


@app.get("/api/rfps/{document_id}/workshop-report.docx")
def export_workshop_report(document_id: str) -> Response:
    """The workshop report with original names restored (a local document for the consultant and the client)."""
    view = _workshop_view(document_id)
    record, replacements = view["record"], view["replacements"]
    review = _workshop_review(record)
    changes = _changes_view(document_id, view)
    rows = workshop_review.answer_review_rows(view["questions"], review["answers"])
    answers, assumptions = [], []
    for row in rows:
        decision = row["review"]
        approved = decision["status"] == "approved"
        outcome = ("confirmed" if decision["answer"] else "assumed") if approved else "open"
        text = (decision["answer"] or decision["assumption"]) if approved else ""
        answers.append({"question_id": row["question_id"], "topic": row["topic"], "question": row["local_question"],
                        "outcome": OUTCOME_LABELS[outcome], "text": _restore(text, replacements)})
        if approved and decision["assumption"]:
            assumptions.append(_restore(decision["assumption"], replacements))
    report = {
        "title": _export_stem(record),
        "transcripts": [{"title": t["title"], "meeting_date": t["meeting_date"], "segments": t["segments"],
                         "summary": t["summary"]} for t in changes["transcripts"]],
        "answers": answers,
        "changes": [{"type": FINDING_LABELS[row["type"]], "requirement": row.get("requirement_id") or "New",
                     "rfp_says": row["local"]["rfp_says"] or row["local"]["requirement_text"],
                     "workshop_says": row["local"]["workshop_says"] or row["local"]["proposed_text"],
                     "decision": CHANGE_LABELS.get(row["review"]["status"], row["review"]["status"])}
                    for row in changes["findings"] if row["type"] != "confirmed"],
        "contradictions": [{"subject": _restore(c.get("label"), replacements),
                            "summary": _restore(c.get("summary"), replacements)}
                           for c in (record.get("workshop_conflicts") or {}).get("conflicts") or []],
        "assumptions": assumptions,
        "compliance": _compliance_rows(document_id),
    }
    content = workshop_outputs.workshop_report_docx(report, template=_template()[0])
    return _attachment(content, f"Workshop report - {_export_stem(record)}.docx", DOCX_TYPE)


# --- Phase 2: update fit-gap and estimate for what the workshops changed ----------------------------------------

def _refresh_state(item: dict, countries: list[str]) -> str:
    """The next step an item needs: search, classify, fit (review), estimate, hours (review) or done."""
    if effort_estimate.is_excluded(item):
        return "done"
    if item.get("search_key") != _search_key(item, countries):
        return "search"
    classification = item.get("classification")
    if not classification or classification.get("key") != odoo_classify.classification_key(item):
        return "classify"
    if (item.get("classification_review") or {}).get("status", "pending_review") == "pending_review":
        return "fit"
    if effort_estimate.item_fit(item) not in effort_estimate.ESTIMABLE_FITS:
        return "done"
    estimate = item.get("estimate")
    if not estimate or estimate.get("key") != effort_estimate.estimate_key(item):
        return "estimate"
    if (item.get("estimate_review") or {}).get("status", "pending_review") == "pending_review":
        return "hours"
    return "done"


def _workshop_reason(item: dict) -> str:
    if str(item.get("source_reference") or "").startswith("Workshop"):
        return "New in a workshop"
    if item.get("workshop_update"):
        return "Changed in a workshop"
    if item.get("clarifications"):
        return "Client answer added"
    return ""


def run_workshop_refresh_job(job_id: str, document_id: str) -> None:
    """Search, then classify, only the items the workshops made out of date, as the phase-1 jobs do (their results
    show in phase 1 too). The fit decisions and the estimate follow in the phase-2 tab."""
    try:
        storage.update_job(job_id, status="running", progress=0, total=2,
                           message="Step 1 of 2: searching the Odoo documentation for the changed requirements")
        for step, (kind, runner, label) in enumerate(
                ((SEARCH_JOB, run_odoo_search_job, "search"), (CLASSIFY_JOB, run_classify_job, "classification"))):
            if step:
                storage.update_job(job_id, progress=1, message="Step 2 of 2: classifying the changed requirements")
            sub_job, _created = storage.start_job(document_id, kind, 0)
            runner(str(sub_job["id"]), document_id)
            finished = storage.get_job(str(sub_job["id"])) or {}
            if finished.get("status") != "succeeded":
                storage.update_job(job_id, status="failed",
                                   message=f"The {label} failed: {finished.get('message') or 'see the API logs'}")
                return
        countries = _client_countries(storage.get_document(document_id))
        states: dict[str, int] = {}
        for item in storage.list_comparison_items(document_id):
            state = _refresh_state(item, countries)
            states[state] = states.get(state, 0) + 1
        storage.update_job(job_id, status="succeeded", progress=2, message="Evidence and fit updated",
                           result={"states": states})
    except Exception as error:  # Background work must always end in a recorded state.
        logger.exception("Workshop refresh job %s failed", job_id)
        storage.update_job(job_id, status="failed", message=_job_error_message(error, "updating the fit-gap"))


@app.post("/api/rfps/{document_id}/workshop-refresh", status_code=202)
def start_workshop_refresh(document_id: str, background_tasks: BackgroundTasks) -> dict[str, object]:
    if not storage.get_document(document_id):
        raise HTTPException(status_code=404, detail="RFP not found.")
    if not llm.api_key():
        raise HTTPException(status_code=503, detail=_not_configured())
    if not storage.list_comparison_items(document_id):
        raise HTTPException(status_code=422, detail="There are no comparison items yet.")
    _ensure_no_other_job(document_id, WORKSHOP_REFRESH_JOB)
    _ensure_no_workshop_job(document_id)
    job, created = storage.start_job(document_id, WORKSHOP_REFRESH_JOB, 2)
    if created:
        background_tasks.add_task(run_workshop_refresh_job, str(job["id"]), document_id)
    return {**_job_public(job), "created": created}


def _ensure_no_workshop_job(document_id: str) -> None:
    """Answer matching and requirement analysis change what the refresh would redo; wait for them."""
    for kind, name in ((WORKSHOP_ANSWERS_JOB, "answer matching"), (WORKSHOP_ANALYSIS_JOB, "workshop analysis")):
        job = storage.latest_job(document_id, kind)
        if job and job["status"] in ("queued", "running"):
            raise HTTPException(status_code=409, detail=f"Wait for the running {name} job to finish.")


@app.get("/api/rfps/{document_id}/workshop-refresh")
def read_workshop_refresh(document_id: str) -> dict[str, object]:
    """Items the workshops touched, and any item still waiting for a step, with the fit and hours from before the
    workshops next to the current ones. Names are restored for the local UI."""
    record = storage.get_document(document_id)
    if not record:
        raise HTTPException(status_code=404, detail="RFP not found.")
    countries = _client_countries(record)
    replacements = _all_placeholders(document_id)
    restore = lambda text: requirements_extraction.restore_redactions(text or "", replacements)  # noqa: E731
    items = storage.list_comparison_items(document_id)
    rows, counts = [], {state: 0 for state in ("search", "classify", "fit", "estimate", "hours", "done")}
    before_total = now_total = 0.0
    for item in items:
        state = _refresh_state(item, countries)
        reason = _workshop_reason(item)
        before = item.get("before_workshops")
        if state == "done" and not reason and not before:
            continue
        counts[state] += 1
        classification = item.get("classification") or {}
        review = item.get("classification_review") or {}
        estimate = item.get("estimate") or {}
        estimate_review = item.get("estimate_review") or {}
        hours = None
        if estimate and effort_estimate.item_fit(item) in effort_estimate.ESTIMABLE_FITS \
                and estimate.get("key") == effort_estimate.estimate_key(item):
            hours = round(effort_estimate.item_hours(item)[0], 1)
        if before and before.get("hours") is not None and hours is not None:
            before_total += before["hours"]
            now_total += hours
        rows.append({
            "id": item["id"], "requirement_id": item.get("requirement_id", ""),
            "text": restore(item.get("comparison_text")), "reason": reason, "state": state,
            "before_fit": (before or {}).get("fit"), "before_hours": (before or {}).get("hours"),
            "before_text": restore((before or {}).get("text")) if before and before.get("text") != item.get(
                "comparison_text") else "",
            "model_fit": classification.get("fit"), "fit": review.get("fit") or classification.get("fit"),
            "fit_decision": review.get("status", "pending_review") if classification else None,
            "fit_note": review.get("note", ""), "confidence": classification.get("confidence"),
            "rationale": restore(proposal.client_wording(classification.get("rationale", ""))),
            "gaps": restore("; ".join(classification.get("gaps") or [])),
            "flags": restore("; ".join(classification.get("flags") or [])),
            "expected_hours": estimate.get("expected_hours"), "hours": hours,
            "your_hours": estimate_review.get("hours"),
            "hours_decision": estimate_review.get("status", "pending_review") if estimate else None,
            "hours_note": estimate_review.get("note", ""),
            "estimate_flags": restore("; ".join(estimate.get("flags") or [])),
        })
    order = {"search": 0, "classify": 1, "fit": 2, "estimate": 3, "hours": 4, "done": 5}
    rows.sort(key=lambda row: (order[row["state"]], str(row["requirement_id"])))
    summary = _estimate_summary(record, items)
    return {"rows": rows, "counts": counts, "compared_hours": {"before": round(before_total, 1),
                                                               "now": round(now_total, 1)},
            "total_hours": (summary or {}).get("total_hours")}
