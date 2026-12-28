"""Streamlit UI for the RFP intake API."""

import hashlib
import math
import re
import os

import requests
import streamlit as st


API_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
MAX_FILE_MB = int(os.environ.get("RFP_MAX_UPLOAD_MB", "100"))
REVIEW_STATUSES = ["pending_review", "approved", "rejected"]


def escape_html(value: str) -> str:
    """Escape references rendered in the small HTML style block."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def nullable(value):
    return None if value is None or str(value).strip() == "" else str(value).strip()


def error_detail(response: requests.Response, fallback: str) -> str:
    try:
        return response.json().get("detail", fallback)
    except ValueError:
        return fallback


def review_update(item: dict, **changes) -> dict:
    """Build a PUT payload row from a saved item, with optional changes."""
    return {
        "id": item["id"],
        "requirement_text": item["requirement_text"],
        "record_kind": item["record_kind"],
        "requirement_type": item.get("requirement_type"),
        "module": item.get("module"),
        "priority": item.get("priority"),
        "derived_requirement": item.get("derived_requirement"),
        "review_status": item.get("review_status", "pending_review"),
        **changes,
    }


def save_updates(document_id: str, updates: list[dict]) -> bool:
    try:
        saved = requests.put(f"{API_URL}/api/rfps/{document_id}/requirements", json=updates, timeout=30)
    except requests.RequestException as error:
        st.error(f"Could not save the review: {error}")
        return False
    if saved.status_code >= 400:
        st.error(error_detail(saved, "Could not save the review."))
        return False
    st.success(f"Saved {saved.json()['updated']} item(s).")
    return True


def render_extraction_controls(document_id: str, groq_configured: bool, replace_existing: bool) -> None:
    preview_key = f"redacted-preview-{document_id}"
    keep_input = st.text_input(
        "Never mask these terms (comma-separated)",
        key=f"keep-terms-{document_id}-{replace_existing}",
        help="For product names or business terms that were masked by mistake, e.g. a legacy system name. "
             "Rebuild the preview after changing this.",
    )
    keep_terms = [term.strip() for term in keep_input.split(",") if term.strip()]
    if st.button(
        "Prepare a new redacted preview" if replace_existing else "Prepare locally redacted preview",
        key=f"prepare-preview-{document_id}-{replace_existing}",
    ):
        try:
            preview_response = requests.get(
                f"{API_URL}/api/rfps/{document_id}/requirements/redacted-preview",
                params={"keep": keep_terms},
                timeout=120,
            )
            if preview_response.status_code >= 400:
                st.error(error_detail(preview_response, "Could not redact the source text."))
            else:
                # The extraction must use the same keep list as the preview the consultant approved.
                st.session_state[preview_key] = {**preview_response.json(), "keep_terms": keep_terms}
        except requests.RequestException as error:
            st.error(f"Could not prepare the redacted preview: {error}")

    preview = st.session_state.get(preview_key)
    if not preview:
        return
    redactions = preview.get("redactions", [])
    kept_terms = preview.get("kept_terms", [])
    st.caption(
        f"{len(redactions)} name(s) and contact(s) masked locally. {len(kept_terms)} capitalised term(s) were kept because "
        "they read as ordinary business vocabulary. Check both lists before sending."
    )
    col_masked, col_kept = st.columns(2)
    with col_masked.expander(f"Masked ({len(redactions)})"):
        st.dataframe(redactions, hide_index=True, width="stretch")
    with col_kept.expander(f"Kept as business terms ({len(kept_terms)})"):
        st.write(", ".join(kept_terms) or "None")

    with st.expander("Review the text that will be sent", expanded=True):
        st.caption(
            "Edit this text to remove anything personal that was missed. The edited text below is exactly "
            f"what {LLM_NAME} receives. Keep the [SOURCE_INDEX=...] marker lines unchanged."
        )
        approved_text = st.text_area(
            "Text to send",
            value=preview["redacted_text"],
            height=360,
            key=f"preview-text-{document_id}",
        )
        consent_version = hashlib.sha256(approved_text.encode("utf-8")).hexdigest()[:12]
        consent = st.checkbox(
            f"I reviewed this exact text and approve sending it to {LLM_NAME} for requirement extraction.",
            key=f"redaction-consent-{document_id}-{consent_version}",
        )
        if not groq_configured:
            st.info(f"Add {LLM_KEY} to the local .env file, then recreate the API container to enable extraction.")
        if st.button(
            "Replace the current items" if replace_existing else "Extract requirements",
            disabled=not (consent and groq_configured),
            key=f"extract-requirements-{document_id}-{replace_existing}",
        ):
            try:
                with st.spinner(f"Extracting with {LLM_NAME}. Long RFPs take several minutes\u2026"):
                    result = requests.post(
                        f"{API_URL}/api/rfps/{document_id}/requirements/extract",
                        json={
                            "approved_text": approved_text,
                            "replace_existing": replace_existing,
                            "keep_terms": preview.get("keep_terms", []),
                        },
                        timeout=(5, 1800),
                    )
                if result.status_code >= 400:
                    st.error(error_detail(result, "Requirement extraction failed."))
                else:
                    st.session_state.pop(preview_key, None)
                    payload = result.json()
                    st.success(f"Created {len(payload['items'])} item(s). Review each before approval.")
                    st.rerun()
            except requests.RequestException as error:
                st.error(f"Could not extract requirements: {error}")


def render_review_table(document_id: str, payload: dict) -> None:
    items = payload["items"]
    record_kinds = payload["record_kinds"]
    comparable = set(payload["comparable_kinds"])
    counts = payload["kind_counts"]
    known_kinds = [*record_kinds, *payload["review_only_kinds"]]
    # Items from older extractions may carry labels outside the current list; show them so they
    # can be re-labelled rather than silently hidden.
    all_kinds = [*known_kinds, *sorted(kind for kind in counts if kind not in known_kinds)]
    st.caption(" \u00b7 ".join(f"{kind}: {counts[kind]}" for kind in all_kinds if counts.get(kind)))
    with st.expander("What the kinds mean"):
        for kind, description in record_kinds.items():
            st.markdown(f"**{kind}**: {description}")
        st.markdown("**possible_coverage_gap**: text the model thinks it may have missed. Set a kind or reject it.")
        st.markdown("**unclassified**: the model used a label outside this list. Set a kind.")

    pending_comparable = [
        item for item in items
        if item.get("record_kind") in comparable and item.get("review_status", "pending_review") == "pending_review"
    ]
    blocked = [
        item for item in pending_comparable
        if item["record_kind"] == "pain_point" and not (item.get("derived_requirement") or "").strip()
    ]
    if pending_comparable and st.button(
        f"Approve all {len(pending_comparable) - len(blocked)} pending requirements and pain points",
        key=f"bulk-approve-{document_id}",
        help="Pain points without a derived requirement are skipped.",
    ):
        updates = [review_update(item, review_status="approved") for item in pending_comparable if item not in blocked]
        if save_updates(document_id, updates):
            st.rerun()

    selected_kinds = st.multiselect(
        "Show kinds",
        all_kinds,
        default=[kind for kind in all_kinds if counts.get(kind)],
        key=f"kind-filter-{document_id}",
    )
    visible = [item for item in items if item.get("record_kind") in selected_kinds]
    rows = [
        {
            "id": item["id"],
            "ID": item["requirement_id"],
            "Kind": item["record_kind"],
            "Type": item.get("requirement_type") or "",
            "Module / section": item.get("module") or "",
            "RFP wording (as sent to the LLM)": item["requirement_text"],
            "Derived requirement (pain points)": item.get("derived_requirement") or "",
            "Local wording (names restored)": item.get("local_text") or item["requirement_text"],
            "Source": item.get("source_reference", "Document"),
            "Flags": "; ".join(item.get("review_flags") or []),
            "Confidence": item.get("confidence"),
            "Review status": item.get("review_status", "pending_review"),
        }
        for item in visible
    ]
    filter_key = hashlib.sha256("|".join(sorted(selected_kinds)).encode()).hexdigest()[:8]
    edited = st.data_editor(
        rows,
        hide_index=True,
        width="stretch",
        key=f"requirements-editor-{document_id}-{filter_key}",
        column_config={
            "id": None,
            "ID": st.column_config.TextColumn(disabled=True, width="small"),
            "Kind": st.column_config.SelectboxColumn(options=all_kinds, required=True, width="medium"),
            "Type": st.column_config.SelectboxColumn(options=["", *payload["requirement_types"]], width="small"),
            "Module / section": st.column_config.TextColumn(width="medium"),
            "RFP wording (as sent to the LLM)": st.column_config.TextColumn(width="large", required=True),
            "Derived requirement (pain points)": st.column_config.TextColumn(width="large"),
            "Local wording (names restored)": st.column_config.TextColumn(disabled=True, width="large"),
            "Source": st.column_config.TextColumn(disabled=True, width="small"),
            "Flags": st.column_config.TextColumn(disabled=True, width="medium"),
            "Confidence": st.column_config.NumberColumn(disabled=True, format="%.2f", width="small"),
            "Review status": st.column_config.SelectboxColumn(options=REVIEW_STATUSES, required=True),
        },
    )
    approved = sum(item.get("review_status") == "approved" for item in items if item.get("record_kind") in comparable)
    total = sum(item.get("record_kind") in comparable for item in items)
    st.info(f"{approved}/{total} requirements and pain points approved. Only approved ones are compared with Odoo.")

    if st.button("Save review", key=f"save-requirements-{document_id}"):
        if hasattr(edited, "to_dict"):
            edited = edited.to_dict("records")
        by_id = {item["id"]: item for item in items}
        updates = [
            review_update(
                by_id[row["id"]],
                requirement_text=row["RFP wording (as sent to the LLM)"],
                record_kind=row["Kind"],
                requirement_type=nullable(row["Type"]),
                module=nullable(row["Module / section"]),
                derived_requirement=nullable(row["Derived requirement (pain points)"]),
                review_status=row["Review status"],
            )
            for row in edited
        ]
        if save_updates(document_id, updates):
            st.rerun()


def render_missed_items(document_id: str, payload: dict) -> None:
    unverified = payload.get("unverified_passages") or []
    if unverified:
        with st.expander(f"Model output not found word-for-word in the RFP ({len(unverified)})"):
            st.caption(
                "These were left out because their wording does not appear in the RFP. If one reflects a real "
                "ask, add it below using the RFP's exact wording."
            )
            for passage in unverified:
                st.markdown(f"- {passage}")

    with st.expander("Add a missed item"):
        with st.form(f"manual-item-{document_id}", clear_on_submit=True):
            text = st.text_area("RFP wording", help="Copy the wording from the RFP. Do not include personal names.")
            col_kind, col_type = st.columns(2)
            kind = col_kind.selectbox("Kind", list(payload["record_kinds"]))
            requirement_type = col_type.selectbox("Type", ["", *payload["requirement_types"]])
            module = st.text_input("Module / section")
            derived = st.text_input("Derived requirement (pain points only)")
            reference = st.text_input("Source (page or section)", value="Added by consultant")
            if st.form_submit_button("Add item"):
                try:
                    response = requests.post(
                        f"{API_URL}/api/rfps/{document_id}/requirements/manual",
                        json={
                            "requirement_text": text,
                            "record_kind": kind,
                            "requirement_type": nullable(requirement_type),
                            "module": nullable(module),
                            "derived_requirement": nullable(derived),
                            "source_reference": reference or "Added by consultant",
                        },
                        timeout=15,
                    )
                    if response.status_code >= 400:
                        st.error(error_detail(response, "Could not add the item."))
                    else:
                        st.success(f"Added {response.json()['requirement_id']}.")
                        st.rerun()
                except requests.RequestException as error:
                    st.error(f"Could not add the item: {error}")


STATUS_LABELS = {
    "strong_match": "Strong match",
    "possible_match": "Possible match",
    "weak_match": "Weak match",
    "no_match": "No match",
}


def render_search_settings(document_id: str) -> None:
    try:
        response = requests.get(f"{API_URL}/api/rfps/{document_id}/search-settings", timeout=30)
        response.raise_for_status()
        settings = response.json()
    except requests.RequestException as error:
        st.error(f"Could not load search settings: {error}")
        return
    if settings["embedded_chunks"] < settings["total_chunks"]:
        st.warning(
            f"The documentation index is incomplete: {settings['embedded_chunks']:,} of "
            f"{settings['total_chunks']:,} passages have embeddings. Semantic search only covers those until "
            "`python -m api.odoo_docs_embed` finishes."
        )
    notes = []
    if not settings["rewrite_enabled"]:
        notes.append(f"query rewriting is off (no {LLM_KEY})")
    if not settings["rerank_enabled"]:
        notes.append("reranking is off (no COHERE_API_KEY)")
    if notes:
        st.caption("Note: " + "; ".join(notes) + ".")

    detected = ", ".join(settings["detected"]) or "none"
    countries = st.multiselect(
        "Client countries for localisation docs",
        settings["available"],
        default=settings["countries"],
        key=f"countries-{document_id}",
        help="Country-specific pages (tax, payroll, e-invoicing) are only searched for these countries. "
             f"Detected from the RFP text: {detected}.",
    )
    if sorted(countries) != sorted(settings["countries"]) or not settings["saved"]:
        if st.button("Save countries", key=f"save-countries-{document_id}"):
            saved = requests.put(
                f"{API_URL}/api/rfps/{document_id}/search-settings", json={"countries": countries}, timeout=15
            )
            if saved.status_code >= 400:
                st.error(error_detail(saved, "Could not save the countries."))
            else:
                st.rerun()


JOB_LABELS = {"odoo_search": "search", "odoo_classify": "classification", "effort_estimate": "estimate",
              "proposal": "proposal draft"}
FIT_LABELS = {
    "standard": "Standard",
    "configuration": "Configuration",
    "partial": "Partial fit",
    "custom": "Custom development",
    "third_party": "Third-party",
    "not_software": "Not software",
    "needs_review": "Needs review",
}


def start_job(document_id: str, path: str, kind: str, redo_all: bool, **params: str) -> None:
    try:
        started = requests.post(
            f"{API_URL}/api/rfps/{document_id}/comparison-items/{path}",
            params={"all": "true" if redo_all else "false", **params},
            timeout=30,
        )
    except requests.RequestException as error:
        st.error(f"Could not start the {JOB_LABELS[kind]}: {error}")
        return
    if started.status_code >= 400:
        st.error(error_detail(started, f"Could not start the {JOB_LABELS[kind]}."))
        return
    job = started.json()
    st.session_state[f"job-seen-{document_id}-{kind}"] = job["id"]
    if not job["created"]:
        st.info(f"A {JOB_LABELS[kind]} is already running for this RFP.")


@st.fragment(run_every=3)
def render_job(document_id: str, kind: str) -> None:
    """Poll the latest job of this kind; refresh the whole page once when it finishes."""
    try:
        job = requests.get(
            f"{API_URL}/api/rfps/{document_id}/jobs/latest", params={"kind": kind}, timeout=10
        ).json()
    except (requests.RequestException, ValueError):
        return
    if not job:
        return
    label = JOB_LABELS[kind]
    seen_key = f"job-seen-{document_id}-{kind}"
    if job["status"] in ("queued", "running"):
        st.session_state[seen_key] = job["id"]
        total = max(job["total"], 1)
        st.progress(min(job["progress"] / total, 1.0), text=job["message"] or "Working\u2026")
        return
    if st.session_state.get(seen_key) == job["id"]:
        # The job finished while this page was open: reload results once.
        st.session_state.pop(seen_key)
        st.rerun(scope="app")
    if job["status"] == "failed":
        st.error(f"Last {label} failed: {job['message']}")
        return
    result = job.get("result") or {}
    finished = job["updated_at"][:16].replace("T", " ")
    if kind == "odoo_search":
        counts = result.get("status_counts") or {}
        summary = ", ".join(f"{STATUS_LABELS.get(key, key)}: {count}" for key, count in counts.items())
        st.caption(
            f"Last search finished {finished} UTC for {job['total']} item(s). {summary or 'Nothing new to search.'} "
            f"Countries: {', '.join(result.get('countries') or []) or 'none'}."
        )
    elif kind == "proposal":
        st.caption(
            f"Last draft finished {finished} UTC: {result.get('sections', 0)} section(s), "
            f"{result.get('written', 0)} written now, {result.get('reused', 0)} reused unchanged, "
            f"{result.get('review_notes', 0)} review note(s). Outline from "
            f"{'the RFP' if result.get('outline_source') == 'rfp' else 'the standard template'}."
        )
    elif kind == "effort_estimate":
        parts = []
        if result.get("part", "all") == "all":
            parts.append(f"{result.get('estimated', 0)} item(s) estimated, {result.get('flagged', 0)} flagged, "
                         f"{result.get('with_references', 0)} with past approved references.")
        if result.get("goals"):
            parts.append(f"{result['goals']} read as business goals rather than work; see their flags.")
        redone = result.get("app_setup_redone")
        if redone:
            # Older jobs stored True instead of a count.
            parts.append(f"Base setup estimated for {result.get('apps', 0) if redone is True else redone} app(s).")
        if result.get("apps_missing"):
            parts.append(f"{result['apps_missing']} app(s) still have no base-setup estimate.")
        if result.get("questions") is not None:
            parts.append(f"{result.get('questions_from', 0)} client question(s) merged into {result['questions']}.")
        st.caption(f"Last estimate run finished {finished} UTC: " + (" ".join(parts) or "nothing needed redoing."))
    else:
        counts = result.get("fit_counts") or {}
        summary = ", ".join(f"{FIT_LABELS.get(key, key)}: {count}" for key, count in counts.items())
        st.caption(
            f"Last classification finished {finished} UTC for {job['total']} item(s). "
            f"{summary or 'Nothing new to classify.'} "
            f"{result.get('downgraded', 0)} verdict(s) were downgraded to Needs review for lack of a verifiable quote."
        )
    for note in result.get("notes") or []:
        st.caption(note)


def short_title(title: str) -> str:
    """Drop the documentation suffix, e.g. " \u2014 Odoo 20.0 documentation"."""
    return re.sub(r"\s+\u2014\s+Odoo\s+[\w.]+\s+documentation$", "", title or "")


def render_evidence(document_id: str, items: list[dict]) -> None:
    rows = []
    for item in items:
        top = (item.get("odoo_evidence") or [{}])[0]
        rows.append({
            "ID": item.get("requirement_id") or item.get("source_requirement_id"),
            "Requirement": item["comparison_text"],
            "Module": item.get("module") or "",
            "Status": STATUS_LABELS.get(item.get("comparison_status"), item.get("comparison_status") or "Not searched"),
            "Top app": top.get("app") or top.get("doc_area") or "",
            "Top passage": short_title(top.get("title", "")),
            "Score": top.get("rerank_score") if top.get("rerank_score") is not None else top.get("semantic_score"),
            "Suggested apps": ", ".join(item.get("candidate_apps") or []),
            "Link": top.get("source_url") or None,
        })
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Requirement": st.column_config.TextColumn(width="large"),
            "Score": st.column_config.NumberColumn(format="%.2f", width="small"),
            "Link": st.column_config.LinkColumn(display_text="Open"),
        },
    )
    searched = [item for item in items if item.get("odoo_evidence")]
    if not searched:
        return
    labels = {f"{item.get('requirement_id', '')} \u00b7 {item['comparison_text'][:90]}": item for item in searched}
    choice = st.selectbox("Inspect evidence for", list(labels), key=f"evidence-item-{document_id}")
    item = labels[choice]
    if item.get("comparison_kind") == "pain_point":
        st.caption(f"Pain point in the RFP: {item.get('source_text', '')}")
    st.caption("Searched as: " + " | ".join(item.get("search_queries") or []))
    classification = item.get("classification")
    if classification:
        review = item.get("classification_review") or {}
        fit = review.get("fit") or classification["fit"]
        decided = review.get("status", "pending_review").replace("_", " ")
        st.markdown(f"**Verdict: {FIT_LABELS.get(fit, fit)}** ({decided}). {classification.get('rationale', '')}")
        for citation in classification.get("citations") or []:
            st.markdown(f"> \u201c{citation['quote']}\u201d  \n> \u2014 passage {citation['passage']}, "
                        f"[{short_title(citation.get('title') or '')}]({citation.get('source_url')})")
        for label, key in (("Gaps", "gaps"), ("Assumptions", "assumptions"), ("Checks", "flags")):
            if classification.get(key):
                st.caption(f"{label}: " + "; ".join(classification[key]))
    for rank, evidence in enumerate(item["odoo_evidence"], start=1):
        score = evidence.get("rerank_score")
        score_text = f"relevance {score:.2f}" if score is not None else f"similarity {evidence.get('semantic_score') or 0:.2f}"
        where = " > ".join(evidence.get("heading_path") or [])
        with st.expander(f"{rank}. {evidence['title']} \u00b7 {evidence.get('app') or evidence.get('doc_area')} \u00b7 {score_text}"):
            st.markdown(f"[{evidence['source_url']}]({evidence['source_url']})" + (f"  \n{where}" if where else ""))
            st.text(evidence["excerpt"][:2000])


def render_comparison(document_id: str) -> list[dict] | None:
    st.caption("Copies the approved requirements and pain points into the comparison list. No LLM call is made.")
    if st.button("Prepare Odoo comparison items", key=f"prepare-comparison-{document_id}"):
        try:
            prepared = requests.post(f"{API_URL}/api/rfps/{document_id}/comparison-items/prepare", timeout=(5, 120))
            if prepared.status_code >= 400:
                st.error(error_detail(prepared, "Could not prepare comparison items."))
            else:
                result = prepared.json()
                message = f"Prepared {result['count']} approved item(s)."
                if result.get("awaiting_approval"):
                    message += f" {result['awaiting_approval']} more are still pending review."
                st.success(message)
                st.rerun()
        except requests.RequestException as error:
            st.error(f"Could not prepare comparison items: {error}")

    try:
        comparison_response = requests.get(f"{API_URL}/api/rfps/{document_id}/comparison-items", timeout=15)
        comparison_response.raise_for_status()
        comparison_items = comparison_response.json()["items"]
    except requests.RequestException as error:
        st.error(f"Could not load comparison items: {error}")
        return None
    if not comparison_items:
        return None

    render_search_settings(document_id)
    st.caption(
        "Each requirement is rewritten into Odoo terminology, searched by meaning and by keyword, and the best "
        "passages are reranked. The results are evidence for review, not a decision on standard vs custom."
    )
    col_button, col_option = st.columns([1, 3])
    redo = col_option.checkbox(
        "Search all items again (otherwise only new or changed ones)", key=f"search-all-{document_id}"
    )
    if col_button.button("Search Odoo documentation", key=f"search-odoo-{document_id}"):
        start_job(document_id, "search-odoo", "odoo_search", redo)
    render_job(document_id, "odoo_search")
    render_evidence(document_id, comparison_items)
    return comparison_items


def render_classification(document_id: str, items: list[dict]) -> None:
    searched = [item for item in items if item.get("search_key")]
    if not searched:
        st.caption("Search the Odoo documentation first.")
        return
    st.caption(
        "Each requirement is judged only from its evidence passages. A Standard, Configuration or Partial verdict "
        "must quote a passage; quotes are checked word for word and unverifiable verdicts become Needs review. "
        "Review every row. Approved: your Fit is used. To correct a verdict, change Fit, write the reason in Note "
        "(it replaces the model's rationale in the proposal and the estimate) and approve. "
        "Rejected: the row is left out of the estimate and the proposal (use it for goals or items that are "
        "not real requirements)."
    )
    col_button, col_option = st.columns([1, 3])
    redo = col_option.checkbox(
        "Classify all items again (otherwise only new or changed ones)", key=f"classify-all-{document_id}"
    )
    if col_button.button("Classify requirements", key=f"classify-{document_id}"):
        start_job(document_id, "classify", "odoo_classify", redo)
    render_job(document_id, "odoo_classify")

    classified = [item for item in items if item.get("classification")]
    if not classified:
        return
    stale = [item for item in classified if item.get("classification_stale")]
    if stale:
        st.warning(f"{len(stale)} classification(s) predate the current evidence. Classify again to refresh them.")
    approved = [item for item in classified if (item.get("classification_review") or {}).get("status") == "approved"]
    counts: dict[str, int] = {}
    for item in approved:
        # The consultant's approved fit is the decision; fit_status is only a copy of it.
        fit = (item.get("classification_review") or {}).get("fit") or item.get("fit_status") \
            or item["classification"].get("fit") or "needs_review"
        counts[fit] = counts.get(fit, 0) + 1
    st.info(
        f"{len(approved)}/{len(classified)} classifications approved. "
        + (", ".join(f"{FIT_LABELS.get(fit, fit)}: {count}" for fit, count in counts.items()) if counts else "")
    )

    def review_payload(item: dict, **changes) -> dict:
        review = item.get("classification_review") or {}
        return {"id": item["id"], "fit": review.get("fit") or item["classification"]["fit"],
                "status": review.get("status", "pending_review"), "note": review.get("note", ""),
                "apps": review.get("apps"), **changes}

    confident = [
        item for item in classified
        if (item.get("classification_review") or {}).get("status", "pending_review") == "pending_review"
        and not item.get("classification_stale")
        and item["classification"]["fit"] != "needs_review"
        and not item["classification"].get("flags")
        and item["classification"].get("confidence", 0) >= 0.8
    ]
    if confident and st.button(
        f"Approve {len(confident)} pending verdict(s) with confidence \u2265 0.8 and no flags",
        key=f"bulk-approve-fit-{document_id}",
    ):
        saved = requests.put(
            f"{API_URL}/api/rfps/{document_id}/comparison-items/review",
            json=[review_payload(item, status="approved") for item in confident], timeout=30,
        )
        if saved.status_code >= 400:
            st.error(error_detail(saved, "Could not save the review."))
        else:
            st.rerun()

    rows = []
    for item in classified:
        classification = item["classification"]
        review = item.get("classification_review") or {}
        rows.append({
            "id": item["id"],
            "ID": item.get("requirement_id", ""),
            "Requirement": item["comparison_text"],
            "Model verdict": FIT_LABELS.get(classification["fit"], classification["fit"]),
            "Fit": review.get("fit") or classification["fit"],
            "Apps": ", ".join(review["apps"] if review.get("apps") is not None else classification.get("apps") or []),
            "Edition": classification.get("edition", "unknown"),
            "Confidence": classification.get("confidence"),
            "Rationale": classification.get("rationale", ""),
            "Gaps": "; ".join(classification.get("gaps") or []),
            "Flags": "; ".join(classification.get("flags") or []) + (" [stale]" if item.get("classification_stale") else ""),
            "Decision": review.get("status", "pending_review"),
            "Note": review.get("note", ""),
        })
    edited = st.data_editor(
        rows,
        hide_index=True,
        width="stretch",
        key=f"classification-editor-{document_id}",
        column_config={
            "id": None,
            "ID": st.column_config.TextColumn(disabled=True, width="small"),
            "Requirement": st.column_config.TextColumn(disabled=True, width="large"),
            "Model verdict": st.column_config.TextColumn(disabled=True, width="small"),
            "Fit": st.column_config.SelectboxColumn(options=list(FIT_LABELS), required=True, width="small"),
            "Apps": st.column_config.TextColumn(
                width="small",
                help="Odoo apps that answer this row, comma-separated app identifiers (for example quality, "
                     "maintenance, field_service). Used for the matrix, the modules chapter and the estimate.",
            ),
            "Edition": st.column_config.TextColumn(disabled=True, width="small"),
            "Confidence": st.column_config.NumberColumn(disabled=True, format="%.2f", width="small"),
            "Rationale": st.column_config.TextColumn(disabled=True, width="large"),
            "Gaps": st.column_config.TextColumn(disabled=True, width="medium"),
            "Flags": st.column_config.TextColumn(disabled=True, width="medium"),
            "Decision": st.column_config.SelectboxColumn(
                options=REVIEW_STATUSES, required=True, width="small",
                help="approved: use the Fit column. rejected: leave this row out of the estimate and proposal.",
            ),
            "Note": st.column_config.TextColumn(
                width="medium",
                help="On an approved row this replaces the remark in the proposal's requirements table, so the "
                     "client reads it. Required when you change the fit.",
            ),
        },
    )
    if st.button("Save classification review", key=f"save-classification-{document_id}"):
        if hasattr(edited, "to_dict"):
            edited = edited.to_dict("records")
        payload = [{"id": row["id"], "fit": row["Fit"], "status": row["Decision"], "note": row["Note"] or "",
                    "apps": [app.strip() for app in (row["Apps"] or "").split(",") if app.strip()]}
                   for row in edited]
        saved = requests.put(f"{API_URL}/api/rfps/{document_id}/comparison-items/review", json=payload, timeout=30)
        if saved.status_code >= 400:
            st.error(error_detail(saved, "Could not save the review."))
        else:
            st.success(f"Saved {saved.json()['updated']} decision(s).")
            st.rerun()


ALLOWANCE_LABELS = {
    "project_management": "Project management",
    "user_acceptance_testing": "User acceptance testing",
    "training": "Training",
    "go_live_support": "Go-live support",
}
ESTIMABLE_FITS = ("standard", "configuration", "partial", "custom", "third_party")


def approved_fit(item: dict) -> str | None:
    review = item.get("classification_review") or {}
    if not item.get("classification") or review.get("status") != "approved":
        return None
    return review.get("fit") or item["classification"]["fit"]


def put_json(path: str, payload, failure: str) -> bool:
    try:
        saved = requests.put(f"{API_URL}{path}", json=payload, timeout=30)
    except requests.RequestException as error:
        st.error(f"{failure} {error}")
        return False
    if saved.status_code >= 400:
        st.error(error_detail(saved, failure))
        return False
    return True


def render_estimate_settings(document_id: str, settings: dict) -> None:
    with st.expander("Project-wide allowances (percent of build hours)"):
        st.caption(
            "Project management, user acceptance testing, training and go-live support are not estimated per "
            "requirement. They are added as a share of the build hours. These are starting values: set them to "
            "what your team plans for this client."
        )
        allowances = dict(settings.get("allowances") or {})
        columns = st.columns(len(allowances) + 1)
        edited = {}
        for column, (name, percent) in zip(columns, allowances.items()):
            edited[name] = column.number_input(
                ALLOWANCE_LABELS.get(name, name.replace("_", " ").capitalize()), min_value=0.0, max_value=200.0,
                value=float(percent), step=1.0, key=f"allowance-{document_id}-{name}",
            )
        hours_per_day = columns[-1].number_input(
            "Hours per person-day", min_value=1.0, max_value=24.0, value=float(settings.get("hours_per_day") or 8),
            step=0.5, key=f"hours-per-day-{document_id}",
        )
        if st.button("Save allowances", key=f"save-allowances-{document_id}") and put_json(
            f"/api/rfps/{document_id}/estimate-settings",
            {**settings, "allowances": edited, "hours_per_day": hours_per_day},
            "Could not save the allowances.",
        ):
            st.rerun()


def render_estimate(document_id: str, items: list[dict]) -> None:
    eligible = [item for item in items if approved_fit(item) in ESTIMABLE_FITS]
    if not eligible:
        st.caption(
            "Approve classifications first. Items whose fit is Needs review or Not software are not estimated."
        )
        return
    st.caption(
        "Each approved requirement is broken into tasks with optimistic, likely and pessimistic hours. The expected "
        "hours use the PERT formula (low + 4 \u00d7 likely + high) \u00f7 6, and the 80% range comes from the spread. "
        "The base setup of each app is estimated once. Estimates you approve become references for similar "
        "requirements in later RFPs. Pricing is not calculated here."
    )
    try:
        response = requests.get(f"{API_URL}/api/rfps/{document_id}/estimate", timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        st.error(f"Could not load the estimate: {error}")
        return
    settings, summary = payload["settings"], payload["summary"]
    render_estimate_settings(document_id, settings)

    col_button, col_option = st.columns([1, 3])
    redo = col_option.checkbox(
        "Estimate all items again (otherwise only new or changed ones)", key=f"estimate-all-{document_id}"
    )
    if col_button.button("Estimate effort", key=f"estimate-{document_id}"):
        start_job(document_id, "estimate", "effort_estimate", redo)
    render_job(document_id, "effort_estimate")
    if payload.get("history_size"):
        st.caption(f"{payload['history_size']} approved estimate(s) are available as calibration references.")
    else:
        st.caption("No approved estimates yet. The first RFPs are estimated without references; "
                   "the estimates you approve calibrate later ones.")

    estimated = [item for item in items if item.get("estimate")]
    if not estimated:
        return
    counts = summary["counts"]
    low, high = summary["range_80"]
    metrics = st.columns(4)
    metrics[0].metric("Expected effort", f"{summary['total_hours']:,.0f} h")
    metrics[1].metric("Person-days", f"{summary['total_days']:,.1f}")
    metrics[2].metric("80% range", f"{low:,.0f}\u2013{high:,.0f} h")
    metrics[3].metric("Estimates approved", f"{counts.get('approved', 0)}/{counts['estimated'] + counts.get('rejected', 0)}")
    notes = []
    if counts.get("stale"):
        notes.append(f"{counts['stale']} estimate(s) predate a change in wording or fit; estimate again to refresh them.")
    if payload.get("app_setup_stale"):
        notes.append("The set of apps changed since the base setup was estimated; estimate again to refresh it.")
    if payload.get("app_setup_missing"):
        notes.append(f"{len(payload['app_setup_missing'])} app(s) have no base-setup estimate and count as 0 h: "
                     + ", ".join(payload["app_setup_missing"]) + ". Use Estimate effort (it asks only for these) "
                     "or enter your hours below.")
    goals = [item.get("requirement_id", "") for item in estimated if (item.get("estimate") or {}).get("goal")]
    if goals:
        notes.append(f"{len(goals)} row(s) read as business goals rather than work: {', '.join(goals)}. "
                     "Reject them in step 4 so they leave the estimate and the proposal's requirement table.")
    if counts.get("waiting_for_fit"):
        notes.append(f"{counts['waiting_for_fit']} classified item(s) are not in the total until their fit is approved.")
    if counts.get("not_estimated"):
        notes.append(f"{counts['not_estimated']} item(s) with an approved fit have no estimate yet.")
    if counts.get("excluded"):
        notes.append(f"{counts['excluded']} item(s) were rejected in the classification review and are left out.")
    if counts.get("not_estimable"):
        notes.append(f"{counts['not_estimable']} item(s) are Needs review or Not software and are not in the total.")
    for note in notes:
        st.warning(note)

    def review_payload(item: dict, **changes) -> dict:
        review = item.get("estimate_review") or {}
        return {"id": item["id"], "status": review.get("status", "pending_review"), "hours": review.get("hours"),
                "note": review.get("note", ""), **changes}

    clean = [
        item for item in estimated
        if (item.get("estimate_review") or {}).get("status", "pending_review") == "pending_review"
        and not item.get("estimate_stale") and not item["estimate"].get("flags")
    ]
    if clean and st.button(f"Approve {len(clean)} pending estimate(s) with no flags",
                           key=f"bulk-approve-estimate-{document_id}"):
        if put_json(f"/api/rfps/{document_id}/comparison-items/estimate-review",
                    [review_payload(item, status="approved") for item in clean], "Could not save the review."):
            st.rerun()

    rows = []
    for item in estimated:
        estimate = item["estimate"]
        review = item.get("estimate_review") or {}
        rows.append({
            "id": item["id"],
            "ID": item.get("requirement_id", ""),
            "Requirement": item["comparison_text"],
            "Fit": FIT_LABELS.get(estimate["fit"], estimate["fit"]),
            "Complexity": estimate.get("complexity", ""),
            "Low": estimate.get("low_hours"),
            "Expected": estimate.get("expected_hours"),
            "High": estimate.get("high_hours"),
            "Your hours": review.get("hours"),
            "Confidence": estimate.get("confidence"),
            "Flags": "; ".join(estimate.get("flags") or []) + (" [stale]" if item.get("estimate_stale") else ""),
            "Decision": review.get("status", "pending_review"),
            "Note": review.get("note", ""),
        })
    edited = st.data_editor(
        rows,
        hide_index=True,
        width="stretch",
        key=f"estimate-editor-{document_id}",
        column_config={
            "id": None,
            "ID": st.column_config.TextColumn(disabled=True, width="small"),
            "Requirement": st.column_config.TextColumn(disabled=True, width="large"),
            "Fit": st.column_config.TextColumn(disabled=True, width="small"),
            "Complexity": st.column_config.TextColumn(disabled=True, width="small"),
            "Low": st.column_config.NumberColumn(disabled=True, format="%.0f", width="small"),
            "Expected": st.column_config.NumberColumn(disabled=True, format="%.1f", width="small"),
            "High": st.column_config.NumberColumn(disabled=True, format="%.0f", width="small"),
            "Your hours": st.column_config.NumberColumn(
                min_value=0.0, format="%.1f", width="small",
                help="Leave empty to use the expected hours. Your figure is what later RFPs learn from.",
            ),
            "Confidence": st.column_config.NumberColumn(disabled=True, format="%.2f", width="small"),
            "Flags": st.column_config.TextColumn(disabled=True, width="medium"),
            "Decision": st.column_config.SelectboxColumn(options=REVIEW_STATUSES, required=True, width="small"),
            "Note": st.column_config.TextColumn(width="medium"),
        },
    )
    if st.button("Save estimate review", key=f"save-estimate-{document_id}"):
        if hasattr(edited, "to_dict"):
            edited = edited.to_dict("records")
        review_rows = []
        for row in edited:
            hours = row["Your hours"]
            hours = None if hours is None or (isinstance(hours, float) and math.isnan(hours)) else float(hours)
            review_rows.append({"id": row["id"], "status": row["Decision"], "hours": hours, "note": row["Note"] or ""})
        if put_json(f"/api/rfps/{document_id}/comparison-items/estimate-review", review_rows,
                    "Could not save the review."):
            st.success(f"Saved {len(review_rows)} decision(s).")
            st.rerun()

    labels = {f"{item.get('requirement_id', '')} \u00b7 {item['comparison_text'][:90]}": item for item in estimated}
    choice = st.selectbox("Inspect estimate for", list(labels), key=f"estimate-item-{document_id}")
    estimate = labels[choice]["estimate"]
    st.dataframe(
        [{"Activity": task["activity"].replace("_", " "), "Task": task.get("description", ""),
          "Low": task["low"], "Likely": task["likely"], "High": task["high"], "Expected": task["expected"]}
         for task in estimate.get("tasks") or []],
        hide_index=True, width="stretch",
    )
    for label, key in (("Size drivers", "drivers"), ("Assumptions", "assumptions"),
                       ("Questions for the client", "questions"), ("Checks", "flags")):
        if estimate.get(key):
            st.caption(f"{label}: " + "; ".join(estimate[key]))
    if estimate.get("references"):
        st.caption(f"Calibrated against {len(estimate['references'])} approved estimate(s) from earlier RFPs.")

    app_setup = payload.get("app_setup") or {}
    if app_setup:
        st.markdown("**Base setup per app** (counted once, not per requirement)")
        st.caption("An app is an Odoo module such as Accounting or Inventory. \u201cCovered by\u201d means the model "
                   "sees no separate setup work: it is a setting or feature that comes with that app or the platform.")
        if st.button("Re-estimate base setup only", key=f"redo-app-setup-{document_id}",
                     help="Asks again for every app's base setup; requirement estimates are kept."):
            start_job(document_id, "estimate", "effort_estimate", False, part="app_setup")
        overrides = settings.get("app_hours") or {}
        setup_rows = [
            {"App": app, "Expected": setup.get("expected_hours"), "Your hours": overrides.get(app),
             "Covered by": setup.get("covered_by") or "",
             "Size drivers": "; ".join(setup.get("drivers") or []),
             "Checks": "; ".join(setup.get("flags") or []),
             "Assumptions": "; ".join(setup.get("assumptions") or [])}
            for app, setup in sorted(app_setup.items())
        ]
        edited_setup = st.data_editor(
            setup_rows, hide_index=True, width="stretch", key=f"app-setup-editor-{document_id}",
            column_config={
                "App": st.column_config.TextColumn(disabled=True, width="small"),
                "Expected": st.column_config.NumberColumn(disabled=True, format="%.1f", width="small"),
                "Your hours": st.column_config.NumberColumn(min_value=0.0, format="%.1f", width="small"),
                "Covered by": st.column_config.TextColumn(disabled=True, width="small"),
                "Size drivers": st.column_config.TextColumn(disabled=True, width="large"),
                "Checks": st.column_config.TextColumn(disabled=True, width="medium"),
                "Assumptions": st.column_config.TextColumn(disabled=True, width="large"),
            },
        )
        if st.button("Save app setup hours", key=f"save-app-setup-{document_id}"):
            if hasattr(edited_setup, "to_dict"):
                edited_setup = edited_setup.to_dict("records")
            app_hours = {
                row["App"]: float(row["Your hours"]) for row in edited_setup
                if row["Your hours"] is not None and not (isinstance(row["Your hours"], float)
                                                           and math.isnan(row["Your hours"]))
            }
            if put_json(f"/api/rfps/{document_id}/estimate-settings", {**settings, "app_hours": app_hours},
                        "Could not save the app hours."):
                st.rerun()

    st.markdown("**How the total is built**")
    breakdown = [
        {"Part": "Requirements", "Hours": summary["requirements_hours"]},
        {"Part": "Base setup of apps", "Hours": summary["app_setup_hours"]},
        *({"Part": f"{ALLOWANCE_LABELS.get(row['name'], row['name'])} ({row['percent']:g}%)", "Hours": row["hours"]}
          for row in summary["allowances"]),
        {"Part": "Total", "Hours": summary["total_hours"]},
    ]
    col_parts, col_activity, col_fit = st.columns(3)
    col_parts.dataframe(breakdown, hide_index=True, width="stretch")
    col_activity.dataframe(
        [{"Activity": name.replace("_", " "), "Hours": hours} for name, hours in summary["by_activity"].items()],
        hide_index=True, width="stretch",
    )
    col_fit.dataframe(
        [{"Fit": FIT_LABELS.get(fit, fit), "Hours": hours} for fit, hours in summary["by_fit"].items()],
        hide_index=True, width="stretch",
    )
    if summary["client_questions"]:
        render_client_questions(document_id, summary)


def render_client_questions(document_id: str, summary: dict) -> None:
    raw = summary["client_questions"]
    merged = summary.get("merged_questions")
    title = (f"Questions for the client ({len(merged)}, merged from {len(raw)})" if merged
             else f"Questions for the client ({len(raw)}, not merged yet)")
    with st.expander(title, expanded=bool(merged)):
        if summary.get("merged_questions_stale"):
            st.warning("Estimates changed since the questions were merged; merge them again.")
        if st.button("Merge questions" if not merged else "Merge questions again", key=f"merge-q-{document_id}",
                     help=f"Merges overlapping questions into a short list by topic (one or two {LLM_NAME} requests). "
                          "This list goes into the proposal's clarifications section."):
            start_job(document_id, "estimate", "effort_estimate", False, part="questions")
        if merged:
            st.dataframe(
                [{"Topic": row["topic"], "Question": row["question"], "Relates to": ", ".join(row.get("about") or []),
                  "Merged from": row.get("merged_from", 1)} for row in merged],
                hide_index=True, width="stretch",
                column_config={"Question": st.column_config.TextColumn(width="large")},
            )
            show_all = st.toggle("Show the original questions", key=f"raw-q-{document_id}")
        else:
            show_all = True
        if show_all:
            st.dataframe([{"About": row["requirement_id"], "Question": row["question"]} for row in raw],
                         hide_index=True, width="stretch")


def render_library() -> None:
    with st.expander("Company library and Word template (shared by every proposal)"):
        st.caption(
            "Write these once; every proposal reuses them word for word. They are never sent to the LLM. "
            "Empty entries appear in the draft as highlighted placeholders. The company's own library ships with "
            "the app (api/defaults/company_library.json) and fills empty entries on start; edits here are kept."
        )
        try:
            library = requests.get(f"{API_URL}/api/proposal-library", timeout=10).json()
        except (requests.RequestException, ValueError) as error:
            st.error(f"Could not load the library: {error}")
            return
        entries = library["entries"]
        edited = {}
        for key, label in library["keys"].items():
            if key == "company_name":
                edited[key] = st.text_input(label, value=entries.get(key, ""), key=f"library-{key}")
            else:
                edited[key] = st.text_area(label, value=entries.get(key, ""), height=140, key=f"library-{key}",
                                           help="Blank line between paragraphs; start a line with - for a bullet.")
        if st.button("Save library", key="save-library") and put_json(
            "/api/proposal-library", edited, "Could not save the library."
        ):
            st.success("Library saved.")
        st.markdown("**Word template**")
        st.caption("Upload a branded .docx (its styles, headers and footers are reused, its body text dropped) or a "
                   "past proposal as PDF: page size, margins, header, footer, cover logo and fonts are copied "
                   "into a Word template.")
        source = library.get("template")
        if source:
            st.caption("In use: " + ("the template you uploaded." if source == "uploaded"
                                     else "the company template that ships with the app (api/defaults)."))
            try:
                current = requests.get(f"{API_URL}/api/proposal-template", timeout=30)
                if current.ok:
                    st.download_button("Download the template in use", current.content,
                                       file_name="proposal_template.docx", key="download-template",
                                       mime=DOCX_MIME)
            except requests.RequestException:
                pass
            if source == "uploaded" and st.button("Remove uploaded template", key="remove-template"):
                requests.delete(f"{API_URL}/api/proposal-template", timeout=10)
                st.rerun()
        upload = st.file_uploader("Template (.docx or .pdf)", type=["docx", "pdf"], key="template-upload")
        if upload is not None and st.button("Use this template", key="save-template"):
            is_pdf = upload.name.lower().endswith(".pdf")
            saved = requests.put(
                f"{API_URL}/api/proposal-template",
                files={"file": (upload.name, upload.getvalue(), "application/pdf" if is_pdf else DOCX_MIME)},
                timeout=120,
            )
            if saved.status_code >= 400:
                st.error(error_detail(saved, "Could not use this template."))
            else:
                st.session_state["template-extracted"] = saved.json().get("extracted")
                st.rerun()
        extracted = st.session_state.get("template-extracted")
        if extracted:
            st.success("Template built from the PDF. Check what was copied; header or footer text that names a "
                       "past client should be removed (download the template, edit it in Word, upload it again).")
            st.json(extracted, expanded=False)


EDITION_OPTIONS = {"": "To be confirmed", "community": "Community", "enterprise": "Enterprise"}
HOSTING_OPTIONS = {"": "To be confirmed", "odoo_online": "Odoo Online (SaaS)", "odoo_sh": "Odoo.sh",
                   "on_premise": "On-premise", "partner_cloud": "Cloud hosting managed by us"}
STRUCTURE_OPTIONS = {"company": "Our standard structure (RFP requests placed in it)",
                     "rfp": "The structure the RFP prescribes"}


def render_proposal(document_id: str, items: list[dict]) -> None:
    if not any(approved_fit(item) for item in items):
        st.caption("Approve classifications first. The draft uses only reviewed data.")
        return
    st.caption(
        "The draft follows our standard proposal structure (api/defaults/proposal_blueprint.json), with the RFP's "
        "requests placed in it, or the structure the RFP prescribes. Tables, the plan and the costs come from the "
        "reviewed data, company sections and module feature tables from the library, and the remaining text is "
        "written by the LLM from the extracted facts; figures not found in those facts are flagged. Names are "
        "restored only in the file. The last page lists what still needs a human."
    )
    render_library()
    try:
        payload = requests.get(f"{API_URL}/api/rfps/{document_id}/proposal", timeout=15).json()
    except (requests.RequestException, ValueError) as error:
        st.error(f"Could not load the proposal: {error}")
        return
    settings = payload["settings"]
    with st.expander("Proposal settings", expanded=not payload.get("files")):
        col_a, col_b = st.columns(2)
        client_name = col_a.text_input("Client name (only used locally, in the file)", value=settings["client_name"],
                                       key=f"proposal-client-{document_id}")
        if settings.get("client_name_guessed"):
            col_a.caption("Guessed from the RFP. Check it and save.")
        legacy_title = settings["title"] in ("", "Odoo ERP implementation proposal")
        title = col_b.text_input("Title", value="" if legacy_title else settings["title"],
                                 placeholder="Empty: the title in our standard structure",
                                 key=f"proposal-title-{document_id}")
        col_c, col_d, col_e, col_f = st.columns(4)
        currency = col_c.text_input("Currency", value=settings["currency"], key=f"proposal-currency-{document_id}",
                                    help="Leave empty to use the currency the RFP asks for.")
        day_rate = col_d.number_input("Day rate (optional)", min_value=0.0, value=float(settings["day_rate"] or 0),
                                      step=100.0, key=f"proposal-rate-{document_id}",
                                      help="0 leaves the amounts as placeholders for your sales team.")
        team_size = col_e.number_input("Team size for the plan", min_value=0.5, max_value=100.0,
                                       value=float(settings["team_size"]), step=0.5,
                                       key=f"proposal-team-{document_id}")
        users = col_f.number_input("Odoo users (optional)", min_value=0, value=int(settings["licence_users"] or 0),
                                   key=f"proposal-users-{document_id}",
                                   help="0 uses the number stated in the RFP, if any.")
        details = payload.get("client_details") or []
        if details:
            with st.expander(f"Client details found in the RFP ({len(details)}): stored locally, never sent to {LLM_NAME}"):
                st.caption("Masked before extraction and kept in this database. Copy the client name and contact "
                           "from here; the draft restores every masked name, e-mail and phone in the file. "
                           "E-mails and phones are kept only for RFPs extracted after this was added.")
                st.dataframe([{"Kind": row["kind"], "Value": row["value"], "Mentions": row["mentions"]}
                              for row in details], hide_index=True, width="stretch")
        client_contact = st.text_area("Client contact (cover page, under the client's name; only used locally)",
                                      value=settings.get("client_contact") or "", height=70,
                                      key=f"proposal-contact-{document_id}",
                                      help="One line each, for example: name, role, e-mail.")
        col_g, col_h, col_i = st.columns([1, 1, 2])
        edition = col_g.selectbox("Odoo edition", list(EDITION_OPTIONS), format_func=EDITION_OPTIONS.get,
                                  index=list(EDITION_OPTIONS).index(settings.get("edition") or ""),
                                  key=f"proposal-edition-{document_id}",
                                  help="Used in the text, the assumptions and the subscription table.")
        hosting = col_h.selectbox("Hosting", list(HOSTING_OPTIONS), format_func=HOSTING_OPTIONS.get,
                                  index=list(HOSTING_OPTIONS).index(settings.get("hosting") or ""),
                                  key=f"proposal-hosting-{document_id}")
        prepared_by = col_i.text_area("Prepared by (cover page; only used locally)",
                                      value=settings.get("prepared_by") or "", height=90,
                                      key=f"proposal-prepared-{document_id}",
                                      help="One line each: name, role, email.")
        col_j, col_k, col_l = st.columns([2, 1, 1])
        structure = col_j.radio("Proposal structure", list(STRUCTURE_OPTIONS), format_func=STRUCTURE_OPTIONS.get,
                                index=list(STRUCTURE_OPTIONS).index(settings.get("structure") or "company"),
                                key=f"proposal-structure-{document_id}",
                                help="Our structure is the company's standard proposal; chapters the RFP asks for "
                                     "that it lacks are added after it.")
        licence_price = col_k.number_input("Licence price per user per year (optional)", min_value=0.0,
                                           value=float(settings.get("licence_price") or 0), step=100.0,
                                           key=f"proposal-licence-price-{document_id}")
        hosting_price = col_l.number_input("Hosting cost per year (optional)", min_value=0.0,
                                           value=float(settings.get("hosting_price") or 0), step=1000.0,
                                           key=f"proposal-hosting-price-{document_id}")
        derived = payload.get("derived_modules") or []
        options = list(dict.fromkeys([*(payload.get("app_options") or []), *derived]))
        chosen = [app for app in settings.get("modules") or [] if app in options]
        modules = st.multiselect(
            "Modules chapter: the apps of the approved rows; remove or add apps", options,
            default=chosen or [app for app in derived if app in options],
            format_func=lambda app: app.replace("_", " ").title(), key=f"proposal-modules-{document_id}",
            help="Starts from the apps in the approved classifications (set a row's apps in the classification "
                 "review). This list replaces them in the proposal, so keep every module the proposal offers.")
        if modules == [app for app in derived if app in options]:
            modules = []  # unchanged: keep following the approved rows as they change
        if st.button("Save settings", key=f"save-proposal-settings-{document_id}") and put_json(
            f"/api/rfps/{document_id}/proposal-settings",
            {"client_name": client_name, "title": title, "currency": currency, "day_rate": day_rate or None,
             "team_size": team_size, "licence_users": users or None, "edition": edition, "hosting": hosting,
             "prepared_by": prepared_by, "client_contact": client_contact, "structure": structure,
             "licence_price": licence_price or None, "hosting_price": hosting_price or None, "modules": modules},
            "Could not save the settings.",
        ):
            st.rerun()

    col_button, col_option = st.columns([1, 3])
    rewrite = col_option.checkbox("Rewrite all AI text (otherwise only sections whose facts changed)",
                                  key=f"proposal-rewrite-{document_id}")
    if col_button.button("Draft proposal", key=f"draft-proposal-{document_id}", type="primary"):
        try:
            started = requests.post(f"{API_URL}/api/rfps/{document_id}/proposal",
                                    params={"rewrite": "true" if rewrite else "false"}, timeout=30)
            if started.status_code >= 400:
                st.error(error_detail(started, "Could not start the proposal draft."))
            else:
                st.session_state[f"job-seen-{document_id}-proposal"] = started.json()["id"]
        except requests.RequestException as error:
            st.error(f"Could not start the proposal draft: {error}")
    render_job(document_id, "proposal")

    files = payload.get("files") or {}
    if not files:
        return
    columns = st.columns(len(files))
    for column, kind in zip(columns, sorted(files, key=lambda k: k != "proposal")):
        try:
            content = requests.get(f"{API_URL}/api/rfps/{document_id}/proposal/file", params={"kind": kind},
                                   timeout=30).content
        except requests.RequestException:
            continue
        column.download_button(
            f"Download {'proposal' if kind == 'proposal' else 'commercial proposal'} (.docx)", content,
            file_name=f"{kind}.docx", key=f"download-{kind}-{document_id}", mime=DOCX_MIME,
        )
    notes = payload.get("notes") or []
    if notes:
        st.markdown(f"**Needs a human ({len(notes)})**: also on the first page of the draft")
        for note in notes:
            st.markdown(f"- {note}")
    outline = payload.get("outline") or {}
    with st.expander("Outline and AI-written text"):
        written = payload.get("written") or {}
        for index, section in enumerate(outline.get("sections") or []):
            heading = f"{section['number']}. {section['title']}" if section.get("number") else section["title"]
            st.markdown(f"**{heading}** \u00b7 {', '.join(section['blocks'])}"
                        + (f" \u00b7 answers {', '.join(section['request_ids'])}" if section.get("request_ids") else ""))
            for block in section["blocks"]:
                entry = written.get(f"{index}:{block}")
                if entry and entry.get("text"):
                    st.text(entry["text"][:3000])
                    for flag in entry.get("flags") or []:
                        st.caption(f"Check: {flag}")


def render_requirement_review(document_id: str, groq_configured: bool) -> None:
    st.divider()
    st.subheader("1. Extract requirements")
    try:
        response = requests.get(f"{API_URL}/api/rfps/{document_id}/requirements", timeout=15)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        st.error(f"Could not load requirement records: {error}")
        return

    if not payload["items"]:
        st.caption(
            "Names and contact details are masked locally first. You review the masked text, then it is sent "
            f"to {LLM_NAME} in batches. Nothing is compared with Odoo at this stage."
        )
        render_extraction_controls(document_id, groq_configured, replace_existing=False)
        render_missed_items(document_id, payload)
        return

    with st.expander("Re-extract from the RFP (replaces the current items and review)"):
        render_extraction_controls(document_id, groq_configured, replace_existing=True)

    st.subheader("2. Review and approve")
    render_review_table(document_id, payload)
    render_missed_items(document_id, payload)

    st.subheader("3. Find Odoo documentation evidence")
    comparison_items = render_comparison(document_id)

    if comparison_items:
        st.subheader("4. Classify: standard Odoo or custom")
        render_classification(document_id, comparison_items)
        st.subheader("5. Estimate effort")
        render_estimate(document_id, comparison_items)
        st.subheader("6. Draft the proposal")
        render_proposal(document_id, comparison_items)


st.set_page_config(page_title="RFP Intake | Odoo Consulting", page_icon="\U0001f4c4", layout="wide")
st.markdown(
    """
    <style>
      .block-container {max-width:1400px;padding-top:2.4rem}
      .eyebrow {color:#087c69;font-size:.72rem;font-weight:700;letter-spacing:.14em}
      .privacy {color:#68747e;font-size:.82rem;padding-top:1rem}
      .source-ref {color:#087c69;font-size:.78rem;font-weight:700;margin-bottom:0}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="eyebrow">RFP WORKSPACE / INTAKE</p>', unsafe_allow_html=True)
st.title("Start with the source.")
st.write("Upload a PDF or DOCX RFP. The API validates it, extracts text and references, then saves it to PostgreSQL.")

LLM_NAME, LLM_KEY = "the AI provider", "the AI provider's API key"
try:
    health = requests.get(f"{API_URL}/health", timeout=3)
    health.raise_for_status()
    groq_configured = health.json().get("groq_configured", False)
    LLM_NAME = health.json().get("llm_provider") or "Groq"
    LLM_KEY = health.json().get("llm_key_name") or "GROQ_API_KEY"
except requests.RequestException:
    st.error("The RFP API is unavailable. Check that all Compose services are running.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload your RFP",
    type=["pdf", "docx"],
    help=f"PDF or DOCX, up to {MAX_FILE_MB} MB.",
)
st.caption(f"PDF or DOCX \u00b7 Up to {MAX_FILE_MB} MB")

if uploaded_file is not None:
    try:
        with st.spinner("Validating and extracting document\u2026"):
            response = requests.post(
                f"{API_URL}/api/rfps",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                timeout=(5, 300),
            )
        if response.status_code >= 400:
            st.error(error_detail(response, "The RFP could not be processed."))
            st.stop()
        uploaded_record = response.json()
        st.session_state["active_rfp_id"] = uploaded_record["id"]
        if uploaded_record["created"]:
            st.success(f"Saved new RFP \u00b7 Document ID {uploaded_record['id']} \u00b7 {uploaded_record['original_name']}")
        elif uploaded_record.get("restored_original"):
            st.success(
                "Restored the missing original file and reused its existing RFP record \u00b7 "
                f"Document ID {uploaded_record['id']} \u00b7 {uploaded_record['original_name']}"
            )
        else:
            st.info(
                "This exact file was already uploaded. Reusing its existing RFP record \u00b7 "
                f"Document ID {uploaded_record['id']} \u00b7 {uploaded_record['original_name']}"
            )
    except requests.Timeout:
        st.error("RFP processing took too long. Try again or upload a smaller file.")
    except requests.RequestException as error:
        st.error(f"Could not reach the RFP API: {error}")

try:
    list_response = requests.get(f"{API_URL}/api/rfps", timeout=10)
    list_response.raise_for_status()
    saved_documents = list_response.json()
except requests.RequestException as error:
    st.error(f"Could not load saved RFPs: {error}")
    saved_documents = []

st.divider()
st.subheader("Saved RFPs")
if not saved_documents:
    st.caption("Uploaded documents will appear here after extraction.")
else:
    document_by_label = {
        f"{item['original_name']} \u00b7 {item['uploaded_at'][:10]} \u00b7 {item['id'][:8]}": item["id"]
        for item in saved_documents
    }
    default_id = st.session_state.get("active_rfp_id")
    labels = list(document_by_label)
    default_index = next(
        (index for index, label in enumerate(labels) if document_by_label[label] == default_id), 0
    )
    selected_label = st.selectbox("Open a saved RFP", labels, index=default_index)
    selected_id = document_by_label[selected_label]
    try:
        detail_response = requests.get(f"{API_URL}/api/rfps/{selected_id}", timeout=10)
        detail_response.raise_for_status()
        record = detail_response.json()
        with st.expander("View extracted content and references", expanded=False):
            st.caption(f"{len(record['extracted_text']):,} characters")
            st.download_button(
                "Download extracted text",
                data=record["extracted_text"],
                file_name=f"{record['original_name'].rsplit('.', 1)[0]}_extracted.txt",
                mime="text/plain",
                key=f"download-text-{selected_id}",
            )
            for section in record["sections"]:
                if section["text"].strip():
                    st.markdown(
                        f"<p class='source-ref'>{escape_html(section['reference'])}</p>",
                        unsafe_allow_html=True,
                    )
                    st.write(section["text"])
        original_response = requests.get(
            f"{API_URL}/api/rfps/{selected_id}/original", timeout=(5, 60)
        )
        original_response.raise_for_status()
        st.download_button(
            "Download original RFP",
            data=original_response.content,
            file_name=record["original_name"],
            mime="application/pdf" if record["extension"] == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"download-original-{selected_id}",
        )
        render_requirement_review(selected_id, groq_configured)
    except requests.RequestException as error:
        st.error(f"Could not load this RFP record: {error}")

st.markdown(
    '<p class="privacy">Original files are stored under data/uploads; extracted text and review records are in PostgreSQL.</p>',
    unsafe_allow_html=True,
)
