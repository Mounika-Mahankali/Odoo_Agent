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
              "proposal": "proposal draft", "workshop_answers": "answer matching",
              "workshop_analysis": "workshop analysis", "user_stories": "user stories",
              "workshop_refresh": "fit-gap update", "next_questions": "question drafting"}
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
    elif kind == "workshop_answers":
        st.caption(
            f"Last answer matching finished {finished} UTC: {result.get('answered', 0)} answered, "
            f"{result.get('partial', 0)} partly answered, {result.get('deferred', 0)} deferred, "
            f"{result.get('not_discussed', 0)} not discussed in that transcript; {result.get('set_aside', 0)} answer(s) "
            "set aside because their quotes were not found word for word."
        )
    elif kind == "workshop_analysis":
        st.caption(
            f"Last workshop analysis finished {finished} UTC: {result.get('statements', 0)} statement(s) with "
            f"verified quotes; {result.get('confirmed', 0)} confirmed, {result.get('changed', 0)} changed, "
            f"{result.get('removed', 0)} removed, {result.get('new', 0)} new requirement(s). Review them in step 3."
        )
    elif kind == "user_stories":
        st.caption(
            f"Last user-story run finished {finished} UTC: {result.get('written', 0)} requirement(s) written now, "
            f"{result.get('reused', 0)} kept unchanged, {result.get('failed', 0)} without a valid answer."
        )
    elif kind == "workshop_refresh":
        states = result.get("states") or {}
        st.caption(f"Last fit-gap update finished {finished} UTC: evidence and fit refreshed. "
                   f"{states.get('fit', 0)} fit(s) wait for your decision below.")
    elif kind == "next_questions":
        st.caption(f"Last question draft finished {finished} UTC: {result.get('follow_up', 0)} follow-up and "
                   f"{result.get('discovery', 0)} discovery question(s).")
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
    if summary["client_questions"] or summary.get("questions_frozen"):
        render_client_questions(document_id, summary)


def render_client_questions(document_id: str, summary: dict) -> None:
    raw = summary["client_questions"]
    merged = summary.get("merged_questions")
    if summary.get("questions_frozen"):
        with st.expander(f"Questions for the client ({len(merged)}, frozen as sent to the client)"):
            st.caption("Phase 2 froze this list the first time a workshop transcript was processed. Estimates no "
                       "longer write new questions; each question ends as a confirmed answer or an assumption in "
                       "the Phase 2 answers review.")
            st.dataframe(
                [{"Q": row["id"], "Topic": row["topic"], "Question": row["question"],
                  "Relates to": ", ".join(row.get("about") or [])} for row in merged],
                hide_index=True, width="stretch",
                column_config={"Question": st.column_config.TextColumn(width="large")},
            )
        return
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
    labels = {"proposal": ("Download proposal (.docx)", "docx", DOCX_MIME),
              "proposal_pdf": ("Download proposal (.pdf)", "pdf", "application/pdf"),
              "commercial": ("Download commercial proposal (.docx)", "docx", DOCX_MIME)}
    kinds = [kind for kind in labels if kind in files]
    columns = st.columns(len(kinds) + 1)
    for column, kind in zip(columns, kinds):
        try:
            content = requests.get(f"{API_URL}/api/rfps/{document_id}/proposal/file", params={"kind": kind},
                                   timeout=60).content
        except requests.RequestException:
            continue
        label, extension, mime = labels[kind]
        column.download_button(label, content, file_name=f"{kind.removesuffix('_pdf')}.{extension}",
                               key=f"download-{kind}-{document_id}", mime=mime)
    try:
        matrix = requests.get(f"{API_URL}/api/rfps/{document_id}/compliance-matrix.xlsx", timeout=60)
        matrix.raise_for_status()
        columns[-1].download_button("Download compliance matrix (.xlsx)", matrix.content,
                                    file_name="compliance-matrix.xlsx", mime=XLSX_MIME,
                                    key=f"download-compliance-{document_id}")
    except requests.RequestException:
        pass
    st.caption("The requirement-by-requirement response (compliance matrix) is not in the proposal document: if the "
               "RFP asks for one, send the Excel with the proposal. It is built from the current reviewed rows; after "
               "the workshops it is also an annexure of the workshop report.")
    if "proposal_pdf" in files:
        st.caption("The table of contents already has its page numbers, taken from the PDF layout. If you edit the "
                   "document in Word and pages move, right-click the table of contents and choose Update Field "
                   "\u2192 Update page numbers only.")
    notes = payload.get("notes") or []
    if notes:
        st.markdown(f"**Needs a human before sending ({len(notes)})**: these notes are not in the document")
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


TRANSCRIPT_TYPES = ["txt", "vtt", "srt", "docx", "pdf"]


def render_transcript_redaction(document_id: str, transcript: dict) -> None:
    """Local redaction preview and consent for one transcript, as for the RFP itself."""
    transcript_id = transcript["id"]
    preview_key = f"transcript-preview-{transcript_id}"
    keep_input = st.text_input(
        "Never mask these terms (comma-separated)",
        value=", ".join(transcript.get("keep_terms") or []),
        key=f"transcript-keep-{transcript_id}",
        help="Speaker labels, product names or business terms that were masked by mistake. Rebuild the preview "
             "after changing this.",
    )
    keep_terms = [term.strip() for term in keep_input.split(",") if term.strip()]
    if st.button("Prepare locally redacted preview", key=f"transcript-prepare-{transcript_id}"):
        try:
            response = requests.get(
                f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}/redacted-preview",
                params={"keep": keep_terms}, timeout=120,
            )
            if response.status_code >= 400:
                st.error(error_detail(response, "Could not redact the transcript."))
            else:
                st.session_state[preview_key] = {**response.json(), "keep_terms": keep_terms}
        except requests.RequestException as error:
            st.error(f"Could not prepare the redacted preview: {error}")

    preview = st.session_state.get(preview_key)
    if not preview:
        return
    redactions = preview.get("redactions", [])
    kept_terms = preview.get("kept_terms", [])
    st.caption(
        f"{len(redactions)} speaker(s), name(s) and contact(s) masked locally. Speaker names become [SPEAKER_n]; "
        "role labels such as \u201cFinance Head\u201d stay readable. Check both lists before approving."
    )
    col_masked, col_kept = st.columns(2)
    with col_masked.expander(f"Masked ({len(redactions)})"):
        st.dataframe(redactions, hide_index=True, width="stretch")
    with col_kept.expander(f"Kept as business terms ({len(kept_terms)})"):
        st.write(", ".join(kept_terms) or "None")
    with st.expander("Review the text that will be used", expanded=True):
        st.caption(
            f"Edit this text to remove anything personal that was missed. The edited text is exactly what {LLM_NAME} "
            "will receive in the next phase-2 steps. Keep the [SOURCE_INDEX=...] marker lines unchanged; empty a "
            "segment's text to leave it out (small talk, off-topic parts)."
        )
        approved_text = st.text_area("Redacted transcript", value=preview["redacted_text"], height=360,
                                     key=f"transcript-text-{transcript_id}")
        consent_version = hashlib.sha256(approved_text.encode("utf-8")).hexdigest()[:12]
        consent = st.checkbox(
            f"I reviewed this exact text and approve sending it to {LLM_NAME} for workshop processing.",
            key=f"transcript-consent-{transcript_id}-{consent_version}",
        )
        if st.button("Approve redacted transcript", disabled=not consent, key=f"transcript-approve-{transcript_id}"):
            try:
                result = requests.post(
                    f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}/approve",
                    json={"approved_text": approved_text, "keep_terms": preview.get("keep_terms", [])},
                    timeout=120,
                )
                if result.status_code >= 400:
                    st.error(error_detail(result, "Could not approve the transcript."))
                else:
                    st.session_state.pop(preview_key, None)
                    st.success(f"Approved {result.json()['segment_count']} segment(s).")
                    st.rerun()
            except requests.RequestException as error:
                st.error(f"Could not approve the transcript: {error}")


def render_workshop_transcripts(document_id: str) -> None:
    """Phase 2, step 1: client workshop transcripts, their redaction and the two model passes."""
    rounds = get_json(f"/api/rfps/{document_id}/workshop-rounds", "Could not load the workshop rounds.") or {}
    latest_round = int(rounds.get("current_round") or 1)
    with st.form(f"transcript-upload-{document_id}", clear_on_submit=True):
        upload = st.file_uploader("Transcript", type=TRANSCRIPT_TYPES, help=f"Up to {MAX_FILE_MB} MB.")
        col_title, col_date, col_round = st.columns([2, 1, 1])
        title = col_title.text_input("Workshop title (optional)", placeholder="e.g. Finance workshop")
        meeting_date = col_date.date_input("Meeting date", value=None, format="YYYY-MM-DD")
        workshop_round = col_round.selectbox(
            "Workshop round", list(range(latest_round, 0, -1)), format_func=lambda number: f"Round {number}",
            help="The round whose questions this workshop answers. A new round starts when you confirm its "
                 "questions (step 5).")
        submitted = st.form_submit_button("Add transcript")
    if submitted:
        if upload is None:
            st.warning("Choose a transcript file first.")
        else:
            try:
                response = requests.post(
                    f"{API_URL}/api/rfps/{document_id}/transcripts",
                    files={"file": (upload.name, upload.getvalue(), upload.type or "application/octet-stream")},
                    data={"title": title, "meeting_date": meeting_date.isoformat() if meeting_date else "",
                          "workshop_round": str(workshop_round)},
                    timeout=(5, 300),
                )
                if response.status_code >= 400:
                    st.error(error_detail(response, "The transcript could not be read."))
                else:
                    added = response.json()
                    st.session_state[f"active-transcript-{document_id}"] = added["id"]
                    speakers = ", ".join(row["speaker"] for row in added["speakers"]) or "no speaker labels found"
                    if added["created"]:
                        st.success(f"Added {added['original_name']}: {added['segment_count']} segment(s); "
                                   f"speakers: {speakers}.")
                    else:
                        st.info("This exact transcript was already added to this RFP.")
            except requests.RequestException as error:
                st.error(f"Could not upload the transcript: {error}")

    try:
        listed = requests.get(f"{API_URL}/api/rfps/{document_id}/transcripts", timeout=15)
        listed.raise_for_status()
        transcripts = listed.json()
    except requests.RequestException as error:
        st.error(f"Could not load the transcripts: {error}")
        return
    if not transcripts:
        st.caption("No transcripts yet.")
        return

    st.dataframe(
        [{"Round": row.get("workshop_round") or 1,
          "Workshop": row["title"] or row["original_name"], "Meeting date": row["meeting_date"] or "",
          "Segments": row["segment_count"], "Speakers": len(row["speakers"] or []),
          "Status": "Approved" if row["status"] == "approved" else "Redaction to review"} for row in transcripts],
        hide_index=True, width="stretch",
    )
    labels = {f"{row['title'] or row['original_name']} \u00b7 {row['meeting_date'] or row['uploaded_at'][:10]} "
              f"\u00b7 {row['id'][:8]}": row["id"] for row in transcripts}
    active = st.session_state.get(f"active-transcript-{document_id}")
    names = list(labels)
    index = next((position for position, name in enumerate(names) if labels[name] == active), 0)
    transcript_id = labels[st.selectbox("Open a transcript", names, index=index, key=f"transcript-pick-{document_id}")]
    try:
        detail = requests.get(f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}", timeout=15)
        detail.raise_for_status()
        transcript = detail.json()
    except requests.RequestException as error:
        st.error(f"Could not load the transcript: {error}")
        return

    segments = transcript["segments"]
    col_segments, col_speakers, col_times = st.columns(3)
    col_segments.metric("Segments", len(segments))
    col_speakers.metric("Speakers", len(transcript["speakers"] or []))
    col_times.metric("Timestamps", "Yes" if any(segment.get("time") for segment in segments) else "No")
    if not transcript["speakers"]:
        st.info("No speaker labels were recognised, so each paragraph is one segment. This is fine for meeting notes.")
    with st.expander("Parsed segments (original wording, shown locally only)"):
        st.dataframe(
            [{"Segment": s["id"], "Time": s.get("time") or "", "Speaker": s.get("speaker") or "", "Text": s["text"]}
             for s in segments],
            hide_index=True, width="stretch", column_config={"Text": st.column_config.TextColumn(width="large")},
        )

    if transcript["status"] == "approved":
        approved = transcript.get("approved_segments") or []
        st.success(f"Redaction approved on {(transcript.get('approved_at') or '')[:10]}: {len(approved)} segment(s) "
                   "ready for workshop processing.")
        with st.expander("Approved redacted text"):
            st.dataframe(
                [{"Segment": s["id"], "Time": s.get("time") or "", "Speaker": s.get("speaker") or "", "Text": s["text"]}
                 for s in approved],
                hide_index=True, width="stretch", column_config={"Text": st.column_config.TextColumn(width="large")},
            )
        with st.expander("Redo the redaction"):
            render_transcript_redaction(document_id, transcript)
    else:
        render_transcript_redaction(document_id, transcript)

    if transcript["status"] == "approved":
        st.markdown("#### Process this workshop")
        st.caption("Run both: **a** finds the client's answers (you review them in step 2), **b** finds what the "
                   "workshop changed in the requirements, plus a summary (you review them in step 3).")
        render_answer_matching(document_id, transcript_id, load_workshop_answers(document_id))
        render_workshop_analysis(document_id, transcript_id,
                                 get_json(f"/api/rfps/{document_id}/workshop-changes", "Could not load the analysis."))

    if latest_round > 1:
        with st.expander(f"Workshop round of this transcript (now round {transcript.get('workshop_round') or 1})"):
            new_round = st.selectbox("Round", list(range(1, latest_round + 1)),
                                     index=int(transcript.get("workshop_round") or 1) - 1,
                                     format_func=lambda number: f"Round {number}", key=f"transcript-round-{transcript_id}")
            st.caption("A workshop answers the questions of its round and of every earlier round. After a change, "
                       "find its answers again.")
            if st.button("Save round", key=f"transcript-round-save-{transcript_id}",
                         disabled=new_round == int(transcript.get("workshop_round") or 1)):
                try:
                    moved = requests.put(f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}/round",
                                         json={"workshop_round": new_round}, timeout=30)
                    if moved.status_code >= 400:
                        st.error(error_detail(moved, "Could not change the round."))
                    else:
                        st.rerun()
                except requests.RequestException as error:
                    st.error(f"Could not change the round: {error}")

    with st.expander("Delete this transcript"):
        confirm = st.checkbox("Delete the transcript and its approved text", key=f"transcript-del-ok-{transcript_id}")
        if st.button("Delete", disabled=not confirm, key=f"transcript-del-{transcript_id}"):
            try:
                deleted = requests.delete(f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}", timeout=30)
                if deleted.status_code >= 400:
                    st.error(error_detail(deleted, "Could not delete the transcript."))
                else:
                    st.session_state.pop(f"active-transcript-{document_id}", None)
                    st.rerun()
            except requests.RequestException as error:
                st.error(f"Could not delete the transcript: {error}")


ANSWER_STATUS_LABELS = {"answered": "Answered", "partial": "Partly answered", "deferred": "Deferred by client",
                        "not_discussed": "Not discussed"}


def load_workshop_answers(document_id: str) -> dict | None:
    try:
        response = requests.get(f"{API_URL}/api/rfps/{document_id}/workshop-answers", timeout=30)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"Could not load the workshop answers: {error}")
        return None


def render_answer_matching(document_id: str, transcript_id: str, answers: dict | None) -> None:
    """Start answer matching for the selected approved transcript and show its progress and set-aside answers."""
    entry = next((row for row in (answers or {}).get("transcripts") or [] if row["id"] == transcript_id), {})
    questions = (answers or {}).get("questions") or []
    if not questions:
        st.info("There are no client questions to match yet: run the phase-1 estimate first, which writes them.")
        return
    if entry.get("processed"):
        if entry.get("stale"):
            st.warning("The approved text changed since its answers were matched. Match the answers again.")
        label = "a. Find the answers again"
    else:
        label = "a. Find answers to the client questions"
    frozen_note = ("" if answers.get("frozen") else
                   f" The {len(questions)} current question(s) are frozen as the list sent to the client the first time.")
    if st.button(label, key=f"answers-start-{transcript_id}", disabled=not groq_configured,
                 help=f"Sends the approved redacted transcript and the questions to {LLM_NAME} in parts. Every answer "
                      "must quote the transcript word for word." + frozen_note):
        try:
            started = requests.post(f"{API_URL}/api/rfps/{document_id}/transcripts/{transcript_id}/answers", timeout=30)
            if started.status_code >= 400:
                st.error(error_detail(started, "Could not start the answer matching."))
            else:
                job = started.json()
                st.session_state[f"job-seen-{document_id}-workshop_answers"] = job["id"]
                if not job["created"]:
                    st.info("Answer matching is already running for this RFP.")
        except requests.RequestException as error:
            st.error(f"Could not start the answer matching: {error}")
    if not groq_configured:
        st.caption(f"Add {LLM_KEY} to the local .env file, then recreate the API container to match answers.")
    render_job(document_id, "workshop_answers")
    set_aside = entry.get("set_aside") or []
    if set_aside:
        with st.expander(f"Answers set aside for this transcript ({len(set_aside)}): quotes not found word for word"):
            st.dataframe(
                [{"Question": row["question_id"], "Status": ANSWER_STATUS_LABELS.get(row["status"], row["status"]),
                  "Model's answer": row["local_answer"],
                  "Model's quote": " | ".join(quote["local_quote"] for quote in row["quotes"])} for row in set_aside],
                hide_index=True, width="stretch",
            )


def render_workshop_answers(answers: dict) -> None:
    """Every frozen question with the answer found across all processed transcripts."""
    processed = [row for row in answers.get("transcripts") or [] if row.get("processed")]
    if not processed:
        return
    st.markdown("#### Answers to the client questions")
    counts = answers.get("counts") or {}
    columns = st.columns(4)
    for column, status in zip(columns, ANSWER_STATUS_LABELS):
        column.metric(ANSWER_STATUS_LABELS[status], counts.get(status, 0))
    awaiting = answers.get("awaiting") or 0
    st.caption(
        f"{len(answers['questions'])} question(s) sent to the client over {answers.get('current_round') or 1} "
        f"round(s), matched against {len(processed)} transcript(s)"
        + (f"; {awaiting} wait for the next round's workshop" if awaiting else "") + ". What is not discussed "
        "becomes an assumption (step 2); step 5 then drafts the next round's questions where something still matters. The "
        "answer shown is the most complete one; between equally complete ones, the one with more quoted client "
        "words, then the later workshop."
    )
    stale = [row["title"] for row in processed if row.get("stale")]
    if stale:
        st.warning(f"Out of date (approved text changed): {', '.join(stale)}. Match their answers again.")
    show = st.multiselect("Show", list(ANSWER_STATUS_LABELS), default=list(ANSWER_STATUS_LABELS),
                          format_func=ANSWER_STATUS_LABELS.get, key="answers-filter")
    rows = []
    for row in answers["questions"]:
        if row["status"] not in show:
            continue
        best = row["sources"][row["best_source"]] if row.get("best_source") is not None else None
        quote = (best or {}).get("quotes", [{}])[0] if best and best.get("quotes") else {}
        rows.append({
            "Q": row["question_id"], "Round": row.get("round") or 1, "Topic": row["topic"],
            "Question": row["local_question"],
            "Status": (f"Waiting for round {row['round']}" if row.get("awaiting")
                       else ANSWER_STATUS_LABELS.get(row["status"], row["status"])), "Answer": row["answer"],
            "Still open": row.get("open") or "",
            "Said by": " \u00b7 ".join(part for part in (quote.get("local_speaker"), quote.get("time"),
                                                       (best or {}).get("transcript")) if part),
            "Quote": quote.get("local_quote", ""),
            "Mentioned in": len(row["sources"]),
            "Relates to": ", ".join(row.get("about") or []),
        })
    st.dataframe(rows, hide_index=True, width="stretch",
                 column_config={"Question": st.column_config.TextColumn(width="medium"),
                                "Answer": st.column_config.TextColumn(width="large"),
                                "Quote": st.column_config.TextColumn(width="large")})
    st.caption("Names are shown restored for you only; the stored answers keep the redacted placeholders.")


# --- Phase 2 tabs ----------------------------------------------------------------------------------------------

REVIEW_LABELS = {"pending": "Not reviewed", "approved": "Approved", "rejected": "Rejected"}
FINDING_LABELS = {"confirmed": "Confirmed", "changed": "Changed", "removed": "Removed", "new": "New need"}
NOTE_LABELS = {"as_is": "Current process", "to_be": "Desired process", "decision": "Decisions",
               "figure": "Key figures"}
CSV_MIME = "text/csv"
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def get_json(path: str, failure: str) -> dict | None:
    try:
        response = requests.get(f"{API_URL}{path}", timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"{failure} {error}")
        return None


def post_job(path: str, document_id: str, kind: str, failure: str, payload: dict | None = None) -> None:
    try:
        started = requests.post(f"{API_URL}{path}", json=payload, timeout=30)
    except requests.RequestException as error:
        st.error(f"{failure} {error}")
        return
    if started.status_code >= 400:
        st.error(error_detail(started, failure))
        return
    job = started.json()
    st.session_state[f"job-seen-{document_id}-{kind}"] = job["id"]
    if not job["created"]:
        st.info(f"A {JOB_LABELS[kind]} is already running for this RFP.")


def step_intro(what: str, todo: str, done: str) -> None:
    """The same three lines at the top of every phase-2 step, so anyone can follow the loop."""
    with st.container(border=True):
        st.markdown(f"**What this step does:** {what}  \n**What you do:** {todo}  \n**When it is done:** {done}")


def render_changes_step(document_id: str) -> None:
    render_workshop_changes(document_id)
    st.markdown("#### Contradictions between workshops")
    render_contradictions(document_id)


def render_report_step(document_id: str) -> None:
    st.markdown("#### User stories")
    render_user_stories(document_id)
    st.markdown("#### Workshop summary")
    render_workshop_summary(document_id)
    st.markdown("#### Questions the workshops did not answer")
    render_gaps(document_id)


PHASE2_STEPS = [
    ("1 \u00b7 Add transcript",
     "brings a workshop transcript in (TXT, VTT, SRT, DOCX or PDF; no audio) and lets the AI read it.",
     "upload the transcript and pick its round, check the masked text and approve it, then run "
     "**a. Find answers** and **b. Find requirement changes**.",
     "both passes have finished. Go to step 2.", "render_workshop_transcripts"),
    ("2 \u00b7 Review answers",
     "shows what the client answered to each question, with quotes from the transcript, and the assumption we "
     "make where they did not answer.",
     "approve or correct each answer and assumption, then save. Tick **Must ask** only for a point the client "
     "must answer in the next workshop.",
     "no row is left as not reviewed. Go to step 3.", "render_answer_review"),
    ("3 \u00b7 Review requirement changes",
     "lists what the workshop changed compared with the RFP: requirements changed, dropped or newly asked for, "
     "and anything two workshops said differently.",
     "accept or reject each finding, then save. Settle any contradiction shown at the bottom.",
     "every finding has a decision. Go to step 4.", "render_changes_step"),
    ("4 \u00b7 Update fit & estimate",
     "redoes the Odoo fit and the hours of only the requirements that steps 2 and 3 changed.",
     "run the four parts in order: search and classify, review the fit, estimate, review the hours.",
     "it says everything is classified and estimated. Go to step 5.", "render_workshop_refresh"),
    ("5 \u00b7 Next questions & proposal",
     "finds what the client still has to answer and drafts the next proposal version.",
     "draft the next questions and untick any you do not want to ask, then draft the proposal. If questions are "
     "left, confirm them and hold the next workshop: back to step 1 with its transcript.",
     "it says nothing is left to ask. That proposal version is the final one.", "render_rounds"),
    ("6 \u00b7 Report & user stories",
     "prepares the documents for your team and for phase 3: user stories, the workshop report and summary.",
     "write the user stories, then download the workshop report and the user stories.",
     "optional; do it when the workshop rounds are finished.", "render_report_step"),
]


def render_phase2(document_id: str) -> None:
    """Phase 2: requirement gathering from the client workshops, after the deal is signed."""
    st.caption("After the deal is signed. For every workshop, go through steps 1 to 5; repeat until step 5 says "
               "nothing is left to ask. Step 6 is for the documents at the end.")
    tabs = st.tabs([step[0] for step in PHASE2_STEPS], key=f"phase2-step-{document_id}", on_change="rerun")
    for tab, (_label, what, todo, done, renderer) in zip(tabs, PHASE2_STEPS):
        with tab:
            if tab.open is False:
                continue
            step_intro(what[0].upper() + what[1:], todo[0].upper() + todo[1:], done[0].upper() + done[1:])
            globals()[renderer](document_id)


def render_workshop_analysis(document_id: str, transcript_id: str, changes: dict | None) -> None:
    """Start the requirement analysis and summary for the selected approved transcript."""
    entry = next((row for row in (changes or {}).get("transcripts") or [] if row["id"] == transcript_id), {})
    if entry.get("stale"):
        st.warning("The approved text changed since this workshop was analysed. Analyse it again.")
    label = ("b. Find requirement changes and summary again" if entry.get("analysed")
             else "b. Find requirement changes and summary")
    if st.button(label, key=f"analysis-start-{transcript_id}", disabled=not groq_configured,
                 help=f"Sends the approved redacted transcript to {LLM_NAME} in parts: what the client confirmed, "
                      "changed, dropped or newly asked for, and a summary by topic. Every statement must quote the "
                      "transcript word for word."):
        post_job(f"/api/rfps/{document_id}/transcripts/{transcript_id}/analysis", document_id, "workshop_analysis",
                 "Could not start the workshop analysis.")
    render_job(document_id, "workshop_analysis")


# Tab 2 ---------------------------------------------------------------------------------------------------------

def render_answer_review(document_id: str) -> None:
    note = st.session_state.pop(f"answer-review-note-{document_id}", None)
    if note:
        st.success(note)
    answers = load_workshop_answers(document_id)
    if not answers or not any(row.get("processed") for row in answers.get("transcripts") or []):
        st.info("Find the answers of an approved transcript first (step 1, a).")
        return
    render_workshop_answers(answers)
    st.markdown("#### Your review: answers and assumptions")
    reviewed = answers.get("reviewed") or {}
    st.caption(
        f"{reviewed.get('approved', 0)} approved, {reviewed.get('rejected', 0)} rejected, "
        f"{reviewed.get('pending', 0)} not reviewed. The answer is what the client confirmed; the assumption is "
        "what the proposal takes for granted where they did not answer. Approved answers update the requirements "
        "they belong to (step 4 redoes their fit and hours). Step 5 decides by itself what to ask next; tick "
        "\u201cMust ask\u201d only to force a question."
    )
    rows = answers["questions"]
    changed = [row["question_id"] for row in rows if row["review"]["changed_since_review"]]
    if changed:
        st.warning(f"The transcripts now say something else for {', '.join(changed)} than when you reviewed them.")
    show = st.multiselect("Show", list(REVIEW_LABELS), default=["pending", "approved"], format_func=REVIEW_LABELS.get,
                          key=f"answer-review-filter-{document_id}")
    shown = [row for row in rows if row["review"]["status"] in show]
    table = [{
        "Q": row["question_id"], "Question": row["local_question"],
        "Asked in": ", ".join(f"R{number}" for number in row.get("asked_in") or [row.get("round") or 1]),
        "Found": (f"Waiting for round {row['round']}" if row.get("awaiting")
                  else ANSWER_STATUS_LABELS.get(row["status"], row["status"])),
        "Decision": row["review"]["status"],
        "Confirmed answer": row["review"]["local_answer"],
        "Assumption": row["review"]["local_assumption"],
        "Must ask": bool(row["review"].get("needs_clarity")),
        "Follow-up": row.get("followed_up_by") or "",
    } for row in shown]
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"answer-review-editor-{document_id}-{'-'.join(show)}",
        column_config={
            "Q": st.column_config.TextColumn(disabled=True, width="small"),
            "Question": st.column_config.TextColumn(disabled=True, width="medium"),
            "Asked in": st.column_config.TextColumn(disabled=True, width="small",
                                                    help="The rounds this point was asked in (R1 = phase 1)."),
            "Found": st.column_config.TextColumn(disabled=True, width="small"),
            "Decision": st.column_config.SelectboxColumn(options=list(REVIEW_LABELS), required=True, width="small"),
            "Confirmed answer": st.column_config.TextColumn(width="large"),
            "Assumption": st.column_config.TextColumn(width="large"),
            "Must ask": st.column_config.CheckboxColumn(
                width="small", help="Always ask the client about this in the next round (step 5), even if the agent "
                                    "would not."),
            "Follow-up": st.column_config.TextColumn(disabled=True, width="small",
                                                     help="The follow-up question already sent for this point."),
        },
    )
    if hasattr(edited, "to_dict"):
        edited = edited.to_dict("records")
    col_save, col_all = st.columns(2)
    by_id = {row["question_id"]: row for row in shown}

    def update(row: dict, status: str) -> dict:
        return {"question_id": row["Q"], "status": status, "answer": row["Confirmed answer"] or "",
                "assumption": row["Assumption"] or "", "needs_clarity": bool(row.get("Must ask"))}

    if col_save.button("Save review", key=f"answer-review-save-{document_id}", type="primary"):
        updates = [update(row, row["Decision"]) for row in edited
                   if (row["Decision"], row["Confirmed answer"] or "", row["Assumption"] or "",
                       bool(row.get("Must ask"))) != (
                       by_id[row["Q"]]["review"]["status"], by_id[row["Q"]]["review"]["local_answer"],
                       by_id[row["Q"]]["review"]["local_assumption"],
                       bool(by_id[row["Q"]]["review"].get("needs_clarity")))
                   or by_id[row["Q"]]["review"].get("changed_since_review")]
        save_answer_review(document_id, updates)
    if col_all.button("Approve every shown row as it is", key=f"answer-review-all-{document_id}"):
        save_answer_review(document_id, [update(row, "approved") for row in edited])
    st.caption("You see original names; the saved text keeps the redaction placeholders for names already known. "
               "A new name you type here is sent to the AI provider as written in later classification and estimate "
               "runs.")


def save_answer_review(document_id: str, updates: list[dict]) -> None:
    if not updates:
        st.info("Nothing changed.")
        return
    try:
        saved = requests.put(f"{API_URL}/api/rfps/{document_id}/workshop-answers/review",
                             json={"updates": updates}, timeout=60)
    except requests.RequestException as error:
        st.error(f"Could not save the review: {error}")
        return
    if saved.status_code >= 400:
        st.error(error_detail(saved, "Could not save the review."))
        return
    result = saved.json()
    st.session_state[f"answer-review-note-{document_id}"] = (
        f"Saved {result['saved']} decision(s). {result['items_updated']} requirement(s) now carry new client "
        "answers. Update their fit and estimate in step 4 (only those are redone).")
    st.rerun()


# Tab 3 ---------------------------------------------------------------------------------------------------------

def render_workshop_changes(document_id: str) -> None:
    changes = get_json(f"/api/rfps/{document_id}/workshop-changes", "Could not load the requirement changes.")
    if changes is None:
        return
    analysed = [row for row in changes["transcripts"] if row["analysed"]]
    if not analysed:
        st.info("Find the requirement changes of an approved transcript first (step 1, b).")
        return
    counts = changes["counts"]
    columns = st.columns(4)
    for column, kind in zip(columns, FINDING_LABELS):
        column.metric(FINDING_LABELS[kind], counts.get(kind, 0))
    stale = [row["title"] for row in analysed if row["stale"]]
    if stale:
        st.warning(f"Approved text changed since the analysis: {', '.join(stale)}. Analyse again.")
    st.caption(
        "Each finding compares what the client said in a workshop with the requirement from the RFP. Accepting a "
        "finding changes phase 1 once: a changed requirement is compared and estimated with the workshop wording "
        "(the RFP wording is kept for reference), a removed one is rejected, a new need is added as an approved "
        "requirement. Then update the fit and estimate of the changed items in step 4."
    )
    show = st.multiselect("Show", [kind for kind in FINDING_LABELS], default=["changed", "removed", "new"],
                          format_func=FINDING_LABELS.get, key=f"changes-filter-{document_id}")
    shown = [row for row in changes["findings"] if row["type"] in show]
    if not shown:
        st.caption("No findings of these kinds.")
        return
    table = [{
        "id": row["id"], "Finding": row["label"], "Type": FINDING_LABELS.get(row["type"], row["type"]),
        "Requirement": row.get("requirement_id") or "New",
        "RFP says": row["local"]["rfp_says"] or row["local"]["requirement_text"],
        "Workshop says": row["local"]["workshop_says"],
        "Quote": " | ".join(f"{q.get('segment')}: {q['local_quote']}" for q in row["quotes"][:2]),
        "Decision": row["review"]["status"],
        "Requirement wording to use": row["review"]["local_text"],
        "Applied": ("Yes" + (f" ({row['review']['applied_requirement_id']})"
                             if row["review"].get("applied_requirement_id") else "")) if row["review"]["applied"]
                   else "",
    } for row in shown]
    edited = st.data_editor(
        table, hide_index=True, width="stretch", key=f"changes-editor-{document_id}-{'-'.join(show)}",
        column_config={
            "id": None,
            "Finding": st.column_config.TextColumn(disabled=True, width="small"),
            "Type": st.column_config.TextColumn(disabled=True, width="small"),
            "Requirement": st.column_config.TextColumn(disabled=True, width="small"),
            "RFP says": st.column_config.TextColumn(disabled=True, width="medium"),
            "Workshop says": st.column_config.TextColumn(disabled=True, width="medium"),
            "Quote": st.column_config.TextColumn(disabled=True, width="medium"),
            "Decision": st.column_config.SelectboxColumn(options=list(REVIEW_LABELS), required=True, width="small"),
            "Requirement wording to use": st.column_config.TextColumn(width="large"),
            "Applied": st.column_config.TextColumn(disabled=True, width="small"),
        },
    )
    if hasattr(edited, "to_dict"):
        edited = edited.to_dict("records")
    by_id = {row["id"]: row for row in shown}
    if st.button("Save decisions and apply the accepted ones", key=f"changes-save-{document_id}", type="primary"):
        updates = [{"id": row["id"], "status": row["Decision"], "text": row["Requirement wording to use"] or ""}
                   for row in edited if not by_id[row["id"]]["review"]["applied"]
                   and (row["Decision"], row["Requirement wording to use"] or "") != (
                       by_id[row["id"]]["review"]["status"], by_id[row["id"]]["review"]["local_text"])]
        if not updates:
            st.info("Nothing changed.")
            return
        try:
            saved = requests.put(f"{API_URL}/api/rfps/{document_id}/workshop-changes/review",
                                 json={"updates": updates}, timeout=120)
        except requests.RequestException as error:
            st.error(f"Could not save the decisions: {error}")
            return
        if saved.status_code >= 400:
            st.error(error_detail(saved, "Could not save the decisions."))
            return
        result = saved.json()
        note = f"Saved {result['saved']} decision(s); applied {result['applied']} to the requirements."
        if result["added"]:
            note += f" Added {', '.join(result['added'])}."
        if result["applied"]:
            note += " Update the fit and estimate of the changed items in step 4."
        st.session_state[f"changes-note-{document_id}"] = note
        st.rerun()
    note = st.session_state.pop(f"changes-note-{document_id}", None)
    if note:
        st.success(note)
    st.caption("An applied finding cannot be undone here; edit or reject the requirement in phase 1 step 2 instead.")


# Tab 4 ---------------------------------------------------------------------------------------------------------

REFRESH_STEPS = {"search": "Search", "classify": "Classify", "fit": "Review fit", "estimate": "Estimate",
                 "hours": "Review hours", "done": "Up to date"}


def _fit_label(fit: str | None) -> str:
    return FIT_LABELS.get(fit, fit) if fit else "\u2014"


def render_workshop_refresh(document_id: str) -> None:
    """Redo the evidence, fit and estimate of exactly the requirements the workshops changed, without phase 1."""
    data = get_json(f"/api/rfps/{document_id}/workshop-refresh", "Could not load the fit-gap update.")
    if data is None:
        return
    st.caption(
        "Approved answers (step 2) and accepted requirement changes (step 3) make the fit and the estimate of exactly "
        "those requirements out of date. Nothing else is redone. The results also show in phase 1 steps 3\u20135."
    )
    counts = data["counts"]
    rows = data["rows"]
    if not rows:
        st.info("Nothing to update yet. Approve answers in step 2 or accept requirement changes in step 3 first.")
        return
    metrics = st.columns(5)
    metrics[0].metric("To search & classify", counts["search"] + counts["classify"])
    metrics[1].metric("Fit to review", counts["fit"])
    metrics[2].metric("To estimate", counts["estimate"])
    metrics[3].metric("Hours to review", counts["hours"])
    metrics[4].metric("Up to date", counts["done"])

    st.markdown("**Step 1 \u00b7 Update evidence and fit**")
    waiting = counts["search"] + counts["classify"]
    if st.button(f"Search and classify {waiting} changed requirement(s)", key=f"refresh-start-{document_id}",
                 disabled=not waiting or not groq_configured,
                 help="Searches the Odoo documentation and classifies only the requirements whose wording or "
                      "client answers changed."):
        post_job(f"/api/rfps/{document_id}/workshop-refresh", document_id, "workshop_refresh",
                 "Could not start the fit-gap update.")
    render_job(document_id, "workshop_refresh")

    st.markdown("**Step 2 \u00b7 Review the new fit**")
    fit_rows = [row for row in rows if row["state"] == "fit"]
    if not fit_rows:
        st.caption("No fit is waiting for a decision.")
    else:
        if st.button(f"Approve the model's fit for all {len(fit_rows)}", key=f"refresh-approve-fit-{document_id}"):
            if put_json(f"/api/rfps/{document_id}/comparison-items/review",
                        [{"id": row["id"], "fit": row["model_fit"], "status": "approved", "note": row["fit_note"],
                          "apps": None} for row in fit_rows], "Could not save the fit decisions."):
                st.rerun()
        edited = st.data_editor(
            [{"id": row["id"], "ID": row["requirement_id"], "Requirement": row["text"], "Why": row["reason"],
              "Before": _fit_label(row["before_fit"]), "Model verdict": _fit_label(row["model_fit"]),
              "Fit": row["fit"], "Gaps": row["gaps"], "Rationale": row["rationale"], "Flags": row["flags"],
              "Decision": row["fit_decision"], "Note": row["fit_note"]} for row in fit_rows],
            hide_index=True, width="stretch", key=f"refresh-fit-editor-{document_id}",
            column_config={
                "id": None,
                "ID": st.column_config.TextColumn(disabled=True, width="small"),
                "Requirement": st.column_config.TextColumn(disabled=True, width="large"),
                "Why": st.column_config.TextColumn(disabled=True, width="small"),
                "Before": st.column_config.TextColumn(disabled=True, width="small",
                                                      help="The approved fit before the workshops."),
                "Model verdict": st.column_config.TextColumn(disabled=True, width="small"),
                "Fit": st.column_config.SelectboxColumn(options=list(FIT_LABELS), required=True, width="small"),
                "Gaps": st.column_config.TextColumn(disabled=True, width="medium"),
                "Rationale": st.column_config.TextColumn(disabled=True, width="large"),
                "Flags": st.column_config.TextColumn(disabled=True, width="medium"),
                "Decision": st.column_config.SelectboxColumn(options=REVIEW_STATUSES, required=True, width="small"),
                "Note": st.column_config.TextColumn(width="medium",
                                                    help="Required when you change the fit; the client reads it."),
            },
        )
        if st.button("Save fit decisions", key=f"refresh-save-fit-{document_id}"):
            if hasattr(edited, "to_dict"):
                edited = edited.to_dict("records")
            if put_json(f"/api/rfps/{document_id}/comparison-items/review",
                        [{"id": row["id"], "fit": row["Fit"], "status": row["Decision"], "note": row["Note"] or "",
                          "apps": None} for row in edited], "Could not save the fit decisions."):
                st.rerun()

    st.markdown("**Step 3 \u00b7 Estimate the changed requirements**")
    if st.button(f"Estimate {counts['estimate']} requirement(s)", key=f"refresh-estimate-{document_id}",
                 disabled=not counts["estimate"] or not groq_configured,
                 help="Estimates only the requirements with an approved fit whose estimate is out of date."):
        start_job(document_id, "estimate", "effort_estimate", False)
    render_job(document_id, "effort_estimate")

    st.markdown("**Step 4 \u00b7 Review the new hours**")
    hour_rows = [row for row in rows if row["state"] == "hours"]
    if not hour_rows:
        st.caption("No estimate is waiting for a decision.")
    else:
        if st.button(f"Approve all {len(hour_rows)} estimate(s)", key=f"refresh-approve-hours-{document_id}"):
            if put_json(f"/api/rfps/{document_id}/comparison-items/estimate-review",
                        [{"id": row["id"], "status": "approved", "hours": row["your_hours"],
                          "note": row["hours_note"]} for row in hour_rows], "Could not save the estimate decisions."):
                st.rerun()
        edited_hours = st.data_editor(
            [{"id": row["id"], "ID": row["requirement_id"], "Requirement": row["text"], "Why": row["reason"],
              "Before (h)": row["before_hours"], "Expected (h)": row["expected_hours"],
              "Your hours": row["your_hours"], "Flags": row["estimate_flags"], "Decision": row["hours_decision"],
              "Note": row["hours_note"]} for row in hour_rows],
            hide_index=True, width="stretch", key=f"refresh-hours-editor-{document_id}",
            column_config={
                "id": None,
                "ID": st.column_config.TextColumn(disabled=True, width="small"),
                "Requirement": st.column_config.TextColumn(disabled=True, width="large"),
                "Why": st.column_config.TextColumn(disabled=True, width="small"),
                "Before (h)": st.column_config.NumberColumn(disabled=True, format="%.1f", width="small",
                                                            help="The approved hours before the workshops."),
                "Expected (h)": st.column_config.NumberColumn(disabled=True, format="%.1f", width="small"),
                "Your hours": st.column_config.NumberColumn(min_value=0.0, format="%.1f", width="small",
                                                            help="Leave empty to use the expected hours."),
                "Flags": st.column_config.TextColumn(disabled=True, width="medium"),
                "Decision": st.column_config.SelectboxColumn(options=REVIEW_STATUSES, required=True, width="small"),
                "Note": st.column_config.TextColumn(width="medium"),
            },
        )
        if st.button("Save estimate decisions", key=f"refresh-save-hours-{document_id}"):
            if hasattr(edited_hours, "to_dict"):
                edited_hours = edited_hours.to_dict("records")
            payload = []
            for row in edited_hours:
                hours = row["Your hours"]
                hours = None if hours is None or (isinstance(hours, float) and math.isnan(hours)) else float(hours)
                payload.append({"id": row["id"], "status": row["Decision"], "hours": hours, "note": row["Note"] or ""})
            if put_json(f"/api/rfps/{document_id}/comparison-items/estimate-review", payload,
                        "Could not save the estimate decisions."):
                st.rerun()

    st.markdown("**Before and after the workshops**")
    compared = data["compared_hours"]
    if compared["before"] or compared["now"]:
        st.caption(f"Requirements with hours both before and now: {compared['before']:,.1f} h \u2192 "
                   f"{compared['now']:,.1f} h. Project total now: {data.get('total_hours') or 0:,.0f} h "
                   "(with base setup and allowances).")
    st.dataframe(
        [{"ID": row["requirement_id"], "Requirement": row["text"], "Why": row["reason"] or "\u2014",
          "Next step": REFRESH_STEPS[row["state"]], "Fit before": _fit_label(row["before_fit"]),
          "Fit now": _fit_label(row["fit"] if row["fit_decision"] == "approved" else None),
          "Hours before": row["before_hours"], "Hours now": row["hours"]} for row in rows],
        hide_index=True, width="stretch",
        column_config={"Hours before": st.column_config.NumberColumn(format="%.1f"),
                       "Hours now": st.column_config.NumberColumn(format="%.1f")},
    )
    if all(row["state"] == "done" for row in rows):
        st.success("Everything the workshops changed is classified and estimated. Go to step 5 for the next "
                   "questions and the new proposal version.")


# Tab 5 ---------------------------------------------------------------------------------------------------------

def render_contradictions(document_id: str) -> None:
    data = get_json(f"/api/rfps/{document_id}/workshop-contradictions", "Could not load the contradictions.")
    if data is None:
        return
    if data["conflicts_stale"]:
        st.warning("What the workshops said changed since the last check.")
    if st.button("Check for contradictions between workshops now", key=f"conflicts-check-{document_id}",
                 disabled=not groq_configured,
                 help="Runs automatically at the end of every answer matching or analysis. One request to "
                      f"{LLM_NAME} per batch of subjects discussed in two or more workshops."):
        try:
            checked = requests.post(f"{API_URL}/api/rfps/{document_id}/workshop-contradictions/check", timeout=300)
            if checked.status_code >= 400:
                st.error(error_detail(checked, "The check failed."))
            else:
                st.rerun()
        except requests.RequestException as error:
            st.error(f"The check failed: {error}")
    conflicts = data["between_workshops"]
    if conflicts:
        table = [{"conflict_id": c["conflict_id"], "Subject": c["local_label"], "Contradiction": c["local_summary"],
                  "What each workshop said": " | ".join(f"{s['transcript']}: {s['local_text']}"
                                                         for s in c["statements"]),
                  "Status": c["review"]["status"], "Resolution note": c["review"]["note"]} for c in conflicts]
        edited = st.data_editor(
            table, hide_index=True, width="stretch", key=f"conflicts-editor-{document_id}",
            column_config={
                "conflict_id": None,
                "Subject": st.column_config.TextColumn(disabled=True, width="medium"),
                "Contradiction": st.column_config.TextColumn(disabled=True, width="medium"),
                "What each workshop said": st.column_config.TextColumn(disabled=True, width="large"),
                "Status": st.column_config.SelectboxColumn(options=["open", "resolved"], required=True,
                                                           width="small"),
                "Resolution note": st.column_config.TextColumn(width="medium"),
            },
        )
        if hasattr(edited, "to_dict"):
            edited = edited.to_dict("records")
        if st.button("Save", key=f"conflicts-save-{document_id}"):
            updates = [{"conflict_id": row["conflict_id"], "status": row["Status"],
                        "note": row["Resolution note"] or ""} for row in edited]
            if put_json(f"/api/rfps/{document_id}/workshop-contradictions/review", {"updates": updates},
                        "Could not save."):
                st.rerun()
        st.caption("Settle a contradiction by accepting the right answer (step 2) or finding (above), then mark it "
                   "resolved here with a note.")
    elif data.get("checked_at"):
        st.caption(f"No contradictions found (checked {data['checked_at'][:16].replace('T', ' ')} UTC).")
    else:
        st.caption("Not checked yet: it needs two or more processed workshops that discuss the same subject.")


def render_gaps(document_id: str) -> None:
    data = get_json(f"/api/rfps/{document_id}/workshop-contradictions", "Could not load the assumptions.")
    if data is None:
        return
    st.caption(f"{data['not_discussed']} question(s) were not discussed in any workshop. They are not asked again: "
               "each becomes an assumption in the proposal and the workshop report once you approve it in step 2.")
    if data["assumptions"]:
        st.dataframe([{"Q": row["question_id"], "Topic": row["topic"], "Question": row["question"],
                       "Found": ANSWER_STATUS_LABELS.get(row["status"], row["status"]),
                       "Assumption": row["assumption"], "Approved": "Yes" if row["approved"] else "Not yet"}
                      for row in data["assumptions"]], hide_index=True, width="stretch",
                     column_config={"Assumption": st.column_config.TextColumn(width="large")})


# Tab 6 ---------------------------------------------------------------------------------------------------------

def render_workshop_summary(document_id: str) -> None:
    changes = get_json(f"/api/rfps/{document_id}/workshop-changes", "Could not load the summary.")
    if changes is None:
        return
    analysed = [row for row in changes["transcripts"] if row["analysed"]]
    if not analysed:
        st.info("Find the requirement changes of an approved transcript first (step 1, b).")
        return
    for transcript in analysed:
        date = f" \u00b7 {transcript['meeting_date']}" if transcript.get("meeting_date") else ""
        with st.expander(f"W{transcript['order']} \u00b7 {transcript['title']}{date}", expanded=len(analysed) == 1):
            if not transcript["summary"]:
                st.caption("No summary notes were found in this transcript.")
            for topic in transcript["summary"]:
                st.markdown(f"**{escape_html(topic['topic'])}**")
                for kind, label in NOTE_LABELS.items():
                    for note in topic.get(kind) or []:
                        segment = f" ({note['segment']})" if note.get("segment") else ""
                        st.markdown(f"- *{label}:* {escape_html(note['text'])}{segment}")
    st.caption("Names are shown restored for you only. The full summary is also in the workshop report.")


# Tab 7 ---------------------------------------------------------------------------------------------------------

def render_user_stories(document_id: str) -> None:
    stories = get_json(f"/api/rfps/{document_id}/user-stories", "Could not load the user stories.")
    if stories is None:
        return
    counts = stories["counts"]
    col_req, col_done, col_stories, col_stale = st.columns(4)
    col_req.metric("Requirements", counts["requirements"])
    col_done.metric("With stories", counts["with_stories"])
    col_stories.metric("User stories", counts["stories"])
    col_stale.metric("Out of date", counts["out_of_date"])
    if counts.get("without_story"):
        st.caption(f"{counts['without_story']} requirement(s) got no story from the model (too vague to test, or a "
                   "goal rather than a feature); \"Rewrite every story\" asks again.")
    st.caption(
        "One or two user stories with acceptance criteria per agreed requirement (non-software items and business "
        "goals are skipped), written from the requirement wording after the workshops, its approved fit and the "
        "client's approved answers. Requirements whose wording, fit or answers changed show as out of date and "
        f"are rewritten on the next run. About one {LLM_NAME} request per six requirements."
    )
    col_run, col_all = st.columns(2)
    written = counts["with_stories"] + counts.get("without_story", 0)
    if col_run.button("Write user stories" if not written else "Write missing and out-of-date stories",
                      key=f"stories-start-{document_id}", disabled=not groq_configured or not counts["requirements"]):
        post_job(f"/api/rfps/{document_id}/user-stories", document_id, "user_stories",
                 "Could not start the user stories.", {"redo_all": False})
    if written and col_all.button("Rewrite every story", key=f"stories-all-{document_id}",
                                                 disabled=not groq_configured):
        post_job(f"/api/rfps/{document_id}/user-stories", document_id, "user_stories",
                 "Could not start the user stories.", {"redo_all": True})
    render_job(document_id, "user_stories")
    if stories["rows"]:
        st.dataframe([{
            "Story": row["story_id"], "Requirement": row["requirement_id"], "Module": row["module"],
            "User story": f"As a {row['role']}, I want {row['want']}"
                          + (f", so that {row['so_that']}" if row["so_that"] else ""),
            "Acceptance criteria": "\n".join(f"- {c}" for c in row["acceptance_criteria"]),
        } for row in stories["rows"]], hide_index=True, width="stretch",
            column_config={"User story": st.column_config.TextColumn(width="large"),
                           "Acceptance criteria": st.column_config.TextColumn(width="large")})

    st.markdown("#### Exports")
    st.caption("Exports restore the original names: they are local documents for your team and the client. The "
               "workshop report holds the summary, the answers, the assumptions, the requirement changes, the "
               "contradictions and, as an annexure, the requirement compliance matrix after the workshops; it uses "
               "the proposal's Word template.")
    columns = st.columns(3)
    exports = [("workshop-report.docx", "Workshop report (.docx)", DOCX_MIME),
               ("user-stories.docx", "Requirements & user stories (.docx)", DOCX_MIME),
               ("user-stories.csv", "User stories (.csv)", CSV_MIME)]
    for column, (path, label, mime) in zip(columns, exports):
        if column.button(f"Prepare {label}", key=f"prepare-{path}-{document_id}"):
            try:
                response = requests.get(f"{API_URL}/api/rfps/{document_id}/{path}", timeout=120)
                response.raise_for_status()
                st.session_state[f"export-{path}-{document_id}"] = response.content
            except requests.RequestException as error:
                st.error(f"Could not build the export: {error}")
        content = st.session_state.get(f"export-{path}-{document_id}")
        if content:
            column.download_button(f"Download {label}", content, file_name=path, mime=mime,
                                   key=f"download-{path}-{document_id}")


# Tab 8 ---------------------------------------------------------------------------------------------------------

KIND_LABELS = {"rfp": "Phase 1 question", "follow_up": "Follow-up", "from_answer": "Raised by an answer",
               "discovery": "New discovery",
               "manual": "Added by you"}


def fetch_file(path: str, params: dict | None = None) -> bytes | None:
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=120)
        response.raise_for_status()
        return response.content
    except requests.RequestException:
        return None


def render_rounds(document_id: str) -> None:
    """Phase 2, step 5: the next round's questions and the proposal version after each workshop round."""
    note = st.session_state.pop(f"rounds-note-{document_id}", None)
    if note:
        st.success(note)
    rounds = get_json(f"/api/rfps/{document_id}/workshop-rounds", "Could not load the workshop rounds.")
    if rounds is None:
        return
    if not rounds["frozen"]:
        st.info("Find the answers of a workshop transcript first (step 1, a): that starts round 1 with the "
                "phase-1 questions.")
        return
    with st.expander(f"Workshop rounds so far ({len(rounds['rounds'])})"):
        render_round_table(document_id, rounds)
    render_next_questions(document_id, rounds)
    render_proposal_version(document_id, rounds)


def render_round_table(document_id: str, rounds: dict) -> None:
    st.dataframe([{
        "Round": row["round"], "Questions": row["questions"],
        "Of which": ", ".join(f"{count} {KIND_LABELS[kind].lower()}" for kind, count in row["by_kind"].items() if count),
        "Confirmed on": (row["sent_at"] or "")[:10], "Workshops": ", ".join(row["workshops"]) or "none yet",
        "Processed": "Yes" if row["processed"] else "No",
    } for row in rounds["rounds"]], hide_index=True, width="stretch")
    for row in rounds["rounds"]:
        if row["questions"] and row["round"] > 1:
            content = fetch_file(f"/api/rfps/{document_id}/workshop-rounds/{row['round']}/questions.docx")
            if content:
                st.download_button(f"Download round {row['round']} questions (.docx)", content,
                                   file_name=f"questions-round-{row['round']}.docx", mime=DOCX_MIME,
                                   key=f"round-questions-{row['round']}-{document_id}")


def render_proposal_version(document_id: str, rounds: dict) -> None:
    st.markdown("#### Proposal after this round")
    proposal = get_json(f"/api/rfps/{document_id}/proposal", "Could not load the proposal.")
    if proposal is None:
        return
    next_version = proposal.get("next_version") or 1
    current = proposal.get("version")
    completed = rounds.get("completed_round") or 0
    st.caption(
        f"Version v{next_version} is the proposal after round {completed}'s workshop"
        if completed else "Version v1 is the proposal before the workshops"
    )
    st.caption("The proposal's last annexure, \u201cOpen clarifications\u201d, lists the questions ticked above; with "
               "none left it is left out and this version is the final one. Rates, licences and modules are set in "
               "phase 1, step 6. Drafting again in the same round replaces that round's version; earlier versions "
               "are kept.")
    targets = len(rounds["point_targets"]) + len(rounds["discovery_targets"])
    draft = rounds.get("draft")
    if targets and not draft:
        st.warning("The next round's questions are not drafted yet: draft them above first, otherwise the open "
                   "clarifications annexure has only a placeholder.")
    elif draft and sum((rounds.get("not_in_draft") or {}).values()):
        st.warning("Something changed since the next round's questions were drafted: draft them again above first.")
    elif draft and not any(row.get("include") and row.get("question") for row in draft["questions"]):
        unticked = [row for row in draft["questions"] if row.get("impact") == "high" and row.get("question")]
        if unticked:
            st.warning(f"{len(unticked)} high-impact question(s) above are unticked, so the proposal treats them as "
                       "settled by its assumptions and has no open clarifications. Tick the ones the client must "
                       "still answer, save, and draft the proposal again.")
        else:
            st.info("No open questions: the proposal leaves out the open clarifications annexure and is final.")
    elif not targets and not draft and not any(row["round"] > completed for row in rounds["rounds"]
                                               if row["questions"]):
        st.info("No open questions: the proposal leaves out the open clarifications annexure and is final.")
    if st.button(f"Draft proposal v{next_version}" if current != next_version else f"Draft proposal v{next_version} again",
                 key=f"rounds-proposal-{document_id}", type="primary", disabled=not groq_configured):
        post_job(f"/api/rfps/{document_id}/proposal", document_id, "proposal", "Could not start the proposal draft.")
    render_job(document_id, "proposal")

    versions = proposal.get("versions") or []
    if not versions:
        if proposal.get("files"):
            st.caption("The last draft was made before versions were kept: draft again to save it as a version.")
        return
    labels = {f"v{entry['version']} \u00b7 after round {entry['round']}" if entry["round"]
              else f"v{entry['version']} \u00b7 before the workshops": entry for entry in reversed(versions)}
    chosen = labels[st.selectbox("Version", list(labels), key=f"rounds-version-{document_id}")]
    number = chosen["version"]
    st.caption(f"Drafted {(chosen.get('generated_at') or '')[:16].replace('T', ' ')} UTC.")
    files = chosen.get("files") or {}
    kinds = [("proposal", "Proposal (.docx)", "docx", DOCX_MIME), ("proposal_pdf", "Proposal (.pdf)", "pdf",
                                                                     "application/pdf"),
             ("commercial", "Commercial (.docx)", "docx", DOCX_MIME)]
    kinds = [kind for kind in kinds if kind[0] in files]
    columns = st.columns(max(len(kinds), 1) + 1)
    for column, (kind, label, extension, mime) in zip(columns, kinds):
        content = fetch_file(f"/api/rfps/{document_id}/proposal/file", {"kind": kind, "version": number})
        if content:
            column.download_button(f"Download v{number} {label}", content,
                                   file_name=f"{kind.removesuffix('_pdf')}-v{number}.{extension}", mime=mime,
                                   key=f"rounds-file-{kind}-{number}-{document_id}")

    changes = proposal.get("changes") if number == current else None
    if number != current:
        st.caption("\u201cWhat changed\u201d is shown for the latest version.")
        return
    if not changes or not changes.get("comparison"):
        st.caption("No earlier version is saved, so there is nothing to compare this version with yet.")
        return
    comparison, previous = changes["comparison"], changes["previous"]
    st.markdown(f"##### What changed since v{previous}")
    content = fetch_file(f"/api/rfps/{document_id}/proposal/changes.docx", {"version": number})
    if content:
        columns[-1].download_button(f"Download what changed v{previous}\u2192v{number} (.docx)", content,
                                    file_name=f"what-changed-v{previous}-v{number}.docx", mime=DOCX_MIME,
                                    key=f"rounds-changes-{number}-{document_id}")
    if comparison.get("unchanged"):
        st.info(f"v{number} has the same scope, figures and answers as v{previous}.")
        return
    if comparison["figures"]:
        st.dataframe([{"Item": row["label"], f"v{previous}": row["old"], f"v{number}": row["new"]}
                      for row in comparison["figures"]], hide_index=True, width="stretch")
    if comparison["modules_added"] or comparison["modules_removed"]:
        st.markdown("**Modules**: " + "; ".join(
            [f"added {module}" for module in comparison["modules_added"]]
            + [f"removed {module}" for module in comparison["modules_removed"]]))
    sections = [("requirements_added", "Requirements added"), ("requirements_changed", "Requirements changed"),
                ("requirements_removed", "Requirements removed")]
    for key, title in sections:
        rows = comparison[key]
        if not rows:
            continue
        with st.expander(f"{title} ({len(rows)})"):
            if key == "requirements_changed":
                st.dataframe([{"#": row["id"], f"In v{previous}": f"{row['old_text']} ({row['old_fit']})",
                               f"In v{number}": f"{row['new_text']} ({row['new_fit']})"} for row in rows],
                             hide_index=True, width="stretch")
            else:
                st.dataframe([{"#": row["id"], "Requirement": row["text"], "Delivered as": row["fit"]}
                              for row in rows], hide_index=True, width="stretch")
    for key, title in (("newly_confirmed", "Now confirmed by the client"), ("new_assumptions", "New assumptions")):
        if comparison[key]:
            with st.expander(f"{title} ({len(comparison[key])})"):
                for question in comparison[key]:
                    st.markdown(f"- {question}")


def render_next_questions(document_id: str, rounds: dict) -> None:
    next_round = rounds["current_round"] + 1
    st.markdown(f"#### Questions for the next workshop (round {next_round})")
    points, discoveries = rounds["point_targets"], rounds["discovery_targets"]
    opened = [row for row in points if row["mode"] == "open"]
    answered = [row for row in points if row["mode"] == "answered"]
    col_open, col_answered, col_discovery = st.columns(3)
    col_open.metric("Open points to look at", len(opened))
    col_answered.metric("Answers to look at", len(answered))
    col_discovery.metric("New or changed requirements", len(discoveries))
    st.caption(
        "The agent looks at everything the workshops reached: the missing part of each partly answered, deferred or "
        "undiscussed question; each answer, for something new it brings up (\u201cwe use BioTime\u201d \u2192 does it "
        "have an export?); and each requirement a workshop added or changed. A question is kept only when the "
        "unknown blocks the setup or changes scope or price; otherwise the agreed assumption stands. Each point is "
        "looked at once, and again only when a later workshop changes it. Tick \u201cMust ask\u201d in step 2 to force "
        "a question."
    )
    if points:
        with st.expander(f"Questions to look at ({len(points)})"):
            st.dataframe([{"Q": row["question_id"], "Look for": "Missing part" if row["mode"] == "open"
                           else "New point in the answer", "Must ask": "Yes" if row["forced"] else "",
                           "Asked in": ", ".join(f"R{n}" for n in row["asked_in"]), "Question": row["local_question"],
                           "Client said": row["local_answer"],
                           "Still open": row["local_open"] if row["mode"] == "open" else ""} for row in points],
                         hide_index=True, width="stretch")
    if discoveries:
        with st.expander(f"New or changed requirements to look at ({len(discoveries)})"):
            st.dataframe([{"#": row["requirement_id"], "Change": row["change"].capitalize(), "Module": row["module"],
                           "Requirement": row["local_text"]} for row in discoveries], hide_index=True, width="stretch")
    draft = rounds.get("draft")
    pending = sum((rounds.get("not_in_draft") or {}).values())
    if points or discoveries:
        if draft and pending:
            st.warning(f"{pending} point(s) changed or were added since the draft: draft again to include them.")
        elif draft:
            st.caption("The draft below covers everything listed above.")
        if st.button("Draft again" if draft else "Look at them and draft the questions",
                     key=f"rounds-draft-{document_id}", disabled=not groq_configured,
                     help=f"About one {LLM_NAME} request per eight points. A new draft replaces the current one."):
            post_job(f"/api/rfps/{document_id}/workshop-rounds/draft", document_id, "next_questions",
                     "Could not start drafting the questions.")
    elif not draft:
        st.success("Nothing left to ask: every question and every new or changed requirement has been looked at, and "
                   "what is still open is covered by agreed assumptions. The latest proposal version is the one to "
                   "agree on.")
    render_job(document_id, "next_questions")

    if draft:
        counts = draft.get("counts") or {}
        checked = (f"Looked at {counts.get('open_checked', 0)} open point(s), {counts.get('answered_checked', 0)} "
                   f"answer(s) and {counts.get('requirements_checked', 0)} new or changed requirement(s)")
        if not draft["questions"]:
            st.success(f"No questions needed for round {draft['round']}. {checked}: everything is clarified or "
                       "covered by agreed assumptions, so the latest proposal version can be treated as final.")
            if st.button("Close: nothing to ask", key=f"rounds-settle-empty-{document_id}", type="primary",
                         help="Keeps the assumptions; these points are not offered again unless a workshop changes "
                              "them."):
                settle_round_draft(document_id)
        else:
            st.markdown(
                f"**Draft for round {draft['round']}** \u00b7 {counts.get('follow_up', 0)} follow-up, "
                f"{counts.get('from_answer', 0)} raised by an answer, {counts.get('discovery', 0)} new discovery"
                + (f" \u00b7 {counts['optional']} optional (unticked)" if counts.get("optional") else ""))
            left_out = [f"{counts[key]} {label}" for key, label in (
                ("low_impact", "low-impact detail(s) left to the analysis"),
                ("merged", "question(s) merged into others that ask the same"),
                ("repeats", "repeat(s) of questions already asked")) if counts.get(key)]
            st.caption(f"{checked}; the rest needs no question." + (f" Left out: {', '.join(left_out)}." if left_out
                                                                    else "")
                       + " Ticked rows have a high impact (they block the setup or can change scope or price); "
                       "unticked rows are optional.")
            render_draft_editor(document_id, draft, next_round)
    if not draft or not draft["questions"]:
        with st.expander(f"Start round {next_round} without questions"):
            st.caption("For a workshop that is planned anyway: transcripts added from now on belong to round "
                       f"{next_round}, and the proposal after it becomes the next version.")
            if st.button(f"Start round {next_round}", key=f"rounds-empty-{document_id}"):
                send_round(document_id, False)


def render_draft_editor(document_id: str, draft: dict, next_round: int) -> None:
    table = [{"Include": row.get("include", True), "Kind": KIND_LABELS.get(row["kind"], row["kind"]),
              "Impact": (row.get("impact") or "").capitalize(),
              "Topic": row.get("topic") or "", "Question": row["local_question"],
              "Earlier question": row.get("earlier_question") or "",
              "Relates to": ", ".join(row.get("about") or []), "Check": " ".join(row.get("flags") or []),
              "id": row["id"]} for row in draft["questions"]]
    edited = st.data_editor(
        table, hide_index=True, width="stretch", num_rows="dynamic", key=f"rounds-draft-editor-{document_id}",
        column_order=["Include", "Kind", "Impact", "Topic", "Question", "Earlier question", "Relates to", "Check"],
        column_config={
            "Include": st.column_config.CheckboxColumn(width="small"),
            "Kind": st.column_config.TextColumn(disabled=True, width="small"),
            "Impact": st.column_config.TextColumn(disabled=True, width="small"),
            "Topic": st.column_config.TextColumn(width="small"),
            "Question": st.column_config.TextColumn(width="large"),
            "Earlier question": st.column_config.TextColumn(disabled=True, width="medium"),
            "Relates to": st.column_config.TextColumn(width="small"),
            "Check": st.column_config.TextColumn(disabled=True, width="medium"),
        },
    )
    if hasattr(edited, "to_dict"):
        edited = edited.to_dict("records")
    st.caption("Edit the wording, untick what you do not want to ask (its assumption stands), or add a row for a "
               "question of your own. You see original names; the saved text keeps the redaction placeholders for "
               "names already known.")

    def updates() -> list[dict]:
        rows = []
        for row in edited:
            if not (row.get("Question") or "").strip():
                continue
            rows.append({"id": row.get("id") or None, "question": row.get("Question") or "",
                         "topic": row.get("Topic") or "", "include": bool(row.get("Include", True)),
                         "about": [part.strip() for part in (row.get("Relates to") or "").split(",") if part.strip()]})
        return rows

    col_save, col_send, col_close = st.columns(3)
    if col_save.button("Save the draft", key=f"rounds-draft-save-{document_id}"):
        if save_round_draft(document_id, updates()):
            st.session_state[f"rounds-note-{document_id}"] = "Draft saved."
            st.rerun()
    confirm = col_send.checkbox(f"These are the final questions for round {next_round}",
                                key=f"rounds-send-ok-{document_id}")
    if col_send.button(f"Confirm round {next_round} questions", key=f"rounds-send-{document_id}", type="primary",
                       disabled=not confirm,
                       help="Sends nothing to anyone. It records the ticked questions as the ones asked in workshop "
                            f"{next_round}, so its transcripts can be uploaded as round {next_round} and matched "
                            "against them, and they are not drafted again."):
        if save_round_draft(document_id, updates()):
            send_round(document_id, True)
    if col_close.button("Close without asking", key=f"rounds-settle-{document_id}",
                        help="No new round: the assumptions stand, and these points are not offered again unless "
                             "a workshop changes them."):
        settle_round_draft(document_id)


def settle_round_draft(document_id: str) -> None:
    try:
        settled = requests.post(f"{API_URL}/api/rfps/{document_id}/workshop-rounds/settle", timeout=60)
    except requests.RequestException as error:
        st.error(f"Could not close the draft: {error}")
        return
    if settled.status_code >= 400:
        st.error(error_detail(settled, "Could not close the draft."))
        return
    result = settled.json()
    st.session_state[f"rounds-note-{document_id}"] = (
        f"Closed: {result['points']} question(s) and {result['requirements']} requirement(s) are settled with their "
        "assumptions.")
    st.rerun()


def save_round_draft(document_id: str, rows: list[dict]) -> bool:
    try:
        saved = requests.put(f"{API_URL}/api/rfps/{document_id}/workshop-rounds/draft", json={"questions": rows},
                             timeout=60)
    except requests.RequestException as error:
        st.error(f"Could not save the draft: {error}")
        return False
    if saved.status_code >= 400:
        st.error(error_detail(saved, "Could not save the draft."))
        return False
    return True


def send_round(document_id: str, with_questions: bool) -> None:
    try:
        sent = requests.post(f"{API_URL}/api/rfps/{document_id}/workshop-rounds/send",
                             json={"with_questions": with_questions}, timeout=60)
    except requests.RequestException as error:
        st.error(f"Could not start the round: {error}")
        return
    if sent.status_code >= 400:
        st.error(error_detail(sent, "Could not start the round."))
        return
    result = sent.json()
    st.session_state[f"rounds-note-{document_id}"] = (
        f"Round {result['round']} questions confirmed ({result['added']}). They are in the proposal's \u201cOpen "
        "clarifications\u201d annexure (draft the proposal again if you edited them after drafting it). After the "
        f"workshop, add its transcript in step 1 as round {result['round']}.")
    st.rerun()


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


def upload_rfp(uploaded_file) -> None:
    try:
        with st.spinner("Validating and extracting document\u2026"):
            response = requests.post(
                f"{API_URL}/api/rfps",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                timeout=(5, 300),
            )
        if response.status_code >= 400:
            st.error(error_detail(response, "The RFP could not be processed."))
            return
        uploaded_record = response.json()
        st.session_state["active_rfp_id"] = uploaded_record["id"]
        if uploaded_record["created"]:
            st.success(f"Saved new RFP \u00b7 {uploaded_record['original_name']}")
        elif uploaded_record.get("restored_original"):
            st.success(f"Restored the missing original file of {uploaded_record['original_name']}.")
        else:
            st.info(f"This exact file was already uploaded: opened {uploaded_record['original_name']}.")
    except requests.Timeout:
        st.error("RFP processing took too long. Try again or upload a smaller file.")
    except requests.RequestException as error:
        st.error(f"Could not reach the RFP API: {error}")


def render_source(record: dict, selected_id: str) -> None:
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
                st.markdown(f"<p class='source-ref'>{escape_html(section['reference'])}</p>", unsafe_allow_html=True)
                st.write(section["text"])
        original_response = requests.get(f"{API_URL}/api/rfps/{selected_id}/original", timeout=(5, 60))
        original_response.raise_for_status()
        st.download_button(
            "Download original RFP",
            data=original_response.content,
            file_name=record["original_name"],
            mime="application/pdf" if record["extension"] == "pdf" else DOCX_MIME,
            key=f"download-original-{selected_id}",
        )


with st.sidebar:
    st.markdown('<p class="eyebrow">RFP WORKSPACE</p>', unsafe_allow_html=True)
    try:
        listed_rfps = requests.get(f"{API_URL}/api/rfps", timeout=10)
        listed_rfps.raise_for_status()
        saved_documents = listed_rfps.json()
    except requests.RequestException as error:
        st.error(f"Could not load saved RFPs: {error}")
        saved_documents = []
    with st.expander("Upload a new RFP", expanded=not saved_documents):
        uploaded_file = st.file_uploader("PDF or DOCX", type=["pdf", "docx"],
                                         help=f"PDF or DOCX, up to {MAX_FILE_MB} MB.")
        if uploaded_file is not None and st.session_state.get("uploaded-rfp") != uploaded_file.file_id:
            st.session_state["uploaded-rfp"] = uploaded_file.file_id
            upload_rfp(uploaded_file)
            saved_documents = requests.get(f"{API_URL}/api/rfps", timeout=10).json()
    selected_id = None
    if saved_documents:
        document_by_label = {f"{item['original_name']} \u00b7 {item['uploaded_at'][:10]}": item["id"]
                             for item in saved_documents}
        labels = list(document_by_label)
        default_id = st.session_state.get("active_rfp_id")
        default_index = next((index for index, label in enumerate(labels)
                              if document_by_label[label] == default_id), 0)
        selected_id = document_by_label[st.selectbox("Open a saved RFP", labels, index=default_index)]
        st.session_state["active_rfp_id"] = selected_id
    st.markdown(
        '<p class="privacy">Original files are stored under data/uploads; extracted text and review records are in '
        'PostgreSQL. Only masked text is sent to the AI provider.</p>',
        unsafe_allow_html=True,
    )

if not selected_id:
    st.title("Start with the source.")
    st.write("Upload a PDF or DOCX RFP in the sidebar. The app extracts its text and references and saves it.")
    st.stop()

try:
    detail_response = requests.get(f"{API_URL}/api/rfps/{selected_id}", timeout=10)
    detail_response.raise_for_status()
    record = detail_response.json()
except requests.RequestException as error:
    st.error(f"Could not load this RFP record: {error}")
    st.stop()

st.markdown('<p class="eyebrow">RFP WORKSPACE</p>', unsafe_allow_html=True)
st.title(record["original_name"].rsplit(".", 1)[0])
PHASES = ["Phase 1 \u00b7 RFP to proposal", "Phase 2 \u00b7 Workshops after the deal is signed"]
phase_tabs = st.tabs(PHASES, key=f"phase-{selected_id}", on_change="rerun")
try:
    with phase_tabs[0]:
        if phase_tabs[0].open is not False:
            st.caption("Before the deal: read the RFP, check each requirement against Odoo, estimate it and draft "
                       "the proposal with the questions for the client. Work through steps 1 to 6 from top to bottom.")
            render_source(record, selected_id)
            render_requirement_review(selected_id, groq_configured)
    with phase_tabs[1]:
        if phase_tabs[1].open:
            render_phase2(selected_id)
except requests.RequestException as error:
    st.error(f"Could not load this RFP record: {error}")
