"""Streamlit UI for the RFP intake API."""

import hashlib
import os

import requests
import streamlit as st


API_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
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
        f"{len(redactions)} name(s) masked locally. {len(kept_terms)} capitalised term(s) were kept because "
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
            "what Groq receives. Keep the [SOURCE_INDEX=...] marker lines unchanged."
        )
        approved_text = st.text_area(
            "Text to send",
            value=preview["redacted_text"],
            height=360,
            key=f"preview-text-{document_id}",
        )
        consent_version = hashlib.sha256(approved_text.encode("utf-8")).hexdigest()[:12]
        consent = st.checkbox(
            "I reviewed this exact text and approve sending it to Groq for requirement extraction.",
            key=f"redaction-consent-{document_id}-{consent_version}",
        )
        if not groq_configured:
            st.info("Add GROQ_API_KEY to the local .env file, then recreate the API container to enable extraction.")
        if st.button(
            "Replace the current items" if replace_existing else "Extract requirements",
            disabled=not (consent and groq_configured),
            key=f"extract-requirements-{document_id}-{replace_existing}",
        ):
            try:
                with st.spinner("Extracting with Groq. Long RFPs take several minutes\u2026"):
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


def render_comparison(document_id: str) -> None:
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
        return
    if not comparison_items:
        return
    if st.button("Search Odoo documentation for evidence", key=f"search-odoo-{document_id}"):
        try:
            searched = requests.post(f"{API_URL}/api/rfps/{document_id}/comparison-items/search-odoo", timeout=300)
            if searched.status_code >= 400:
                st.error(error_detail(searched, "Odoo documentation search failed."))
            else:
                result = searched.json()
                st.success(
                    f"Searched {result['count']} items. {result['retrieval_candidate_count']} top passages "
                    f"meet the {result['similarity_threshold']:.2f} retrieval cutoff; "
                    f"{result['weak_retrieval_count']} are below it, "
                    f"and {result['keyword_only_count']} have keyword-only results."
                )
                st.rerun()
        except requests.RequestException as error:
            st.error(f"Could not search Odoo documentation: {error}")
    st.caption(
        "Search results are related documentation passages, not fit decisions. Standard vs custom "
        "classification is a separate, later step."
    )
    st.dataframe(comparison_items, hide_index=True, width="stretch")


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
            "to Groq in batches. Nothing is compared with Odoo at this stage."
        )
        render_extraction_controls(document_id, groq_configured, replace_existing=False)
        render_missed_items(document_id, payload)
        return

    with st.expander("Re-extract from the RFP (replaces the current items and review)"):
        render_extraction_controls(document_id, groq_configured, replace_existing=True)

    st.subheader("2. Review and approve")
    render_review_table(document_id, payload)
    render_missed_items(document_id, payload)

    st.subheader("3. Compare with Odoo documentation")
    render_comparison(document_id)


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

try:
    health = requests.get(f"{API_URL}/health", timeout=3)
    health.raise_for_status()
    groq_configured = health.json().get("groq_configured", False)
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
