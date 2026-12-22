"""Streamlit UI for the RFP intake API."""

import os
import hashlib

import requests
import streamlit as st


API_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
MAX_FILE_MB = int(os.environ.get("RFP_MAX_UPLOAD_MB", "100"))


def escape_html(value: str) -> str:
    """Escape references rendered in the small HTML style block."""
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def nullable(value):
    return None if value is None or str(value).strip() == "" else str(value).strip()


def render_requirement_review(document_id: str, groq_configured: bool) -> None:
    st.divider()
    st.subheader("Passage identification")
    st.caption(
        "This step identifies relevant passages from the extracted RFP text in smaller batches, preserving source wording and context. "
        "It may take a few minutes and uses several Groq requests. It does not compare requirements with Odoo or classify fit."
    )

    try:
        response = requests.get(f"{API_URL}/api/rfps/{document_id}/requirements", timeout=15)
        response.raise_for_status()
        items = response.json()["items"]
    except requests.RequestException as error:
        st.error(f"Could not load requirement records: {error}")
        return

    preview_key = f"redacted-preview-{document_id}"
    replace_key = f"replace-requirements-{document_id}"
    if items:
        st.subheader("Comparison-ready items")
        st.caption("Preparation reuses the saved, source-verified passages and does not make additional LLM calls.")
        if st.button("Prepare Odoo comparison items", key=f"prepare-comparison-{document_id}"):
            try:
                prepared = requests.post(f"{API_URL}/api/rfps/{document_id}/comparison-items/prepare", timeout=(5, 600))
                if prepared.status_code >= 400:
                    st.error(prepared.json().get("detail", "Could not prepare comparison items."))
                else:
                    st.success(f"Prepared {prepared.json()['count']} source-linked comparison item(s).")
                    st.rerun()
            except requests.RequestException as error:
                st.error(f"Could not prepare comparison items: {error}")
        try:
            comparison_response = requests.get(f"{API_URL}/api/rfps/{document_id}/comparison-items", timeout=15)
            comparison_response.raise_for_status()
            comparison_items = comparison_response.json()["items"]
            if comparison_items:
                st.caption("Prepared locally from saved source passages. No Odoo capability has been assessed yet.")
                st.dataframe(comparison_items, hide_index=True, use_container_width=True)
        except requests.RequestException as error:
            st.error(f"Could not load comparison items: {error}")
        if any(not item.get("source_context") for item in items):
            st.info(
                "These saved candidates were created by the earlier summary-based extractor. "
                "Choose the re-extract option below to replace them with full source wording."
            )
        rows = [
            {
                "id": item["id"],
                "RFP Document ID": item["rfp_id"],
                "Requirement ID": item["requirement_id"],
                "Source requirement ID": item["source_requirement_id"] or "",
                "Kind": item["record_kind"],
                "Requirement type": item["requirement_type"] or "",
                "Module": item["module"] or "",
                "Priority": item["priority"] or "",
                "Full source requirement": item["requirement_text"],
                "Source context": item.get("source_context", ""),
                "Source section": item.get("source_reference", "Document"),
                "Confidence": item["confidence"],
                "Review status": item["review_status"],
            }
            for item in items
        ]
        edited = st.data_editor(
            rows,
            hide_index=True,
            use_container_width=True,
            key=f"requirements-editor-{document_id}",
            column_config={
                "id": None,
                "RFP Document ID": st.column_config.TextColumn(disabled=True, width="medium"),
                "Requirement ID": st.column_config.TextColumn(disabled=True, width="small"),
                "Source requirement ID": st.column_config.TextColumn(disabled=True, width="small"),
                "Kind": st.column_config.TextColumn(width="medium", required=True),
                "Requirement type": st.column_config.TextColumn(width="medium"),
                "Priority": st.column_config.TextColumn(width="small"),
                "Confidence": st.column_config.NumberColumn(disabled=True, format="%.2f", width="small"),
                "Review status": st.column_config.SelectboxColumn(
                    options=["pending_review", "approved", "rejected"], required=True
                ),
                "Full source requirement": st.column_config.TextColumn(width="large", required=True),
                "Source context": st.column_config.TextColumn(width="large"),
                "Source section": st.column_config.TextColumn(disabled=True, width="medium"),
            },
        )
        approved_count = sum(item.get("review_status") == "approved" for item in items)
        if approved_count == len(items):
            st.success("All identified passages are approved. Coverage audit findings still need to be resolved before comparison.")
        else:
            st.info(f"{approved_count}/{len(items)} identified passages approved.")
        if st.button("Save requirement review", key=f"save-requirements-{document_id}"):
            updates = [
                {
                    "id": row["id"],
                    "requirement_text": row["Full source requirement"],
                    "record_kind": row["Kind"],
                    "requirement_type": nullable(row["Requirement type"]),
                    "module": nullable(row["Module"]),
                    "priority": nullable(row["Priority"]),
                    "review_status": row["Review status"],
                }
                for row in edited.to_dict("records")
            ]
            try:
                saved = requests.put(
                    f"{API_URL}/api/rfps/{document_id}/requirements",
                    json=updates,
                    timeout=30,
                )
                if saved.status_code >= 400:
                    st.error(saved.json().get("detail", "Could not save the review."))
                else:
                    st.success(f"Saved review for {saved.json()['updated']} item(s).")
                    st.rerun()
            except requests.RequestException as error:
                st.error(f"Could not save the review: {error}")


        prepare_label = "Prepare edited redacted preview to re-extract"
        prepare_key = f"prepare-reextract-preview-{document_id}"
    else:
        prepare_label = "Prepare locally redacted preview"
        prepare_key = f"prepare-preview-{document_id}"

    if st.button(prepare_label, key=prepare_key):
        try:
            preview_response = requests.get(
                f"{API_URL}/api/rfps/{document_id}/requirements/redacted-preview", timeout=60
            )
            if preview_response.status_code >= 400:
                st.error(preview_response.json().get("detail", "Could not redact the source text."))
            else:
                st.session_state[preview_key] = preview_response.json()
                st.session_state[replace_key] = bool(items)
        except requests.RequestException as error:
            st.error(f"Could not prepare the redacted preview: {error}")

    preview = st.session_state.get(preview_key)
    if preview:
        with st.expander("Review text after local name/contact redaction", expanded=True):
            st.caption(
                "Edit this text to remove missed personal details or correct false redactions. "
                "The edited text below is what Groq receives. Do not put real personal details back in."
            )
            approved_text = st.text_area(
                "Review and edit the text that will be sent",
                value=preview["redacted_text"],
                height=360,
                key=f"preview-text-{document_id}",
            )
            consent_version = hashlib.sha256(approved_text.encode("utf-8")).hexdigest()[:12]
            consent = st.checkbox(
                "I reviewed this exact edited text and approve sending it to Groq for requirement extraction.",
                key=f"redaction-consent-{document_id}-{consent_version}",
            )
            if not groq_configured:
                st.info("Add GROQ_API_KEY to the local .env file, then recreate the API container to enable extraction.")
            if st.button(
                "Replace requirement candidates" if st.session_state.get(replace_key) else "Extract requirement candidates",
                disabled=not (consent and groq_configured),
                key=f"extract-requirements-{document_id}-{bool(st.session_state.get(replace_key))}",
            ):
                try:
                    with st.spinner("Extracting requirement candidates with Groqâ€¦"):
                        result = requests.post(
                            f"{API_URL}/api/rfps/{document_id}/requirements/extract",
                            json={
                                "approved_text": approved_text,
                                "replace_existing": bool(st.session_state.get(replace_key)),
                            },
                            timeout=(5, 300),
                        )
                    if result.status_code >= 400:
                        st.error(result.json().get("detail", "Requirement extraction failed."))
                    else:
                        st.session_state.pop(preview_key, None)
                        st.session_state.pop(replace_key, None)
                        payload = result.json()
                        st.success(f"Created {len(payload['items'])} candidate item(s). Review each before approval.")
                        if payload.get("unverified_count", 0):
                            st.warning(
                                f"{payload['unverified_count']} candidate(s) were left out because their wording "
                                "could not be verified in the RFP text. Check the extracted text and add any missing "
                                "requirements during review."
                            )
                        st.rerun()
                except requests.RequestException as error:
                    st.error(f"Could not extract requirements: {error}")

st.set_page_config(page_title="RFP Intake | Odoo Consulting", page_icon="ðŸ“„", layout="centered")
st.markdown(
    """
    <style>
      .block-container {max-width:900px;padding-top:2.4rem}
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
st.caption(f"PDF or DOCX Â· Up to {MAX_FILE_MB} MB")

if uploaded_file is not None:
    try:
        with st.spinner("Validating and extracting documentâ€¦"):
            response = requests.post(
                f"{API_URL}/api/rfps",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                timeout=(5, 300),
            )
        if response.status_code >= 400:
            detail = response.json().get("detail", "The RFP could not be processed.")
            st.error(detail)
            st.stop()
        uploaded_record = response.json()
        st.session_state["active_rfp_id"] = uploaded_record["id"]
        if uploaded_record["created"]:
            st.success(f"Saved new RFP Â· Document ID {uploaded_record['id']} Â· {uploaded_record['original_name']}")
        elif uploaded_record.get("restored_original"):
            st.success(
                "Restored the missing original file and reused its existing RFP record Â· "
                f"Document ID {uploaded_record['id']} Â· {uploaded_record['original_name']}"
            )
        else:
            st.info(
                "This exact file was already uploaded. Reusing its existing RFP record Â· "
                f"Document ID {uploaded_record['id']} Â· {uploaded_record['original_name']}"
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
        f"{item['original_name']} Â· {item['uploaded_at'][:10]} Â· {item['id'][:8]}": item["id"]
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
