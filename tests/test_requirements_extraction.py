"""Offline tests for redaction, label normalisation and verbatim-verified extraction."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from api import llm
from api import requirements_extraction as rx


REFERENCE_DOCS = [
    # Stands in for the Odoo documentation corpus: ordinary lowercase business vocabulary.
    "Create sales orders and purchase orders. Track internal orders, vendor bills and receivable "
    "accounts. Use budget uploads, evaluation scores, records and general ledger reports. " * 3
]


@pytest.fixture(scope="module")
def vocabulary() -> rx.Vocabulary:
    return rx.build_vocabulary(REFERENCE_DOCS)


def test_comparison_text_normalises_dashes_and_spacing():
    assert rx._comparison_text("Multi\u2013entity   set\u2011up") == "multi entity set up"


def test_business_terms_are_kept_and_names_are_masked(vocabulary):
    sections = [
        {"reference": "Page 1", "text": "Contact: Abhinandan Kumar\nPhone: +91 98765 43210\nabhinandan.kumar@example.com"},
        {"reference": "Page 2", "text": "Zentrix Global plans a new ERP.\nSales Orders are not linked to Internal Orders."},
        {"reference": "Page 3", "text": "Zentrix Global will evaluate bids. Mr. Ravi Prasad approves."},
    ]
    result = rx.redact_sections(sections, vocabulary)

    assert "abhinandan.kumar@example.com" not in result.text
    assert "[EMAIL_1]" in result.text and "Phone: [PHONE_1]" in result.text
    # The originals are kept locally so the proposal can restore them.
    assert result.replacements["[EMAIL_1]"] == "abhinandan.kumar@example.com"
    assert result.replacements["[PHONE_1]"] == "+91 98765 43210"
    assert rx.restore_redactions(result.blocks[0]["text"], result.replacements).endswith("abhinandan.kumar@example.com")
    assert "Abhinandan Kumar" not in result.text
    assert "Sales Orders" in result.text and "Internal Orders" in result.text
    # Every occurrence of a masked name is replaced, not only those NER spotted.
    assert "Zentrix" not in result.text
    originals = set(result.replacements.values())
    assert any("Zentrix" in value for value in originals)
    assert rx.restore_redactions(result.blocks[1]["text"], result.replacements).startswith("Zentrix Global")


def test_email_name_parts_mask_names_ner_misses(vocabulary):
    sections = [
        {"reference": "Page 1", "text": "Responsible: Qorvath Ilmenski/Team"},
        {"reference": "Page 9", "text": "Write to qorvath.ilmenski@zentrixgroup.com. Zentrix Sales Orders apply."},
    ]
    result = rx.redact_sections(sections, vocabulary)
    for name in ("Qorvath", "Ilmenski", "Zentrix"):
        assert name not in result.text
    assert "Sales Orders" in result.text


def test_keep_terms_unmask_chosen_terms(vocabulary):
    sections = [{"reference": "Page 1", "text": "Data moves from Tallyx Prime to the new system. Ravi Prasad owns it."}]
    masked = rx.redact_sections(sections, vocabulary)
    kept = rx.redact_sections(sections, vocabulary, keep_terms=["Tallyx Prime"])
    if "Tallyx Prime" not in masked.text:
        assert "Tallyx Prime" in kept.text
    assert "Tallyx Prime" in kept.kept_terms or "Tallyx Prime" in kept.text


def test_preview_round_trip_keeps_markers(vocabulary):
    sections = [{"reference": "Page 1", "text": "Reporting must be real time."}]
    result = rx.redact_sections(sections, vocabulary)
    edited = result.text.replace("real time", "real-time")
    blocks = rx.parse_approved_preview(edited, result.blocks)
    assert blocks[0]["text"] == "Reporting must be real-time."
    with pytest.raises(ValueError):
        rx.parse_approved_preview("no markers here", result.blocks)


def test_rfp_defined_acronyms_are_kept():
    vocabulary = rx._document_vocabulary(
        "the master data management (MDM) process is slow", rx.Vocabulary()
    )
    assert rx._is_business_term("MDM", vocabulary)
    assert not rx._is_business_term("Zentrix", vocabulary)


@pytest.mark.parametrize(
    ("kind", "requirement_type", "derived", "expected_kind", "expected_type", "flagged"),
    [
        ("Requirement", "Functional", None, "requirement", "functional", False),
        ("vendor instruction", None, None, "unclassified", None, True),
        ("pain_point", "reporting", None, "pain_point", "reporting", True),
        ("pain_point", "reporting", "The solution must report live.", "pain_point", "reporting", False),
        ("submission_instruction", "functional", "ignored", "submission_instruction", None, False),
        ("requirement", "made-up", None, "requirement", None, True),
    ],
)
def test_normalize_labels(kind, requirement_type, derived, expected_kind, expected_type, flagged):
    candidate = rx.RequirementCandidate(
        requirement_text="x", record_kind=kind, requirement_type=requirement_type, derived_requirement=derived
    )
    rx._normalize_labels(candidate)
    assert candidate.record_kind == expected_kind
    assert candidate.requirement_type == expected_type
    assert bool(candidate.review_flags) is flagged
    if expected_kind != "pain_point":
        assert candidate.derived_requirement is None


class FakeCompletions:
    def __init__(self, responses: list[dict]):
        self.responses = list(responses)
        self.messages: list[list[dict]] = []

    def create(self, *, messages, **_kwargs):
        self.messages.append(messages)
        content = json.dumps(self.responses.pop(0))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def run_extraction(monkeypatch, blocks, responses, chunk_chars="2800"):
    completions = FakeCompletions(responses)
    monkeypatch.setattr(llm, "OpenAI", lambda **_kwargs: SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_BATCH_DELAY_SECONDS", "0")
    monkeypatch.setenv("RFP_EXTRACTION_CHUNK_CHARS", chunk_chars)
    candidates, unverified = rx.extract_requirement_candidates(blocks, api_key="test", model="test")
    return candidates, unverified, completions


def test_extraction_verifies_splits_and_orders(monkeypatch):
    blocks = [
        {"source_index": 0, "reference": "Page 6", "text": "FINANCE: General Ledger, Accounts Payable, Fixed Assets"},
        {"source_index": 1, "reference": "Page 8", "text": "Reports take two days to prepare."},
    ]
    response = {
        "items": [
            # Deliberately out of document order.
            {"requirement_text": "Reports take two days to prepare.", "record_kind": "pain_point",
             "requirement_type": "reporting", "derived_requirement": "The solution must provide live reports.",
             "confidence": 0.8, "review_flags": []},
            {"requirement_text": "Fixed Assets", "record_kind": "requirement", "requirement_type": "functional",
             "module": "FINANCE", "confidence": 0.9, "review_flags": []},
            {"requirement_text": "General Ledger", "record_kind": "requirement", "requirement_type": "functional",
             "module": "FINANCE", "confidence": 0.9, "review_flags": []},
            {"requirement_text": "Accounts Payable", "record_kind": "requirement", "requirement_type": "functional",
             "module": "FINANCE", "confidence": 0.9, "review_flags": []},
            {"requirement_text": "Accounts Payable", "record_kind": "requirement", "requirement_type": "functional",
             "module": "FINANCE", "confidence": 0.9, "review_flags": []},
            {"requirement_text": "A paraphrase that is not in the RFP", "record_kind": "requirement",
             "confidence": 0.5, "review_flags": []},
        ],
        # Already represented by the split items, so it must not become a gap item.
        "coverage_gaps": ["FINANCE: General Ledger, Accounts Payable, Fixed Assets"],
        "unexpected_key": True,
    }
    candidates, unverified, _ = run_extraction(monkeypatch, blocks, [response])

    assert [c.requirement_text for c in candidates] == [
        "General Ledger", "Accounts Payable", "Fixed Assets", "Reports take two days to prepare.",
    ]
    assert candidates[0].source_reference == "Page 6" and candidates[0].module == "FINANCE"
    assert candidates[-1].derived_requirement == "The solution must provide live reports."
    assert unverified == ["A paraphrase that is not in the RFP"]


def test_uncovered_gap_is_kept_for_review(monkeypatch):
    blocks = [{"source_index": 0, "reference": "Page 2", "text": "The system must support multi-currency invoicing."}]
    response = {"items": [], "coverage_gaps": ["The system must support multi-currency invoicing."]}
    candidates, unverified, _ = run_extraction(monkeypatch, blocks, [response])
    assert len(candidates) == 1 and candidates[0].record_kind == "possible_coverage_gap"
    assert unverified == []


def test_later_batches_get_preceding_context(monkeypatch):
    blocks = [
        {"source_index": 0, "reference": "Page 1", "text": "PROCUREMENT\n" + "Vendor onboarding. " * 30},
        {"source_index": 1, "reference": "Page 2", "text": "Purchase approvals. " * 30},
    ]
    responses = [{"items": [], "coverage_gaps": []}, {"items": [], "coverage_gaps": []}]
    _candidates, _unverified, completions = run_extraction(monkeypatch, blocks, responses, chunk_chars="700")
    assert len(completions.messages) == 2
    assert "PRECEDING CONTEXT" not in completions.messages[0][1]["content"]
    assert "PRECEDING CONTEXT" in completions.messages[1][1]["content"]


def test_system_prompt_lists_every_kind():
    prompt = rx._system_prompt()
    for kind in rx.RECORD_KINDS:
        assert f"- {kind}:" in prompt
    assert "business Never" not in prompt


def test_redaction_is_deterministic(vocabulary):
    # The preview and the extraction redact separately; placeholders must line up exactly.
    sections = [
        {"reference": "Page 1", "text": "Owners: Qorvath Ilmenski, Belvra Tosk and Zentrix Global."},
        {"reference": "Page 2", "text": "qorvath.ilmenski@zentrixgroup.com, belvra.tosk@zentrixgroup.com"},
    ]
    first = rx.redact_sections(sections, vocabulary)
    for _ in range(3):
        again = rx.redact_sections(sections, vocabulary)
        assert again.text == first.text and again.replacements == first.replacements


def test_items_split_from_one_listing_sentence_get_that_sentence_back():
    from api.requirements_extraction import list_statements

    context = ("Automation & Efficiency\nAutomate repetitive tasks such as invoicing, payroll, inventory updates, "
               "customer\nrelationship management and procurement to reduce manual work and human error.")
    other_context = "Automate repetitive tasks such as invoicing, payroll, inventory updates, customer\nrelationship"
    items = [{"id": "a", "requirement_text": "invoicing", "source_index": 4, "source_context": context},
             {"id": "b", "requirement_text": "payroll", "source_index": 4, "source_context": other_context},
             {"id": "c", "requirement_text": "customer relationship management", "source_index": 4,
              "source_context": context},
             {"id": "d", "requirement_text": "procurement", "source_index": 4, "source_context": context},
             {"id": "e", "requirement_text": "inventory updates", "source_index": 4, "source_context": context}]
    statements = list_statements(items)
    assert statements["a"] == "Automate repetitive tasks such as invoicing to reduce manual work and human error."
    assert statements["c"] == ("Automate repetitive tasks such as customer relationship management to reduce manual "
                               "work and human error.")
    # Its own context cuts the sentence off; a sibling's context holds all of it.
    assert statements["b"] == "Automate repetitive tasks such as payroll to reduce manual work and human error."

    # A list laid out like a table has no sentence around it: the items keep their own wording.
    table = "1.) FINANCE\nGeneral Ledger (GL), Accounts Payable (AP),\nAccount Receivable (AR), [ORG_2]"
    rows = [{"id": str(n), "requirement_text": text, "source_index": 7, "source_context": table}
            for n, text in enumerate(["General Ledger (GL)", "Accounts Payable (AP)", "Account Receivable (AR)"])]
    assert list_statements(rows) == {}
    title_case = "7.) FIELD SERVICE\nOnsite Service Management, Service Request Management, Spares Parts Inventory"
    rows = [{"id": str(n), "requirement_text": text, "source_index": 8, "source_context": title_case}
            for n, text in enumerate(["Onsite Service Management", "Service Request Management"])]
    assert list_statements(rows) == {}
    # A single item, or text that is more than a list element, is left alone.
    assert list_statements(items[:1]) == {}


def test_openai_provider_uses_its_own_key_model_and_address(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BATCH_DELAY_SECONDS", raising=False)
    assert (llm.provider_label(), llm.api_key(), llm.model_name(), llm.batch_delay()) == ("OpenAI", "sk-test", "gpt-5.4-mini", 0)
    built = {}

    def fake_openai(**kwargs):
        built.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: k)))

    monkeypatch.setattr(llm, "OpenAI", fake_openai)
    client = llm.llm_client("sk-test")
    assert built["base_url"] is None  # the SDK's default OpenAI address
    sent = client.chat.completions.create(model="gpt-5.4-mini", response_format={"type": "json_object"},
                                          messages=[{"role": "system", "content": "List items."},
                                                    {"role": "user", "content": "text"}])
    assert sent["messages"][0]["content"].endswith("Answer in JSON.")  # OpenAI's JSON mode needs the word
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    assert llm.provider_label() == "Groq" and llm.key_name() == "GROQ_API_KEY"
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    with pytest.raises(ValueError):
        llm.provider()
