"""Offline tests for phase 2 steps 3-6: answer review, requirement changes, contradictions, user stories, exports.
A scripted stub replaces the LLM."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from docx import Document

from api import effort_estimate, odoo_classify, workshop_analysis as wan, workshop_outputs as wo, workshop_review as wr


def scripted_client(answers: list, calls: list | None = None):
    queue = list(answers)

    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        if not queue:
            pytest.fail("unexpected request")
        payload = queue.pop(0)
        content = payload if isinstance(payload, str) else json.dumps(payload)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


QUESTIONS = [
    {"id": "Q-001", "topic": "Users", "question": "How many users need Accounting?", "about": ["REQ-004"]},
    {"id": "Q-002", "topic": "Purchasing", "question": "How many approval levels?", "about": ["REQ-013", "app:purchase"]},
    {"id": "Q-003", "topic": "Project", "question": "When is go-live?", "about": ["app:project"]},
]


def row(question_id: str, status: str, answer: str = "", open_part: str = "") -> dict:
    question = next(q for q in QUESTIONS if q["id"] == question_id)
    return {"question_id": question_id, "topic": question["topic"], "question": question["question"],
            "about": question["about"], "status": status, "answer": answer, "open": open_part}


# --- Answer review (step 3) ------------------------------------------------------------------------------------

def test_suggestions_turn_every_status_into_an_answer_or_an_assumption():
    assert wr.suggested_answer_review(row("Q-001", "answered", "Twelve users.")) == {
        "answer": "Twelve users.", "assumption": ""}
    partial = wr.suggested_answer_review(row("Q-002", "partial", "Two levels above 5,000.", "below 5,000"))
    assert partial["answer"] == "Two levels above 5,000." and "below 5,000" in partial["assumption"]
    deferred = wr.suggested_answer_review(row("Q-003", "deferred", "They will confirm next week."))
    assert deferred["assumption"].startswith("The client will confirm")
    missing = wr.suggested_answer_review(row("Q-003", "not_discussed"))
    assert missing["answer"] == "" and "When is go-live?" in missing["assumption"]


def test_review_rows_flag_answers_that_changed_since_the_decision():
    rows = [row("Q-001", "answered", "Twelve users."), row("Q-002", "not_discussed")]
    stored = wr.save_answer_reviews({}, [{"question_id": "Q-001", "status": "approved", "answer": " Twelve  users. ",
                                          "assumption": ""}], rows)
    assert stored["Q-001"] == {"status": "approved", "answer": "Twelve users.", "assumption": "",
                               "needs_clarity": False, "based_on": "Twelve users."}
    reviewed = wr.answer_review_rows(rows, stored)
    assert reviewed[0]["review"]["changed_since_review"] is False
    assert reviewed[1]["review"]["status"] == "pending" and reviewed[1]["review"]["assumption"]
    later = wr.answer_review_rows([row("Q-001", "answered", "Fifteen users."), rows[1]], stored)
    assert later[0]["review"]["changed_since_review"] is True
    with pytest.raises(ValueError):
        wr.save_answer_reviews({}, [{"question_id": "Q-999", "status": "approved"}], rows)


def test_approved_answers_attach_to_requirements_and_project_context():
    stored = {"Q-001": {"status": "approved", "answer": "Twelve users.", "assumption": ""},
              "Q-002": {"status": "approved", "answer": "", "assumption": "Two levels."},
              "Q-003": {"status": "approved", "answer": "Go-live in March.", "assumption": ""}}
    answers = wr.approved_answers(QUESTIONS, stored)
    by_requirement = wr.clarifications_by_requirement(answers)
    assert set(by_requirement) == {"REQ-004", "REQ-013"}  # app: references are not requirements
    assert by_requirement["REQ-013"][0]["assumption"] == "Two levels."
    assert wr.project_context_lines(answers) == ["Confirmed by the client: Go-live in March."]

    items = [{"id": "a", "requirement_id": "REQ-004"}, {"id": "b", "requirement_id": "REQ-099"},
             {"id": "c", "requirement_id": "REQ-013", "clarifications": by_requirement["REQ-013"]}]
    changed = wr.with_clarifications(items, by_requirement)
    assert [item["id"] for item in changed] == ["a"]  # b has none, c is unchanged
    removed = wr.with_clarifications(items[2:], {})
    assert removed == [{"id": "c", "requirement_id": "REQ-013"}]


def test_rejected_or_pending_decisions_are_not_used():
    stored = {"Q-001": {"status": "rejected", "answer": "Twelve users."}, "Q-002": {"status": "pending",
                                                                                    "answer": "Two."}}
    assert wr.approved_answers(QUESTIONS, stored) == []
    outcomes = [r["outcome"] for r in wr.proposal_clarifications(QUESTIONS, {
        "Q-001": {"status": "approved", "answer": "Twelve.", "assumption": ""},
        "Q-002": {"status": "approved", "answer": "", "assumption": "Two levels."}})]
    assert outcomes == ["confirmed", "assumed", "open"]


def test_clarifications_change_keys_only_when_present_and_reach_the_prompts():
    item = {"id": "a", "requirement_id": "REQ-004", "comparison_text": "Multi-currency invoicing", "module": "Finance",
            "classification": {"fit": "standard"}, "classification_review": {"status": "approved", "fit": "standard"}}
    before = (effort_estimate.estimate_key(item), odoo_classify.classification_key(item))
    assert (effort_estimate.estimate_key(dict(item)), odoo_classify.classification_key(dict(item))) == before
    clarified = {**item, "clarifications": [{"question_id": "Q-001", "question": "Which currencies?",
                                             "answer": "EUR and USD.", "assumption": ""}]}
    assert effort_estimate.estimate_key(clarified) != before[0]
    assert odoo_classify.classification_key(clarified) != before[1]
    assert "EUR and USD." in odoo_classify._requirement_block(1, clarified)
    assert "EUR and USD." in effort_estimate._requirement_block(1, clarified, [])


def test_frozen_questions_stop_new_estimate_questions():
    assert effort_estimate.NO_QUESTIONS in effort_estimate._system_prompt("18.0", ask_questions=False)
    assert effort_estimate.NO_QUESTIONS not in effort_estimate._system_prompt("18.0")


# --- Requirement changes (step 4) ------------------------------------------------------------------------------

REQUIREMENTS = [
    {"id": "r1", "requirement_id": "REQ-001", "record_kind": "requirement", "review_status": "approved",
     "module": "Purchasing", "requirement_text": "Purchase orders need one approval by the manager."},
    {"id": "r2", "requirement_id": "REQ-002", "record_kind": "requirement", "review_status": "approved",
     "module": "Inventory", "requirement_text": "Barcode scanning in the warehouse for receipts."},
    {"id": "r3", "requirement_id": "REQ-003", "record_kind": "requirement", "review_status": "rejected",
     "module": "Sales", "requirement_text": "Purchase approval reports for sales."},
]

SEGMENTS = [
    {"id": "S-001", "speaker": "[SPEAKER_1]", "time": "00:01:00",
     "text": "Purchase orders above 5,000 need two approvals, the manager and then the finance head."},
    {"id": "S-002", "speaker": "[SPEAKER_2]", "time": "00:03:00",
     "text": "We do not need barcode scanning any more, the warehouse is closing."},
    {"id": "S-003", "speaker": "[SPEAKER_2]", "time": "00:05:00",
     "text": "We also want a customer portal where clients download their invoices."},
]

READING = {
    "statements": [
        {"kind": "need", "text": "Purchase orders above 5,000 need two approvals.", "module": "Purchasing",
         "quotes": [{"segment": "S-001", "quote": "above 5,000 need two approvals"}]},
        {"kind": "drop", "text": "Barcode scanning is no longer needed.", "module": "Inventory",
         "quotes": [{"segment": "S-002", "quote": "We do not need barcode scanning any more"}]},
        {"kind": "need", "text": "Customer portal to download invoices.", "module": "Portal",
         "quotes": [{"segment": "S-003", "quote": "a customer portal where clients download their invoices"}]},
        {"kind": "need", "text": "Invented need.", "quotes": [{"segment": "S-003", "quote": "words never said"}]},
    ],
    "notes": [
        {"topic": "Purchasing", "kind": "to_be", "text": "Two approval levels above 5,000.", "segment": "S-001"},
        {"topic": "purchasing", "kind": "decision", "text": "Finance head approves second.", "segment": "1"},
        {"topic": "Warehouse", "kind": "unknown", "text": "Ignored kind."},
    ],
}

MATCHES = {"results": [
    {"statement": 1, "type": "changed", "requirement": "REQ-001", "rfp_says": "one approval",
     "workshop_says": "two approvals above 5,000",
     "proposed_text": "Purchase orders above 5,000 need manager and finance head approval."},
    {"statement": 2, "type": "removed", "requirement": "req-2"},
    {"statement": 3, "type": "changed", "requirement": "REQ-777", "proposed_text": "Customer portal for invoices.",
     "requirement_type": "functional"},
]}


def test_analysis_finds_changes_removals_and_new_needs_with_verified_quotes():
    calls = []
    result = wan.analyse_transcript(SEGMENTS, REQUIREMENTS, api_key="k", model="m",
                                    client=scripted_client([READING, MATCHES], calls), throttle=False, id_prefix="F")
    assert len(calls) == 2 and result["requests"] == 2
    assert result["statements"] == 3  # the statement with an invented quote is dropped
    by_type = {finding["type"]: finding for finding in result["findings"]}
    assert set(by_type) == {"changed", "removed", "new"}
    assert by_type["changed"]["requirement_id"] == "REQ-001"
    assert by_type["removed"]["requirement_id"] == "REQ-002"
    assert by_type["new"]["requirement_id"] is None  # unknown target turns "changed" into a new need
    assert by_type["new"]["proposed_text"] == "Customer portal for invoices."
    assert [finding["id"] for finding in result["findings"]] == ["F-001", "F-002", "F-003"]
    assert result["summary"] == [{"topic": "Purchasing", "as_is": [], "figure": [],
                                  "to_be": [{"text": "Two approval levels above 5,000.", "segment": "S-001",
                                             "speaker": "[SPEAKER_1]", "time": "00:01:00"}],
                                  "decision": [{"text": "Finance head approves second.", "segment": "S-001",
                                                "speaker": "[SPEAKER_1]", "time": "00:01:00"}]}]
    # Rejected requirements are never offered as candidates.
    assert "REQ-003" not in calls[1]["messages"][1]["content"]


def test_removed_needs_a_drop_statement():
    reading = {"statements": [READING["statements"][0]], "notes": []}
    matches = {"results": [{"statement": 1, "type": "removed", "requirement": "REQ-001"}]}
    result = wan.analyse_transcript(SEGMENTS, REQUIREMENTS, api_key="k", model="m",
                                    client=scripted_client([reading, matches]), throttle=False)
    assert result["findings"] == []


def test_requirement_text_prefers_the_workshop_wording():
    assert wan.requirement_text({**REQUIREMENTS[0], "workshop_update": {"text": "Two approvals."}}) == "Two approvals."
    assert wan.requirement_text({"record_kind": "pain_point", "derived_requirement": "Faster close",
                                 "requirement_text": "Closing takes long"}) == "Faster close"


def test_plan_change_applies_each_finding_once():
    changed = {"id": "t:F-001", "type": "changed", "requirement_id": "REQ-001", "proposed_text": "Two approvals."}
    assert wr.plan_change(changed, {"status": "approved"}, REQUIREMENTS) == {"action": "update", "id": "r1",
                                                                             "text": "Two approvals."}
    assert wr.plan_change(changed, {"status": "approved", "text": "Edited."}, REQUIREMENTS)["text"] == "Edited."
    assert wr.plan_change(changed, {"status": "approved", "applied": True}, REQUIREMENTS) is None
    assert wr.plan_change(changed, {"status": "rejected"}, REQUIREMENTS) is None
    removed = {"type": "removed", "requirement_id": "REQ-002"}
    assert wr.plan_change(removed, {"status": "approved"}, REQUIREMENTS) == {"action": "reject", "id": "r2"}
    new = {"type": "new", "requirement_id": None, "proposed_text": "Portal.", "module": "Portal",
           "requirement_type": "functional"}
    assert wr.plan_change(new, {"status": "approved"}, REQUIREMENTS)["action"] == "add"
    gone = {"type": "changed", "requirement_id": "REQ-404", "proposed_text": "x"}
    assert wr.plan_change(gone, {"status": "approved"}, REQUIREMENTS) is None
    assert wr.plan_change({"type": "confirmed", "requirement_id": "REQ-001"}, {"status": "approved"},
                          REQUIREMENTS) == {"action": "none"}


# --- Contradictions between workshops --------------------------------------------------------------------------

def test_conflict_candidates_need_two_workshops_on_one_subject():
    answers = {
        "w1": {"Q-001": {"status": "answered", "answer": "Ten users.", "quotes": []},
               "Q-002": {"status": "answered", "answer": "Two levels.", "quotes": []}},
        "w2": {"Q-001": {"status": "answered", "answer": "Twenty users.", "quotes": []},
               "Q-002": {"status": "not_discussed", "answer": ""}},
    }
    findings = {
        "w1": [{"type": "changed", "requirement_id": "REQ-001", "requirement_text": "One approval.",
                "proposed_text": "Two approvals.", "quotes": []}],
        "w2": [{"type": "removed", "requirement_id": "REQ-001", "requirement_text": "One approval.",
                "proposed_text": "", "quotes": []}],
    }
    candidates = wan.conflict_candidates(QUESTIONS, answers, findings, {"w1": "Finance", "w2": "Purchasing"})
    assert [(c["subject"], c["id"]) for c in candidates] == [("question", "Q-001"), ("requirement", "REQ-001")]
    assert wan.conflicts_key(candidates) == wan.conflicts_key(list(candidates))

    verdicts = {"checks": [{"item": 1, "verdict": "contradictory", "summary": "Ten versus twenty users."},
                           {"item": 2, "verdict": "consistent"}]}
    conflicts = wan.check_consistency(candidates, client=scripted_client([verdicts]), model="m", throttle=False)
    assert [(c["conflict_id"], c["summary"]) for c in conflicts] == [("question:Q-001", "Ten versus twenty users.")]
    assert wan.check_consistency([], client=scripted_client([]), model="m") == []


# --- User stories and exports (step 6) -------------------------------------------------------------------------

ITEMS = [
    {"id": "i1", "requirement_id": "REQ-001", "comparison_text": "Two approvals above 5,000.", "module": "Purchasing",
     "classification": {"fit": "configuration", "apps": ["purchase"]},
     "classification_review": {"status": "approved", "fit": "configuration"},
     "clarifications": [{"question_id": "Q-002", "question": "How many approval levels?", "answer": "",
                         "assumption": "Two levels."}]},
    {"id": "i2", "requirement_id": "REQ-005", "comparison_text": "Train the users.", "module": "",
     "classification": {"fit": "not_software"}, "classification_review": {"status": "approved"}},
    {"id": "i3", "requirement_id": "REQ-006", "comparison_text": "Customer portal for invoices.", "module": "Portal"},
]

STORIES = {"items": [
    {"item": 1, "stories": [{"role": "purchasing manager", "want": "orders above 5,000 to need two approvals",
                             "so_that": "spending is controlled",
                             "acceptance_criteria": ["Orders up to 5,000 need one approval.",
                                                     "Orders above 5,000 need manager and finance head approval."]}]},
    {"item": 2, "stories": [{"role": "customer", "want": "to download my invoices", "so_that": "",
                             "acceptance_criteria": []}]},  # no criteria: dropped
]}


def test_user_stories_skip_non_software_and_reuse_unchanged_items():
    calls = []
    stored, counts = wo.write_user_stories(ITEMS, {}, api_key="k", model="m",
                                           client=scripted_client([STORIES], calls), throttle=False)
    assert [item["id"] for item in wo.story_items(ITEMS)] == ["i1", "i3"]
    assert "Train the users" not in calls[0]["messages"][1]["content"]
    assert "Two levels." in calls[0]["messages"][1]["content"]
    assert counts == {"written": 2, "reused": 0, "failed": 0}
    assert stored["i3"]["stories"] == []

    again, counts = wo.write_user_stories(ITEMS, stored, api_key="k", model="m", client=scripted_client([]),
                                          throttle=False)
    assert counts == {"written": 0, "reused": 2, "failed": 0} and again == stored

    changed = [{**ITEMS[0], "comparison_text": "Three approvals above 5,000."}, *ITEMS[1:]]
    stories_again = {"items": [{"item": 1, "stories": STORIES["items"][0]["stories"]}]}
    _result, counts = wo.write_user_stories(changed, stored, api_key="k", model="m",
                                            client=scripted_client([stories_again]), throttle=False)
    assert counts == {"written": 1, "reused": 1, "failed": 0}

    rows = wo.story_rows(ITEMS, stored)
    assert [r["story_id"] for r in rows] == ["US-001"] and rows[0]["requirement_id"] == "REQ-001"
    assert wo.story_rows(changed, stored) == []  # out of date: not exported


def test_csv_and_docx_exports():
    stored, _counts = wo.write_user_stories(ITEMS, {}, api_key="k", model="m",
                                            client=scripted_client([STORIES]), throttle=False)
    rows = wo.story_rows(ITEMS, stored)
    csv_bytes = wo.user_stories_csv(rows)
    assert csv_bytes.startswith("\ufeff".encode("utf-8"))
    text = csv_bytes.decode("utf-8-sig")
    assert text.splitlines()[0].split(",")[0] == "Story ID" and "US-001" in text

    stories_doc = Document(io.BytesIO(wo.user_stories_docx(rows, title="Sample RFP")))
    stories_text = "\n".join(p.text for p in stories_doc.paragraphs)
    assert "REQ-001: Two approvals above 5,000." in stories_text
    assert "Assumption: Two levels." in stories_text
    assert "Orders above 5,000 need manager and finance head approval." in stories_text

    report = {
        "title": "Sample RFP",
        "transcripts": [{"title": "Purchasing workshop", "meeting_date": "2026-12-01", "segments": 3,
                         "summary": [{"topic": "Purchasing", "as_is": [], "to_be": [{"text": "Two levels."}],
                                      "decision": [], "figure": []}]}],
        "answers": [{"question_id": "Q-001", "topic": "Users", "question": "How many users?", "outcome": "Confirmed",
                     "text": "Twelve."}],
        "changes": [{"type": "Changed", "requirement": "REQ-001", "rfp_says": "One approval.",
                     "workshop_says": "Two approvals.", "decision": "Accepted"}],
        "contradictions": [{"subject": "Users", "summary": "Ten versus twenty."}],
        "assumptions": ["Two levels."],
    }
    report_doc = Document(io.BytesIO(wo.workshop_report_docx(report)))
    report_text = "\n".join(p.text for p in report_doc.paragraphs)
    cells = "\n".join(cell.text for table in report_doc.tables for r in table.rows for cell in r.cells)
    assert "Current process" not in report_text and "Desired process: Two levels." in report_text
    assert "Users: Ten versus twenty." in report_text and "Assumption: Two levels." in report_text
    assert "Purchasing workshop" in cells and "Twelve." in cells and "Two approvals." in cells
    assert "Requirement compliance matrix" not in report_text  # no annexure without rows

    report["compliance"] = [[1, "Two approvals above 5,000.", "Configuration", "Purchase", "Approval rules."]]
    report_doc = Document(io.BytesIO(wo.workshop_report_docx(report)))
    assert "Annexure: Requirement compliance matrix" in [p.text for p in report_doc.paragraphs]
    last = report_doc.tables[-1]
    assert [cell.text for cell in last.rows[0].cells] == ["#", "Requirement", "Response", "Odoo apps", "Remarks"]
    assert last.rows[1].cells[1].text == "Two approvals above 5,000."


def test_consultant_text_is_masked_again_before_it_is_stored():
    from api import main

    replacements = {"[ORG_1]": "Busch", "[PERSON_2]": "Anna Meier", "[ORG_3]": "Busch Vacuum"}
    text = "Anna Meier said Busch Vacuum and Busch need it; Buschmann is someone else."
    assert main._mask_known(text, replacements) == (
        "[PERSON_2] said [ORG_3] and [ORG_1] need it; Buschmann is someone else.")


def test_generic_open_wording_from_older_runs_becomes_a_plain_sentence():
    from api import workshop_review as wr

    row = {"status": "partial", "question": "How many users?", "answer": "About fifty.",
           "open": "parts the quoted words do not cover"}
    assert wr.suggested_answer_review(row)["assumption"] == wr.REMAINING_DETAILS
    assert wr.suggested_answer_review({**row, "open": "exact count"})["assumption"] == \
        "To be confirmed in the analysis: exact count"
    rows = wr.proposal_clarifications(
        [{"id": "Q-001", "question": "How many users?", "topic": "General"}],
        {"Q-001": {"status": "approved", "answer": "About fifty.",
                   "assumption": "To be confirmed in the analysis: parts the answer says were not discussed"}})
    assert rows[0]["assumption"] == wr.REMAINING_DETAILS
