"""Offline tests for phase 2 workshop rounds: follow-up and discovery questions, sending a round, answers that
supersede assumptions, and what changed between proposal versions. A scripted stub replaces the LLM."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from docx import Document

from api import proposal, workshop_review as wr, workshop_rounds as rounds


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
    {"id": "Q-001", "topic": "Users", "question": "How many users and which departments will use the system?",
     "about": ["REQ-004"]},
    {"id": "Q-002", "topic": "Purchasing", "question": "How many approval levels do purchase orders need?",
     "about": ["REQ-013"]},
    {"id": "Q-003", "topic": "Project", "question": "When is go-live?", "about": ["app:project"]},
]
ROWS = [
    {"question_id": "Q-001", "status": "partial", "answer": "About 30 users.", "open": "which departments"},
    {"question_id": "Q-002", "status": "answered", "answer": "Two levels above 50,000.", "open": ""},
    {"question_id": "Q-003", "status": "not_discussed", "answer": "", "open": ""},
]


def test_rounds_follow_chains_and_round_subsets():
    frozen = {"questions": QUESTIONS + [
        {"id": "Q-004", "topic": "Users", "question": "Which departments will the 30 users belong to?",
         "about": ["REQ-004"], "round": 2, "kind": "follow_up", "parent": "Q-001"},
        {"id": "Q-005", "topic": "Users", "question": "Which department owns the Pune users?",
         "about": ["REQ-004"], "round": 3, "kind": "follow_up", "parent": "Q-004"},
    ]}
    assert rounds.current_round(None) == 1
    assert rounds.current_round(frozen) == 3
    assert [q["id"] for q in rounds.round_questions(frozen["questions"], 2)] == ["Q-001", "Q-002", "Q-003", "Q-004"]
    assert rounds.asked_in(frozen["questions"])["Q-005"] == [1, 2, 3]
    assert rounds.followed_up(frozen["questions"]) == {"Q-001": "Q-004", "Q-004": "Q-005"}
    transcripts = [{"title": "W1", "workshop_round": 1, "processed": True},
                   {"title": "W2", "workshop_round": 2, "processed": False}]
    assert rounds.completed_round(transcripts) == 1
    assert rounds.completed_round([]) == 0
    rows = rounds.round_rows(frozen, transcripts)
    assert [(row["round"], row["questions"], row["workshops"], row["processed"]) for row in rows] == [
        (1, 3, ["W1"], True), (2, 1, ["W2"], False), (3, 1, [], False)]
    assert rows[1]["by_kind"]["follow_up"] == 1


def test_follow_up_answer_supersedes_the_earlier_assumption():
    questions = QUESTIONS + [{"id": "Q-004", "topic": "Users", "question": "Which departments?", "about": ["REQ-004"],
                              "round": 2, "kind": "follow_up", "parent": "Q-001"}]
    stored = {
        "Q-001": {"status": "approved", "answer": "About 30 users.", "assumption": "Departments to be confirmed.",
                  "needs_clarity": True},
        "Q-004": {"status": "approved", "answer": "Finance and Service.", "assumption": ""},
    }
    assert wr.answered_by_follow_up(questions, stored) == {"Q-001"}
    approved = {row["question_id"]: row for row in wr.approved_answers(questions, stored)}
    assert approved["Q-001"]["assumption"] == "" and approved["Q-001"]["answer"] == "About 30 users."
    assert approved["Q-004"]["answer"] == "Finance and Service."
    outcomes = {row["question_id"]: row for row in wr.proposal_clarifications(questions, stored)}
    assert outcomes["Q-001"]["assumption"] == "" and outcomes["Q-004"]["round"] == 2
    # The point has its follow-up and an answer: nothing is left to look at for it.
    rows = ROWS + [{"question_id": "Q-004", "status": "answered", "answer": "Finance and Service.", "open": ""}]
    assert [t["question_id"] for t in rounds.point_targets(questions, rows, stored, {})] == ["Q-002", "Q-003", "Q-004"]


def test_review_keeps_the_ask_again_flag_and_awaiting_questions_get_no_assumption():
    rows = [dict(row, question=q["question"]) for row, q in zip(ROWS, QUESTIONS)]
    stored = wr.save_answer_reviews({}, [{"question_id": "Q-001", "status": "approved", "answer": "About 30 users.",
                                          "assumption": "Departments assumed.", "needs_clarity": True}], rows)
    assert stored["Q-001"]["needs_clarity"] is True
    review = wr.answer_review_rows(rows, stored)
    assert review[0]["review"]["needs_clarity"] is True and review[1]["review"]["needs_clarity"] is False
    waiting = {"question_id": "Q-009", "question": "Q?", "status": "not_discussed", "answer": "", "awaiting": True}
    assert wr.suggested_answer_review(waiting) == {"answer": "", "assumption": ""}


def test_targets_look_at_every_reached_question_once_and_unchecked_workshop_requirements():
    stored = {"Q-002": {"status": "approved", "answer": "Two levels above 50,000.", "needs_clarity": False}}
    targets = rounds.point_targets(QUESTIONS, ROWS, stored, {})
    assert [(t["question_id"], t["mode"], t["open"], t["forced"]) for t in targets] == [
        ("Q-001", "open", "which departments", False), ("Q-002", "answered", "", False),
        ("Q-003", "open", "When is go-live?", False)]
    # Looked at once for what the workshops said: not offered again until a workshop changes the answer.
    checked = {t["question_id"]: t["key"] for t in targets}
    assert rounds.point_targets(QUESTIONS, ROWS, stored, checked) == []
    changed_rows = [dict(ROWS[0], status="answered", answer="30 users in Finance and Service.", open=""), *ROWS[1:]]
    again = rounds.point_targets(QUESTIONS, changed_rows, stored, checked)
    assert [(t["question_id"], t["mode"]) for t in again] == [("Q-001", "answered")]
    # "Must ask" brings a checked point back; a rejected answer counts as open; awaiting questions wait.
    forced = rounds.point_targets(QUESTIONS, ROWS, {**stored, "Q-003": {"status": "pending", "needs_clarity": True}},
                                  checked)
    assert [(t["question_id"], t["forced"]) for t in forced] == [("Q-003", True)]
    rejected = rounds.point_targets(QUESTIONS, ROWS, {"Q-002": {"status": "rejected"}}, {})
    assert next(t for t in rejected if t["question_id"] == "Q-002")["mode"] == "open"
    awaiting = [dict(row, awaiting=row["question_id"] == "Q-003") for row in ROWS]
    assert "Q-003" not in [t["question_id"] for t in rounds.point_targets(QUESTIONS, awaiting, stored, {})]
    # Coverage of a draft: everything looked at, or what changed since.
    draft = {"checked_points": checked, "checked": {}, "questions": []}
    assert rounds.unchecked(targets, [], draft) == (0, 0)
    assert rounds.unchecked(again, [], draft) == (1, 0)

    requirements = [
        {"requirement_id": "REQ-004", "requirement_text": "Users", "review_flags": []},
        {"requirement_id": "REQ-131", "requirement_text": "Keep or connect the website.", "module": "Website",
         "review_flags": ["added in a workshop"], "review_status": "approved"},
        {"requirement_id": "REQ-076", "requirement_text": "Track demo equipment.",
         "workshop_update": {"text": "Track demo equipment with a 30-day return reminder."},
         "review_flags": ["changed in a workshop"]},
        {"requirement_id": "REQ-050", "requirement_text": "Vendor maintenance", "review_status": "rejected",
         "review_flags": ["removed in a workshop", "changed in a workshop"]},
    ]
    known = {"REQ-131": [{"answer": "Branding as on the current site.", "assumption": ""}]}
    found = rounds.discovery_targets(requirements, {}, QUESTIONS, known)
    assert [(t["requirement_id"], t["change"]) for t in found] == [("REQ-131", "added"), ("REQ-076", "changed")]
    assert found[1]["text"].endswith("return reminder.") and found[0]["known"] == known["REQ-131"]
    context = rounds.item_context([
        {"requirement_id": "REQ-131", "classification": {"fit": "standard", "assumptions": ["Branding is given."]},
         "classification_review": {"status": "approved"}, "estimate": {"assumptions": ["One language."]}},
        {"requirement_id": "REQ-076", "classification": {"fit": "custom"}},  # not approved: no context
    ])
    assert context == {"REQ-131": {"fit": ["Standard"], "assumptions": ["Branding is given.", "One language."]}}
    with_context = rounds.discovery_targets(requirements, {}, QUESTIONS, known, context)
    assert with_context[0]["fit"] == "Standard" and with_context[1]["assumed"] == []
    # Looked at once in this wording: not again, until a later workshop changes the wording.
    checked = {"REQ-131": rounds.requirement_key("Keep or connect the website."),
               "REQ-076": rounds.requirement_key("Track demo equipment.")}
    assert [t["requirement_id"] for t in rounds.discovery_targets(requirements, checked, QUESTIONS, known)] == ["REQ-076"]


def point(question_id: str, mode: str, answer: str = "", open_part: str = "", forced: bool = False) -> dict:
    question = next(q for q in QUESTIONS if q["id"] == question_id)
    return {"question_id": question_id, "topic": question["topic"], "question": question["question"],
            "about": question["about"], "status": "answered" if mode == "answered" else "partial", "answer": answer,
            "open": open_part, "asked_in": [1], "mode": mode, "forced": forced, "key": f"k-{question_id}"}


def test_draft_questions_keeps_only_questions_that_matter_and_drops_repeats():
    points = [point("Q-001", "open", "About 30 users.", "which departments"),
              point("Q-003", "open", "", "the go-live month"),
              point("Q-002", "answered", "Two levels; above 50,000 the managing director approves in SAP.")]
    discoveries = [{"requirement_id": "REQ-131", "module": "Website", "text": "Keep or connect the website.",
                    "change": "added", "known": [], "asked": [], "fit": "Standard", "key": "r131",
                    "assumed": ["The existing site stays on its current host."]},
                   {"requirement_id": "REQ-076", "module": "Inventory", "text": "Track demo equipment.",
                    "change": "changed", "known": [], "asked": [], "key": "r076"}]
    calls: list = []
    client = scripted_client([{"items": [
        {"input": "F1", "topic": "Users", "questions": ["Which departments will the 30 users belong to?"]},
        {"input": "F2", "topic": "Project", "questions": []},  # the missing part does not matter: no question
        {"input": "A1", "topic": "Purchasing", "questions": [
            "How many approval levels do purchase orders need?",  # the answered question again: dropped
            "Should approvals above 50,000 stay in SAP or move to Odoo?"]},
        {"input": "D1", "topic": "Website", "questions": ["Which platform runs your current website?",
                                                          "Do you need online payments?"]},  # one per input
        {"input": "D2", "topic": "Inventory", "questions": []},
    ]}, {"questions": [{"topic": "Users", "question": "Which departments will the 30 users belong to?", "sources": [1]},
                       {"topic": "Purchasing", "question": "Should approvals above 50,000 stay in SAP or move to Odoo?",
                        "sources": [2]},
                       {"topic": "Website", "question": "Which platform runs your current website?", "sources": [3]}]}],
        calls)
    draft = rounds.draft_questions(points, discoveries, [q["question"] for q in QUESTIONS], api_key="k",
                                   model="m", client=client, throttle=False)
    prompt = calls[0]["messages"][1]["content"]
    assert len(calls) == 2 and "F1. Asked in round(s) 1:" in prompt and "still open: which departments" in prompt
    assert "A1. Asked in round(s) 1:" in prompt and "the client answered: Two levels" in prompt
    assert "delivered as: Standard" in prompt and "the estimate already assumes: The existing site" in prompt
    rows = draft["questions"]
    assert [(row["id"], row["kind"], row["parent"], row["question"]) for row in rows] == [
        ("D-001", "follow_up", "Q-001", "Which departments will the 30 users belong to?"),
        ("D-002", "from_answer", "Q-002", "Should approvals above 50,000 stay in SAP or move to Odoo?"),
        ("D-003", "discovery", None, "Which platform runs your current website?")]
    assert rows[2]["about"] == ["REQ-131"] and all(not row["flags"] for row in rows)
    counts = draft["counts"]
    assert (counts["follow_up"], counts["from_answer"], counts["discovery"], counts["repeats"]) == (1, 1, 1, 1)
    assert (counts["open_checked"], counts["answered_checked"], counts["requirements_checked"]) == (2, 1, 2)
    # Everything the model looked at is recorded, including points that needed no question.
    assert draft["checked_points"] == {"Q-001": "k-Q-001", "Q-003": "k-Q-003", "Q-002": "k-Q-002"}
    assert draft["checked"] == {"REQ-131": "r131", "REQ-076": "r076"}


def test_draft_questions_flags_follow_ups_and_forced_points_without_a_question():
    points = [point("Q-003", "open", "", "When is go-live?"),
              point("Q-001", "open", "About 30 users.", "which departments", forced=True)]
    draft = rounds.draft_questions(points, [], [q["question"] for q in QUESTIONS], api_key="k", model="m",
                                   client=scripted_client([{"items": [
                                       {"input": "F1", "topic": "Project", "questions": ["When is go-live?"]}]}]),
                                   throttle=False)
    assert [(row["parent"], row["question"], row["flags"], row["forced"]) for row in draft["questions"]] == [
        ("Q-003", "When is go-live?", [rounds.CLOSE_TO_EARLIER], False),
        ("Q-001", "", [rounds.NO_QUESTION], True)]
    assert draft["counts"]["failed"] == 1


def test_a_draft_with_no_questions_means_everything_is_clarified():
    draft = rounds.draft_questions([point("Q-002", "answered", "Two levels.")], [], [], api_key="k", model="m",
                                   client=scripted_client([{"items": [{"input": "A1", "questions": []}]}]),
                                   throttle=False)
    assert draft["questions"] == [] and draft["checked_points"] == {"Q-002": "k-Q-002"}
    frozen = {"questions": QUESTIONS, "points_checked": {"Q-001": "old"}, "draft": draft}
    settled = rounds.settle_draft(frozen, draft)
    assert "draft" not in settled and settled["points_checked"] == {"Q-001": "old", "Q-002": "k-Q-002"}
    assert rounds.current_round(settled) == 1  # Settling starts no new round.
    assert rounds.draft_questions([], [], [], api_key="k", model="m", client=scripted_client([]))["questions"] == []


def test_save_draft_and_send_round_continue_the_numbering():
    draft = {"round": 2, "checked": {"REQ-131": "abc"}, "checked_points": {"Q-001": "k1"}, "questions": [
        {"id": "D-001", "kind": "follow_up", "topic": "Users", "question": "", "about": ["REQ-004"],
         "parent": "Q-001", "flags": [rounds.NO_QUESTION], "include": True},
        {"id": "D-002", "kind": "discovery", "topic": "Website", "question": "Which platform?", "about": ["REQ-131"],
         "parent": None, "flags": [], "include": True},
    ]}
    saved = rounds.save_draft(draft, [
        {"id": "D-001", "question": "Which departments?", "topic": "Users", "include": True},
        {"id": "D-002", "question": "Which platform?", "topic": "Website", "include": False},
        {"id": None, "question": "Who signs off the data migration?", "topic": "Migration", "include": True},
    ])
    assert [(row["id"], row["kind"], row["include"], row["flags"]) for row in saved["questions"]] == [
        ("D-001", "follow_up", True, []), ("D-002", "discovery", False, []), ("D-003", "manual", True, [])]

    frozen = {"questions": QUESTIONS, "frozen_at": "2026-12-29T10:00:00", "draft": saved}
    updated, number, added = rounds.send_round(frozen, saved, sent_at="2026-12-30T10:00:00")
    assert (number, added) == (2, 2) and "draft" not in updated
    new = updated["questions"][3:]
    assert [(q["id"], q["round"], q["kind"], q["parent"]) for q in new] == [
        ("Q-004", 2, "follow_up", "Q-001"), ("Q-005", 2, "manual", None)]
    assert updated["rounds"] == [{"round": 1, "sent_at": "2026-12-29T10:00:00", "questions": 3},
                                 {"round": 2, "sent_at": "2026-12-30T10:00:00", "questions": 2}]
    assert updated["discovery_checked"] == {"REQ-131": "abc"} and updated["points_checked"] == {"Q-001": "k1"}
    # A round without questions still starts: a workshop is planned anyway.
    again, number, added = rounds.send_round(updated, None, sent_at="2027-01-05T10:00:00")
    assert (number, added) == (3, 0) and len(again["questions"]) == 5


def test_questions_docx_lists_questions_by_topic_with_earlier_answers():
    content = rounds.questions_docx(2, [
        {"id": "Q-004", "topic": "Users", "question": "Which departments will the 30 users belong to?",
         "context": "About 30 users."},
        {"id": "Q-005", "topic": "Website", "question": "Which platform runs your website?", "context": ""},
    ], title="Busch")
    text = "\n".join(paragraph.text for paragraph in Document(io.BytesIO(content)).paragraphs)
    assert "Questions for workshop round 2" in text and "Q-004 Which departments" in text
    assert "What you told us earlier: About 30 users." in text and "Website" in text


def snapshot(**overrides) -> dict:
    base = {"modules": ["Sales", "Inventory"], "currency": "INR", "hours": 3000.0, "days": 375.0,
            "implementation": 4462500, "licence": None, "hosting": 300000, "weeks": [22, 27],
            "requirements": {"REQ-001": {"text": "Quotations", "fit": "Standard"},
                             "REQ-076": {"text": "Track demo equipment.", "fit": "Standard"},
                             "REQ-090": {"text": "Old need", "fit": "Configuration"}},
            "clarifications": {"Q-001": {"question": "How many users?", "outcome": "assumed"}}}
    return {**base, **overrides}


def test_compare_snapshots_lists_what_changed():
    old = snapshot()
    new = snapshot(
        modules=["Sales", "Inventory", "Website"], hours=3786.1, days=473.3, implementation=5300260, weeks=[25, 31],
        requirements={"REQ-001": {"text": "Quotations", "fit": "Standard"},
                      "REQ-076": {"text": "Track demo equipment with a reminder.", "fit": "Partly standard, partly custom"},
                      "REQ-131": {"text": "Website decision", "fit": "Standard"}},
        clarifications={"Q-001": {"question": "How many users?", "outcome": "confirmed"},
                        "Q-004": {"question": "Which departments?", "outcome": "assumed"}})
    comparison = rounds.compare_snapshots(old, new)
    assert comparison["modules_added"] == ["Website"] and comparison["modules_removed"] == []
    assert [row["id"] for row in comparison["requirements_added"]] == ["REQ-131"]
    assert [row["id"] for row in comparison["requirements_removed"]] == ["REQ-090"]
    assert comparison["requirements_changed"][0]["new_fit"] == "Partly standard, partly custom"
    figures = {row["label"]: (row["old"], row["new"]) for row in comparison["figures"]}
    assert figures["Implementation price"] == ("44,62,500 INR", "53,00,260 INR")
    assert figures["Timeline"] == ("22\u201327 weeks", "25\u201331 weeks") and "Hosting per year" not in figures
    assert comparison["newly_confirmed"] == ["How many users?"] and comparison["new_assumptions"] == ["Which departments?"]
    assert comparison["unchanged"] is False
    assert rounds.compare_snapshots(old, snapshot())["unchanged"] is True

    content = rounds.changes_docx(comparison, old_label="v1", new_label="v2", title="Busch")
    document = Document(io.BytesIO(content))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "What changed: proposal v1 to v2" in text and "Added: Website" in text and "Now confirmed" in text
    cells = [cell.text for table in document.tables for row in table.rows for cell in row.cells]
    assert "53,00,260 INR" in cells and "REQ-131" in cells


def test_version_snapshot_records_scope_and_figures():
    items = [
        {"id": "a", "requirement_id": "REQ-001", "comparison_text": "Quotations",
         "classification": {"fit": "standard"}, "classification_review": {"status": "approved"}},
        {"id": "b", "requirement_id": "REQ-002", "comparison_text": "Not compared"},
    ]
    summary = {"total_hours": 800.0, "total_days": 100.0, "range_80": [700.0, 900.0],
               "workshop_clarifications": [{"question_id": "Q-001", "question": "How many users?",
                                            "outcome": "confirmed"}]}
    inputs = SimpleNamespace(settings={"currency": "INR", "day_rate": 10000, "licence_users": 20,
                                       "licence_price": 100, "hosting_price": 300000},
                             summary=summary, outline={"rules": {}}, items=items, licence_users=None,
                             plan=[{"phase": "build", "start_week": 1, "end_week": 10, "weeks": 10}],
                             modules=[{"app": "sale", "label": "Sales"}])
    snap = proposal.version_snapshot(inputs)
    assert snap["modules"] == ["Sales"] and snap["implementation"] == 1000000 and snap["licence"] == 2000
    assert snap["hours"] == 800.0 and snap["currency"] == "INR" and snap["hosting"] == 300000
    assert snap["clarifications"] == {"Q-001": {"question": "How many users?", "outcome": "confirmed"}}
    assert snap["requirements"] == {"REQ-001": {"text": "Quotations", "fit": "Standard"}}
    assert snap["weeks"] == [9, 12]


def test_draft_questions_rates_impact_and_merges_questions_that_ask_the_same():
    points = [point("Q-001", "open", "About 30 users.", "which departments"),
              point("Q-002", "answered", "Two levels; the director approves in SAP."),
              point("Q-003", "open", "", "the go-live month")]
    discoveries = [{"requirement_id": "REQ-066", "module": "CRM", "text": "Notify on stage changes.", "key": "r066",
                    "change": "changed", "known": [], "asked": []}]
    calls: list = []
    client = scripted_client([{"items": [
        {"input": "F1", "topic": "Users", "question": "Which departments will the 30 users belong to?",
         "impact": "high"},
        {"input": "F2", "topic": "Project", "question": "Which month do you plan to go live?", "impact": "medium"},
        {"input": "A1", "topic": "Purchasing", "question": "How many approval templates do you need?",
         "impact": "low"},  # a detail for the analysis: dropped
        {"input": "D1", "topic": "Users", "question": "Which teams does each of the 30 users work in?",
         "impact": "high"},
    ]}, {"questions": [
        {"topic": "Users", "question": "Which department or team will each of the 30 users belong to?", "sources": [1, 3]},
        {"topic": "Project", "question": "Which month do you plan to go live?", "sources": [2]}]}], calls)
    draft = rounds.draft_questions(points, discoveries, [], api_key="k", model="m", client=client, throttle=False)
    assert "Rate every question" in calls[0]["messages"][0]["content"]
    assert calls[1]["messages"][1]["content"].startswith("1. [Users] Which departments")
    rows = draft["questions"]
    assert [(row["question"], row["include"], row["parents"] if "parents" in row else None) for row in rows] == [
        ("Which department or team will each of the 30 users belong to?", True, ["Q-001"]),
        ("Which month do you plan to go live?", False, None)]
    assert rows[0]["about"] == ["REQ-004", "REQ-066"] and rows[0]["merged_from"] == 2
    assert rows[1]["flags"][-1] == rounds.OPTIONAL
    counts = draft["counts"]
    assert (counts["follow_up"], counts["optional"], counts["low_impact"], counts["merged"]) == (1, 1, 1, 1)
    # The answered point was still looked at: it is not offered again.
    assert set(draft["checked_points"]) == {"Q-001", "Q-002", "Q-003"}
    # A merged follow-up sent and answered closes every point it covers.
    saved = rounds.save_draft(draft, [{"id": row["id"], "question": row["question"], "topic": row["topic"],
                                       "include": True} for row in rows])
    assert rounds.OPTIONAL not in saved["questions"][1]["flags"]
    frozen, _number, _added = rounds.send_round({"questions": QUESTIONS}, saved, sent_at="2027-01-01")
    sent = frozen["questions"][3]
    assert sent["parents"] == ["Q-001"] and rounds.followed_up(frozen["questions"])["Q-001"] == "Q-004"


def test_merge_keeps_questions_the_answer_leaves_out_or_places_twice():
    rows = [{"topic": t, "question": f"{t}?", "about": [t], "flags": [], "kind": "discovery", "parent": None}
            for t in ("A", "B", "C", "D")]
    kept, merged = rounds.merge_questions(rows, client=scripted_client([{"questions": [
        {"topic": "A", "question": "A and C?", "sources": [1, 3]},
        {"topic": "C", "question": "C again?", "sources": [3, 9]}]}]), model="m", throttle=False)
    assert [row["question"] for row in kept] == ["A and C?", "B?", "D?"] and merged == 1
    assert kept[0]["about"] == ["A", "C"]
    broken, merged = rounds.merge_questions(rows, client=scripted_client(["not json"]), model="m", throttle=False)
    assert broken == rows and merged == 0
    assert wr.answered_by_follow_up(
        [{"id": "Q-001", "question": "a"}, {"id": "Q-002", "question": "b"},
         {"id": "Q-003", "question": "c", "parents": ["Q-001", "Q-002"]}],
        {"Q-003": {"status": "approved", "answer": "Yes."}}) == {"Q-001", "Q-002"}
