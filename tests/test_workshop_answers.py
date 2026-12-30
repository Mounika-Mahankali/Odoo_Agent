"""Offline tests for matching workshop transcripts to the frozen client questions (a stub replaces the LLM)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from api import workshop_answers as wa


QUESTIONS = [
    {"id": "Q-001", "topic": "Users and access", "question": "How many users need Accounting?", "about": ["REQ-004"]},
    {"id": "Q-002", "topic": "Purchasing", "question": "How many approval levels do purchase orders need?",
     "about": ["REQ-013"]},
    {"id": "Q-003", "topic": "Payroll", "question": "Which payroll system does [ORG_1] use today?", "about": []},
]

SEGMENTS = [
    {"id": "S-001", "speaker": "[SPEAKER_1]", "time": "00:01:00", "text": "Let us start with finance users."},
    {"id": "S-002", "speaker": "[SPEAKER_2]", "time": "00:01:20",
     "text": "We have about ten people in accounting, maybe twelve next year."},
    {"id": "S-003", "speaker": "[SPEAKER_2]", "time": "00:05:00",
     "text": "Purchase orders above 5,000 need two approvals, the manager and then the finance head."},
    {"id": "S-004", "speaker": "[SPEAKER_2]", "time": "00:09:00",
     "text": "To be precise, twelve users need Accounting from day one."},
]


def scripted_client(answers_by_call: list, calls: list | None = None, targeted: list | None = None):
    """Returns the scripted answers in order, one per request. The second-look check that follows the matching
    requests gets no verdicts (every answer kept) unless a test scripts it. The second search for unanswered
    questions gets the `targeted` answers in order, or finds nothing."""
    queue = list(answers_by_call)
    second = list(targeted or [])

    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        is_check = "You check answers" in kwargs["messages"][0]["content"]
        if wa.TARGETED_HEADING in kwargs["messages"][-1]["content"]:
            payload = second.pop(0) if second else {"answers": []}
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])
        payload = queue.pop(0) if queue else ({"checks": []} if is_check else pytest.fail("unexpected request"))
        content = payload if isinstance(payload, str) else json.dumps(payload)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def run(answers_by_call: list, segments=SEGMENTS, questions=QUESTIONS, calls=None, targeted=None) -> dict:
    return wa.match_answers(questions, segments, api_key="test", model="m",
                            client=scripted_client(answers_by_call, calls, targeted), throttle=False)


def test_snapshot_uses_the_merged_list_with_stable_ids():
    merged = [{"topic": "Users", "question": "How many users?", "about": ["REQ-1", "REQ-2"]},
              {"topic": "Data", "question": "Which data is migrated?", "about": ["REQ-3"]}]
    assert wa.snapshot_questions(merged, []) == [
        {"id": "Q-001", "topic": "Users", "question": "How many users?", "about": ["REQ-1", "REQ-2"]},
        {"id": "Q-002", "topic": "Data", "question": "Which data is migrated?", "about": ["REQ-3"]},
    ]


def test_snapshot_without_a_merged_list_dedupes_the_raw_questions():
    raw = [{"requirement_id": "REQ-1", "question": "How many users?"},
           {"requirement_id": "REQ-2", "question": "How many users ?"},
           {"requirement_id": "app:crm", "question": "Which pipeline stages?"}]
    snapshot = wa.snapshot_questions(None, raw)
    assert [(q["id"], q["about"]) for q in snapshot] == [("Q-001", ["REQ-1", "REQ-2"]), ("Q-002", ["app:crm"])]


def test_answers_need_a_verbatim_quote_and_point_at_the_right_segment():
    result = run([{"answers": [
        {"question": "Q-2", "status": "answered", "answer": "Two approval levels: the manager, then the finance head.",
         "quotes": [{"segment": "S-003", "quote": "Purchase orders above 5,000 need two approvals"}]},
        # The model cited the wrong segment: the quote is found in S-002 and re-pointed there.
        {"question": "Q-001", "status": "partial", "answer": "About ten accounting users, maybe twelve next year.",
         "quotes": [{"segment": "S-001", "quote": "about ten people in accounting"}]},
        # Invented wording: set aside, not counted as an answer.
        {"question": "Q-003", "status": "answered", "answer": "They use a local payroll tool.",
         "quotes": [{"segment": "S-002", "quote": "we use a local payroll tool"}]},
    ]}])
    rows = {row["question_id"]: row for row in result["answers"]}
    assert rows["Q-002"]["status"] == "answered"
    assert rows["Q-002"]["quotes"] == [{"segment": "S-003", "speaker": "[SPEAKER_2]", "time": "00:05:00",
                                        "quote": "Purchase orders above 5,000 need two approvals"}]
    assert rows["Q-001"]["quotes"][0]["segment"] == "S-002"
    assert rows["Q-003"]["status"] == "not_discussed" and rows["Q-003"]["answer"] == ""
    assert [row["question_id"] for row in result["set_aside"]] == ["Q-003"]
    assert result["counts"] == {"answered": 1, "partial": 1, "deferred": 0, "not_discussed": 1}


def test_unknown_questions_statuses_and_short_quotes_are_ignored():
    result = run([{"answers": [
        {"question": "Q-099", "status": "answered", "answer": "x", "quotes": [{"segment": "S-002", "quote": "about ten people in accounting"}]},
        {"question": "Q-001", "status": "maybe", "answer": "x", "quotes": [{"segment": "S-002", "quote": "about ten people in accounting"}]},
        {"question": "Q-002", "status": "answered", "answer": "Two.", "quotes": [{"segment": "S-003", "quote": "two approvals"}]},
    ]}])
    assert result["counts"]["not_discussed"] == 3
    assert [row["question_id"] for row in result["set_aside"]] == ["Q-002"]  # two words cannot prove an answer


def test_quote_matching_ignores_case_and_punctuation_but_needs_whole_words_in_order():
    text = "Purchase orders above 5,000 need two approvals, the manager and then the finance head."
    assert wa.quote_in_text("purchase orders above 5 000 need two approvals", text)
    assert wa.quote_in_text("Purchase orders ... the finance head", text)
    assert not wa.quote_in_text("the finance head ... Purchase orders", text)
    assert not wa.quote_in_text("orders above 5,000 need two approval", text)  # "approval" is not "approvals"


def test_the_most_complete_and_latest_answer_wins_and_every_mention_is_kept(monkeypatch):
    monkeypatch.setattr(wa, "REQUEST_TOKENS", 0)  # force one chunk per segment
    monkeypatch.setattr(wa, "MIN_CHUNK_TOKENS", 10)
    result = run([
        {"answers": []},
        {"answers": [{"question": "Q-001", "status": "partial", "answer": "About ten, maybe twelve.",
                      "quotes": [{"segment": "S-002", "quote": "about ten people in accounting, maybe twelve"}]}]},
        {"answers": []},
        {"answers": [{"question": "Q-001", "status": "answered", "answer": "Twelve Accounting users from day one.",
                      "quotes": [{"segment": "S-004", "quote": "twelve users need Accounting from day one"}]}]},
    ])
    row = result["answers"][0]
    # Four parts of the transcript, one second-look check, and one second search for Q-002 (no segment shares
    # Q-003's words, so it is not searched again).
    assert result["requests"] == 6
    assert row["status"] == "answered" and row["answer"] == "Twelve Accounting users from day one."
    assert [mention["status"] for mention in row["mentions"]] == ["partial", "answered"]


def test_a_broken_answer_is_retried_then_counted_as_failed():
    result = run(["not json", "still not json"])
    assert result["failed_requests"] == 1 and result["counts"]["not_discussed"] == 3


def test_long_question_lists_and_transcripts_are_split_into_batches(monkeypatch):
    monkeypatch.setattr(wa, "REQUEST_TOKENS", 1200)
    questions = [{"id": f"Q-{n:03d}", "topic": "T", "question": "How does the team handle " + "detail " * 20}
                 for n in range(1, 31)]
    segments = [{"id": f"S-{n:03d}", "speaker": "[SPEAKER_1]", "time": None, "text": "word " * 120}
                for n in range(1, 11)]
    batches = wa.plan_batches(questions, segments)
    assert len({id(group) for group, _ in batches}) > 1 and len({id(chunk) for _, chunk in batches}) > 1
    # Every question meets every segment exactly once, in transcript order.
    pairs = [(q["id"], s["id"]) for group, chunk in batches for q in group for s in chunk]
    assert len(pairs) == len(set(pairs)) == 30 * 10
    first_segments = [chunk[0]["id"] for _, chunk in batches]
    assert first_segments == sorted(first_segments)


def test_placeholders_are_shared_with_the_rfp_and_restored_locally():
    calls: list = []
    run([{"answers": []}], calls=calls)
    assert "[ORG_1] use today" in calls[0]["messages"][1]["content"]  # sent as is: one numbering per RFP
    restored = wa.restore_text("[SPEAKER_1] said [ORG_1] uses [ORG_2].",
                               {"[SPEAKER_1]": "Ravi Prasad", "[ORG_2]": "Tallyx"}, {"[ORG_1]": "Acme Corp"})
    assert restored == "Ravi Prasad said Acme Corp uses Tallyx."


def test_results_key_changes_with_questions_or_transcript():
    key = wa.results_key(QUESTIONS, SEGMENTS)
    assert key == wa.results_key(QUESTIONS, [dict(s) for s in SEGMENTS])
    assert key != wa.results_key(QUESTIONS[:2], SEGMENTS)
    assert key != wa.results_key(QUESTIONS, [*SEGMENTS[:3], {**SEGMENTS[3], "text": "Ten users."}])


def test_open_parts_are_kept_for_partial_answers_and_dropped_for_full_ones():
    result = run([{"answers": [
        {"question": "Q-001", "status": "partial", "answer": "About ten, maybe twelve.", "open": "exact number",
         "quotes": [{"segment": "S-002", "quote": "about ten people in accounting"}]},
        {"question": "Q-002", "status": "answered", "answer": "Two levels.", "open": "nothing really",
         "quotes": [{"segment": "S-003", "quote": "need two approvals, the manager"}]},
    ]}])
    rows = {row["question_id"]: row for row in result["answers"]}
    assert rows["Q-001"]["open"] == "exact number" and rows["Q-001"]["mentions"][0]["open"] == "exact number"
    assert rows["Q-002"]["open"] == "" and rows["Q-003"]["open"] == ""


def test_an_answer_that_admits_a_gap_is_partial_and_one_that_answers_something_else_is_set_aside():
    result = run([{"answers": [
        {"question": "Q-002", "status": "answered",
         "answer": "Two approval levels. They did not mention who approves below 5,000.",
         "quotes": [{"segment": "S-003", "quote": "need two approvals, the manager"}]},
        {"question": "Q-003", "status": "deferred",
         "answer": "The client did not specify a payroll system. They will confirm the number of users later.",
         "quotes": [{"segment": "S-002", "quote": "maybe twelve next year"}]},
        {"question": "Q-001", "status": "answered", "answer": "Twelve users; they will not provide historical data.",
         "quotes": [{"segment": "S-004", "quote": "twelve users need Accounting"}]},
    ]}])
    rows = {row["question_id"]: row for row in result["answers"]}
    assert rows["Q-002"]["status"] == "partial" and rows["Q-002"]["open"] == ""  # no made-up open part
    assert rows["Q-003"]["status"] == "not_discussed"
    assert [row["question_id"] for row in result["set_aside"]] == ["Q-003"]
    assert "not addressed" in result["set_aside"][0]["reason"]
    assert rows["Q-001"]["status"] == "answered"  # "will not provide" is part of the answer, not a gap


def test_second_look_sets_aside_unrelated_answers_and_downgrades_overclaimed_ones():
    calls: list = []
    result = run([
        {"answers": [
            {"question": "Q-001", "status": "answered", "answer": "Twelve users.",
             "quotes": [{"segment": "S-004", "quote": "twelve users need Accounting from day one"}]},
            {"question": "Q-002", "status": "answered", "answer": "Two levels.",
             "quotes": [{"segment": "S-003", "quote": "need two approvals, the manager"}]},
            {"question": "Q-003", "status": "deferred", "answer": "Will confirm.",
             "quotes": [{"segment": "S-002", "quote": "maybe twelve next year"}]},
        ]},
        {"checks": [{"item": 1, "verdict": "answers"}, {"item": 2, "verdict": "partly"},
                    {"item": 3, "verdict": "unrelated"}]},
    ], calls=calls)
    rows = {row["question_id"]: row for row in result["answers"]}
    assert rows["Q-001"]["status"] == "answered"
    assert rows["Q-002"]["status"] == "partial" and rows["Q-002"]["open"] == ""  # no made-up open part
    assert rows["Q-003"]["status"] == "not_discussed"
    assert result["set_aside"][0]["question_id"] == "Q-003" and "second check" in result["set_aside"][0]["reason"]
    # The check sees only the question and the quoted words, not the first model's answer.
    check_message = calls[-1]["messages"][1]["content"]
    assert "maybe twelve next year" in check_message and "Will confirm." not in check_message


def test_no_check_request_when_nothing_was_found():
    calls: list = []
    result = run([{"answers": []}], calls=calls)
    assert not any("You check answers" in call["messages"][0]["content"] for call in calls)
    assert result["requests"] == len(calls) == 2  # the matching request and one second search


def test_answers_that_only_say_the_question_was_not_discussed_are_recognised():
    for sentence in ["No inventory valuation method was discussed in this part of the workshop.",
                     "This topic was not answered in the excerpt.",
                     "Warranty handling was not discussed in this part of the transcript.",
                     "The transcript does not mention signature templates, signer counts, or audit trails.",
                     "Multiple currencies were not addressed in this excerpt."]:
        assert wa.admits_not_addressed(sentence), sentence
    for sentence in ["The transcript does not discuss vendor rating specifically, but it does say vendor performance "
                     "should use a consistent scorecard.",
                     "The client said they will provide a warehouse list, but the number of locations was not stated.",
                     "They will not provide historical data before 2020.",
                     "Twelve users need Accounting."]:
        assert not wa.admits_not_addressed(sentence), sentence


def test_second_search_finds_answers_the_first_pass_missed():
    calls: list = []
    targeted = [{"answers": [{"question": "Q-002", "status": "answered", "answer": "Two approvals above 5,000.",
                              "quotes": [{"segment": "S-003", "quote": "above 5,000 need two approvals"}]}]}]
    result = run([{"answers": []}], calls=calls, targeted=targeted)
    rows = {row["question_id"]: row for row in result["answers"]}
    assert rows["Q-002"]["status"] == "answered"
    second = next(call for call in calls if wa.TARGETED_HEADING in call["messages"][1]["content"])
    assert "S-003" in second["messages"][1]["content"] and "Q-002" in second["messages"][1]["content"]
    # Its answers get the second look too, with the whole segment as context.
    check = next(call for call in calls if "You check answers" in call["messages"][0]["content"])
    assert "In context: Purchase orders above 5,000 need two approvals, the manager" in check["messages"][1]["content"]


def test_relevant_segments_include_the_reply_after_a_matching_question():
    segments = [{"id": "S-001", "text": "How many warehouses and internal locations are in scope?"},
                {"id": "S-002", "text": "We have several storage sites; we will share a list."},
                {"id": "S-003", "text": "Let us talk about payroll."}]
    picked = wa.relevant_segments({"question": "How many warehouse locations are needed?"}, segments)
    assert [segment["id"] for segment in picked] == ["S-001", "S-002"]


def test_between_equally_complete_answers_more_quoted_evidence_wins_over_a_late_recap():
    questions = [{"id": "Q-001", "topic": "Service", "question": "Do you need SLA rules?", "about": []}]
    early = {"question_id": "Q-001", "status": "partial", "answer": "Priority and response times; targets later.",
             "open": "targets", "quotes": [{"segment": "S-001", "quote": "priority and response expectations should be "
                                                                       "recorded and the escalation matrix is pending"}]}
    recap = {"question_id": "Q-001", "status": "partial", "answer": "They will send SLA details.", "open": "all",
             "quotes": [{"segment": "S-009", "quote": "provide ... service SLA details"}]}
    rows = wa.combine(questions, [early, recap], {"S-001": 0, "S-009": 9})
    assert rows[0]["answer"] == "Priority and response times; targets later."
    assert len(rows[0]["mentions"]) == 2
