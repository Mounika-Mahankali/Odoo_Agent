"""Effort estimation: task checks, PERT maths, totals and the approval gate (no network)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

from api import effort_estimate as ee


def classified(fit: str, status: str = "approved", **extra) -> dict:
    return {
        "id": extra.pop("id", "r1"),
        "requirement_id": "REQ-001",
        "comparison_text": "Three-level approval of purchase orders above a threshold",
        "comparison_kind": "requirement",
        "module": "Purchasing",
        "classification": {"fit": fit, "apps": ["purchase"], "gaps": [], "rationale": "Approval rules exist."},
        "classification_review": {"status": status, "fit": fit, "note": ""},
        **extra,
    }


def fake_client(payload: dict, calls: list | None = None):
    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_pert_expected_and_spread():
    expected, spread = ee.pert(4, 8, 16)
    assert expected == (4 + 32 + 16) / 6
    assert spread == 2


def test_item_fit_needs_an_approved_classification():
    assert ee.item_fit(classified("custom", status="pending_review")) is None
    assert ee.item_fit(classified("custom")) == "custom"
    item = classified("custom")
    item["classification_review"]["fit"] = "configuration"
    assert ee.item_fit(item) == "configuration"


def test_estimate_key_changes_with_the_approved_fit():
    item = classified("configuration")
    before = ee.estimate_key(item)
    item["classification_review"]["fit"] = "custom"
    assert ee.estimate_key(item) != before


def test_tasks_are_sorted_cleaned_and_totalled():
    estimate = ee._Estimate(id="0", tasks=[
        ee._Task(activity="Configuration", low=6, likely=2, high=4),   # out of order
        ee._Task(activity="testing", low=-3, likely=1, high=2),        # negative becomes 0
        ee._Task(activity="configuration", low=0, likely=0, high=0),   # empty, dropped
    ])
    result = ee.verify_estimate(estimate, classified("configuration"))
    assert [(t["low"], t["likely"], t["high"]) for t in result["tasks"]] == [(2, 4, 6), (0, 1, 2)]
    assert result["expected_hours"] == round(4 + 1, 1)
    assert result["low_hours"] == 2 and result["high_hours"] == 8
    assert result["flags"] == []


def test_fit_checks_flag_inconsistent_tasks():
    custom_dev = ee._Task(activity="custom_development", low=8, likely=16, high=24)
    config = ee._Task(activity="configuration", low=2, likely=4, high=6)
    assert ee.verify_estimate(ee._Estimate(id="0", tasks=[custom_dev]), classified("standard"))["flags"]
    assert ee.verify_estimate(ee._Estimate(id="0", tasks=[config]), classified("custom"))["flags"]
    assert not ee.verify_estimate(ee._Estimate(id="0", tasks=[custom_dev]), classified("custom"))["flags"]
    partial = classified("partial")
    partial["classification"]["gaps"] = ["no fourth approval level"]
    assert ee.verify_estimate(ee._Estimate(id="0", tasks=[config]), partial)["flags"]
    assert ee.verify_estimate(ee._Estimate(id="0"), classified("custom"))["flags"] == ["no tasks were estimated"]


def test_oversized_and_unknown_tasks_are_flagged():
    estimate = ee._Estimate(id="0", tasks=[
        ee._Task(activity="custom_development", low=100, likely=200, high=400),
        ee._Task(activity="magic", low=1, likely=2, high=3),
    ])
    flags = ee.verify_estimate(estimate, classified("custom"))["flags"]
    assert any("workshop" in flag for flag in flags)
    assert any("unknown activity" in flag for flag in flags)


def test_estimate_items_maps_positions_and_flags_missing_answers():
    calls: list = []
    payload = {"items": [{"id": 0, "complexity": "High", "tasks": [
        {"activity": "custom_development", "description": "Approval engine", "low": 8, "likely": 12, "high": 20},
    ], "drivers": ["three levels"], "questions": ["How many approvers?", "Which plants apply?", "Who signs off?", "What is the threshold?"], "confidence": 0.7}]}
    first, second = classified("custom"), classified("configuration", id="r2")
    results = ee.estimate_items(
        [first, second], context_lines=["About 120 users in 3 plants"], references={},
        api_key="x", model="m", version="20.0", client=fake_client(payload, calls), throttle=False,
    )
    assert len(calls) == 1
    assert "About 120 users in 3 plants" in calls[0]["messages"][1]["content"]
    by_id = {item["id"]: estimate for item, estimate in results}
    assert by_id["r1"]["complexity"] == "high"
    assert len(by_id["r1"]["questions"]) == 3
    assert by_id["r1"]["key"] == ee.estimate_key(first)
    assert by_id["r2"]["flags"][0] == "the model returned no estimate for this requirement"


def test_references_are_shown_to_the_model():
    reference = {"id": "old", "requirement_text": "Two-level PO approval", "fit": "configuration",
                 "model_hours": 20.0, "approved_hours": 10.0, "tasks": [{"activity": "configuration", "expected": 8.0}]}
    block = ee._requirement_block(0, classified("configuration"), [reference])
    assert ('"Two-level PO approval" | first estimate 20h, consultant approved 10h | '
            "first estimate's tasks: configuration 8h") in block


def test_app_setup_keeps_only_requested_apps():
    usage = ee.app_usage([classified("configuration"), classified("not_software", id="r2")])
    assert usage == {"purchase": {"configuration": 1}}
    payload = {"items": [
        {"id": "purchase", "tasks": [{"activity": "configuration", "low": 8, "likely": 16, "high": 24}]},
        {"id": "invented_app", "tasks": [{"activity": "configuration", "low": 1, "likely": 1, "high": 1}]},
    ]}
    setup = ee.estimate_app_setup(usage, context_lines=[], api_key="x", model="m", version="20.0",
                                  client=fake_client(payload), throttle=False)
    assert list(setup) == ["purchase"]
    assert setup["purchase"]["expected_hours"] == 16


def test_summarize_totals_allowances_and_overrides():
    def estimated(item_id, fit, hours, sd, status="pending_review", override=None):
        item = classified(fit, id=item_id)
        item["estimate"] = {"key": ee.estimate_key(item), "expected_hours": hours, "sd": sd,
                            "tasks": [{"activity": "configuration", "expected": hours}],
                            "questions": ["How many?"], "flags": []}
        item["estimate_review"] = {"status": status, "hours": override, "note": ""}
        return item

    items = [
        estimated("a", "configuration", 10, 2),
        estimated("b", "custom", 20, 4, status="approved", override=30),   # consultant's 30h wins
        estimated("c", "custom", 50, 5, status="rejected"),                # excluded
        classified("not_software", id="d"),
        classified("custom", status="pending_review", id="e"),
    ]
    setup = {"purchase": {"expected_hours": 16, "sd": 2, "tasks": [], "questions": []}}
    settings = {"allowances": {"project_management": 10}, "hours_per_day": 8, "app_hours": {"purchase": 20}}
    summary = ee.summarize(items, setup, settings)

    assert summary["requirements_hours"] == 40
    assert summary["app_setup_hours"] == 20
    assert summary["build_hours"] == 60
    assert summary["allowances"] == [{"name": "project_management", "percent": 10.0, "hours": 6.0}]
    assert summary["total_hours"] == 66
    assert summary["total_days"] == round(66 / 8, 1)
    counts = summary["counts"]
    assert (counts["estimated"], counts["rejected"], counts["not_estimable"], counts["waiting_for_fit"]) == (2, 1, 1, 1)
    spread = (2 + 4 * 1.5 + 2 * 20 / 16) * 1.1
    assert summary["range_80"] == [round(66 - ee.Z_80 * spread, 1), round(66 + ee.Z_80 * spread, 1)]
    assert len(summary["client_questions"]) == 2


def test_malformed_task_entries_are_skipped_not_fatal():
    content = json.dumps({"items": [
        {"id": 0, "tasks": [{"activity": "custom_development", "low": 8, "likely": 12, "high": 16},
                            "low", ":8", "likely", ":12"]},
        "not an object",
    ]})
    estimates = ee.parse_estimates(content)
    result = ee.verify_estimate(estimates["0"], classified("custom"))
    assert result["expected_hours"] == 12
    assert result["flags"] == ["4 malformed task entries were ignored"]


def test_rows_rejected_in_classification_review_are_left_out():
    rejected = classified("custom", status="rejected", id="x")
    rejected["estimate"] = {"key": ee.estimate_key(rejected), "expected_hours": 40, "sd": 4, "tasks": [],
                            "questions": [], "flags": []}
    pending = classified("custom", status="pending_review", id="y")
    summary = ee.summarize([rejected, pending], {}, {"allowances": {}, "hours_per_day": 8})
    assert summary["counts"]["excluded"] == 1 and summary["counts"]["waiting_for_fit"] == 1
    assert summary["total_hours"] == 0
    assert ee.is_excluded(rejected) and not ee.is_excluded(pending)


def test_garbled_question_lists_are_repaired():
    # Exactly what the model produced for REQ-041 in a real run.
    garbled = ['Approximately how many fixed assets will be loaded at go\u2011live?",'
               '"Which depreciation methods (linear, declining balance, etc.) are required?",'
               '"Are there multiple legal entities with separate asset books?"]', "confidence", ":0.8"]
    assert ee.clean_list(garbled, 3) == [
        "Approximately how many fixed assets will be loaded at go\u2011live?",
        "Which depreciation methods (linear, declining balance, etc.) are required?",
        "Are there multiple legal entities with separate asset books?",
    ]
    curly = ['Do you have a numbering scheme?",""Will assets be imported in bulk initially?",""Is barcode needed for codes?\u201d]']
    assert ee.clean_list(curly) == ["Do you have a numbering scheme?", "Will assets be imported in bulk initially?",
                                    "Is barcode needed for codes?"]
    assert ee.clean_list(["Normal question about scope?", "Normal question about scope?"]) == ["Normal question about scope?"]


def scripted_client(answer, calls: list):
    """A fake client whose reply is computed from the user message."""
    def create(**kwargs):
        calls.append(kwargs)
        content = json.dumps(answer(kwargs["messages"][1]["content"], len(calls)))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_goals_are_flagged_instead_of_estimated():
    item = classified("standard")
    result = ee.verify_estimate(ee._Estimate(id="0", deliverable=False), item)
    assert result["goal"] is True
    assert result["flags"] == [ee.GOAL_FLAG]          # no "no tasks were estimated" noise on top
    assert result["expected_hours"] == 0
    assert ee.verify_estimate(ee._Estimate(id="0", deliverable="true", tasks=[
        {"activity": "configuration", "low": 1, "likely": 2, "high": 3}]), item)["goal"] is False


def test_app_setup_is_batched_and_skipped_apps_are_asked_again():
    usage = {f"app{n:02d}": {"standard": 1} for n in range(11)}
    calls: list = []

    def answer(message: str, call: int) -> dict:
        asked = [line[2:].split(" ")[0].rstrip(":") for line in message.split("## Apps to estimate now\n")[1].splitlines()]
        # The first round answers every app except app03; the retry answers it.
        return {"items": [
            {"id": app, "covered_by": "platform" if app == "app01" else "",
             "tasks": [] if app == "app01" else [{"activity": "configuration", "low": 2, "likely": 4, "high": 6}]}
            for app in asked if app != "app03" or call > 2
        ]}

    setup = ee.estimate_app_setup(usage, context_lines=[], api_key="x", model="m", version="20.0",
                                  sections={"app00": "finance"}, client=scripted_client(answer, calls), throttle=False)
    assert len(calls) == 3                               # 8 + 3 apps, then app03 alone
    assert "app00 (documentation section: finance)" in calls[0]["messages"][1]["content"]
    assert "app10" in calls[0]["messages"][1]["content"]   # every app is listed for covered_by
    assert sorted(setup) == sorted(usage)
    assert setup["app03"]["expected_hours"] == 4 and not ee.missing_setup(setup)
    assert setup["app01"] == {**setup["app01"], "covered_by": "platform", "expected_hours": 0.0}


def test_app_setup_only_redoes_the_requested_apps_and_reports_misses():
    usage = {"crm": {"standard": 1}, "sales": {"standard": 2}}
    calls: list = []
    setup = ee.estimate_app_setup(usage, context_lines=[], api_key="x", model="m", version="20.0", only=["sales"],
                                  client=scripted_client(lambda message, call: {"items": []}, calls), throttle=False)
    assert list(setup) == ["sales"]
    assert ee.missing_setup(setup) == ["sales"]
    assert len(calls) == 2                               # asked, then asked once more
    assert "- crm" not in calls[0]["messages"][1]["content"]


def test_client_questions_are_merged_and_stay_traceable():
    questions = [
        {"requirement_id": "REQ-001", "question": "How many legal entities are in scope?"},
        {"requirement_id": "REQ-002", "question": "How many legal entities are in scope"},   # same wording
        {"requirement_id": "REQ-003", "question": "Which companies must be consolidated?"},
        {"requirement_id": "app:payroll", "question": "Which countries run payroll?"},
        {"requirement_id": "REQ-004", "question": "Which banks do you use?"},
    ]
    calls: list = []

    def answer(message: str, call: int) -> dict:
        assert message.count("legal entities") == 1     # exact repeats merged locally
        return {"questions": [
            {"topic": "legal entities", "question": "Which legal entities are in scope, and which consolidate?",
             "sources": [1, 2]},
            {"topic": "Payroll", "question": "Which countries run payroll?", "sources": ["3", 99]},
        ]}

    merged = ee.consolidate_questions(questions, api_key="x", model="m",
                                      client=scripted_client(answer, calls), throttle=False)
    assert len(calls) == 1
    assert merged[0] == {"topic": "Legal entities", "question": "Which legal entities are in scope, and which consolidate?",
                         "about": ["REQ-001", "REQ-002", "REQ-003"], "merged_from": 3}
    assert merged[1]["about"] == ["app:payroll"]
    # The model left out the bank question: it is kept, not lost.
    assert merged[2]["question"] == "Which banks do you use?" and merged[2]["topic"] == "Other"
    assert sum(row["merged_from"] for row in merged) == len(questions)


def test_question_merge_survives_a_failed_answer_and_changes_key():
    questions = [{"requirement_id": f"REQ-{n}", "question": f"Question number {n} about topic {n}?"} for n in range(4)]
    calls: list = []
    merged = ee.consolidate_questions(questions, api_key="x", model="m",
                                      client=scripted_client(lambda message, call: {"questions": "broken"}, calls),
                                      throttle=False)
    assert [row["question"] for row in merged] == [row["question"] for row in questions]
    assert ee.questions_key(questions) != ee.questions_key(questions[:3])


def test_question_batches_get_one_set_of_topics_and_merge_across_batches(monkeypatch):
    monkeypatch.setattr(ee, "QUESTION_BATCH_TOKENS", 60)
    questions = [{"requirement_id": f"REQ-{n}", "question": text} for n, text in enumerate([
        "Which user roles do you need in the new system?",
        "How many payroll structures do you run each month?",
        "Which login method should your users have?",
        "Which countries run payroll for your employees?",
    ])]
    calls: list = []

    def answer(message, call):
        lines = message.splitlines()
        if calls[-1]["messages"][0]["content"].startswith("The topics below"):
            return {"topics": {line: ("Users and access" if "Users" in line or "Login" in line else "HR and payroll")
                               for line in lines}}
        rows = [line.split(". ", 1)[1] for line in lines]
        if call <= 2:  # first pass: each batch names its own topics
            return {"questions": [{"topic": ("Users" if "user" in text.casefold() else "Payroll Setup"),
                                   "question": text, "sources": [n]} for n, text in enumerate(rows, 1)]}
        # second pass: related questions arrive side by side and are merged
        return {"questions": [{"topic": "ignored", "question": " / ".join(rows),
                               "sources": list(range(1, len(rows) + 1))}]}

    merged = ee.consolidate_questions(questions, api_key="x", model="m",
                                      client=scripted_client(answer, calls), throttle=False)
    topics = [row["topic"] for row in merged]
    assert topics.count("Users and access") >= 1 and topics.count("HR and payroll") >= 1
    assert topics == sorted(topics, key=topics.index)  # each topic in one block
    assert "ignored" not in topics
    assert sum(row["merged_from"] for row in merged) == len(questions)


def test_topics_differing_in_spelling_are_one_topic():
    rows = ee.group_by_topic([{"topic": "Users & Access", "question": "a"}, {"topic": "Payroll", "question": "b"},
                              {"topic": "users and access", "question": "c"}])
    assert [(row["topic"], row["question"]) for row in rows] == [
        ("Users & Access", "a"), ("Users & Access", "c"), ("Payroll", "b")]
