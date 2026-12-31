"""Phase 2 review: the consultant's decisions on workshop results, and how approved decisions flow back into phase 1.

Answers (step 3). Every frozen question ends in one of two places: an approved answer (a confirmed fact) and/or an
approved assumption (what we take for granted because the client did not answer). An open point the consultant marks
"ask the client again" gets a follow-up question in the next workshop round (api/workshop_rounds.py); once that
follow-up is answered, the earlier assumption is dropped.
Approved answers are attached to the requirements each question came from (`clarifications` on comparison items),
so classification and estimates of exactly those items are redone with the client's answer; answers about an app or
the project as a whole go into the project context. The proposal lists them as confirmed or assumed.

Requirement changes (step 4). An accepted finding changes phase-1 data once: a changed requirement is compared and
estimated with the workshop wording, a removed one is rejected, a new one is added as an approved requirement.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence


REVIEW_STATUSES = ("pending", "approved", "rejected")


# --- Answers ---------------------------------------------------------------------------------------------------

# Wording older matching runs stored when the model named no open part; it means nothing to the client.
_GENERIC_OPEN = re.compile(r"parts the (?:quoted words do not cover|answer says were not discussed)", re.I)
REMAINING_DETAILS = "The remaining details will be confirmed in the analysis."


def client_assumption(text: str) -> str:
    """An assumption as the client reads it: generic placeholder wording becomes a plain sentence."""
    text = (text or "").strip()
    if _GENERIC_OPEN.search(text):
        return REMAINING_DETAILS
    return text


def suggested_answer_review(row: dict) -> dict:
    """What the consultant is offered for a question, from what the transcripts said (redacted wording)."""
    status, question = row["status"], row["question"]
    open_part = "" if _GENERIC_OPEN.search(row.get("open") or "") else (row.get("open") or "").strip()
    if row.get("awaiting"):
        return {"answer": "", "assumption": ""}  # Asked for a workshop that has not been processed yet.
    if status == "answered":
        return {"answer": row["answer"], "assumption": ""}
    if status == "partial":
        return {"answer": row["answer"],
                "assumption": f"To be confirmed in the analysis: {open_part}" if open_part else REMAINING_DETAILS}
    if status == "deferred":
        return {"answer": row["answer"], "assumption": f"The client will confirm: {open_part}" if open_part
                else "The client will confirm the remaining details during the analysis."}
    return {"answer": "", "assumption": f"Not discussed in the workshops; to be confirmed in the analysis: {question}"}


def answer_review_rows(rows: Sequence[dict], stored: dict[str, dict]) -> list[dict]:
    """Each matched question with the consultant's saved decision, or the suggestion while there is none.

    `changed_since_review` is set when the transcripts now say something else than when the decision was saved."""
    result = []
    for row in rows:
        decision = stored.get(row["question_id"])
        suggestion = suggested_answer_review(row)
        if decision:
            review = {"status": decision.get("status", "pending"), "answer": decision.get("answer", ""),
                      "assumption": decision.get("assumption", ""),
                      "needs_clarity": bool(decision.get("needs_clarity")),
                      "changed_since_review": decision.get("based_on") != row["answer"]}
        else:
            review = {"status": "pending", **suggestion, "needs_clarity": False, "changed_since_review": False}
        result.append({**row, "review": review, "suggestion": suggestion})
    return result


def save_answer_reviews(stored: dict[str, dict], updates: Iterable[dict], rows: Sequence[dict]) -> dict[str, dict]:
    """Merge the consultant's decisions; `based_on` remembers the matched answer each decision was made against."""
    matched = {row["question_id"]: row for row in rows}
    merged = dict(stored)
    for update in updates:
        question_id = update["question_id"]
        if question_id not in matched:
            raise ValueError(f"{question_id} is not one of the frozen questions.")
        merged[question_id] = {
            "status": update["status"],
            "answer": " ".join((update.get("answer") or "").split()),
            "assumption": " ".join((update.get("assumption") or "").split()),
            "needs_clarity": bool(update.get("needs_clarity")),
            "based_on": matched[question_id]["answer"],
        }
    return merged


def answered_by_follow_up(questions: Sequence[dict], stored: dict[str, dict]) -> set[str]:
    """Questions whose open part a later follow-up question got an approved answer for (directly or further down
    the chain of follow-ups): their own assumption no longer applies."""
    parents = {question["id"]: question_parents(question) for question in questions}
    answered: set[str] = set()
    for question in questions:
        decision = stored.get(question["id"]) or {}
        if decision.get("status") != "approved" or not decision.get("answer"):
            continue
        queue = list(parents.get(question["id"]) or [])
        while queue:
            current = queue.pop()
            if current in answered:
                continue
            answered.add(current)
            queue.extend(parents.get(current) or [])
    return answered


def question_parents(question: dict) -> list[str]:
    """The earlier questions a follow-up asks about (one merged follow-up can cover several)."""
    return list(question.get("parents") or ([question["parent"]] if question.get("parent") else []))


def approved_answers(questions: Sequence[dict], stored: dict[str, dict]) -> list[dict]:
    """Approved decisions in question order, each with its question and the requirements it concerns."""
    superseded = answered_by_follow_up(questions, stored)
    result = []
    for question in questions:
        decision = stored.get(question["id"]) or {}
        assumption = "" if question["id"] in superseded else decision.get("assumption", "")
        if decision.get("status") != "approved" or not (decision.get("answer") or assumption):
            continue
        result.append({"question_id": question["id"], "topic": question.get("topic") or "General",
                       "question": question["question"], "about": list(question.get("about") or []),
                       "answer": decision.get("answer", ""), "assumption": assumption})
    return result


def clarifications_by_requirement(answers: Sequence[dict]) -> dict[str, list[dict]]:
    """requirement id (REQ-013) -> the approved answers about it."""
    by_requirement: dict[str, list[dict]] = {}
    for answer in answers:
        entry = {key: answer[key] for key in ("question_id", "question", "answer", "assumption")}
        for reference in answer["about"]:
            if not str(reference).startswith("app:"):
                by_requirement.setdefault(str(reference), []).append(entry)
    return by_requirement


def with_clarifications(items: Sequence[dict], by_requirement: dict[str, list[dict]]) -> list[dict]:
    """The comparison items whose clarifications changed, updated. An item without approved answers carries none,
    so its classification and estimate keys stay as they were before phase 2."""
    changed = []
    for item in items:
        new = by_requirement.get(str(item.get("requirement_id"))) or []
        if (item.get("clarifications") or []) == new:
            continue
        updated = {key: value for key, value in item.items() if key != "clarifications"}
        if new:
            updated["clarifications"] = new
        changed.append(updated)
    return changed


def project_context_lines(answers: Sequence[dict]) -> list[str]:
    """Answers about an app or the project as a whole (no requirement of their own), for the project context."""
    lines = []
    for answer in answers:
        if any(not str(reference).startswith("app:") for reference in answer["about"]):
            continue
        if answer["answer"]:
            lines.append(f"Confirmed by the client: {answer['answer']}")
        if answer["assumption"]:
            lines.append(f"Assumed: {answer['assumption']}")
    return lines


def clarification_lines(clarifications: Sequence[dict]) -> list[str]:
    """Prompt lines for one requirement (classification and estimate)."""
    lines = []
    for entry in clarifications:
        if entry.get("answer"):
            lines.append(f"client's answer in the workshops (to \"{entry['question']}\"): {entry['answer']}")
        if entry.get("assumption"):
            lines.append(f"agreed assumption: {entry['assumption']}")
    return lines


def clarification_key_part(item: dict) -> list:
    """Added to the classification and estimate keys only when the item has approved answers."""
    return [[entry.get("question_id"), entry.get("answer", ""), entry.get("assumption", "")]
            for entry in item.get("clarifications") or []]


def proposal_clarifications(questions: Sequence[dict], stored: dict[str, dict]) -> list[dict]:
    """Every frozen question with its outcome for the proposal's clarifications section."""
    superseded = answered_by_follow_up(questions, stored)
    rows = []
    for question in questions:
        decision = stored.get(question["id"]) or {}
        approved = decision.get("status") == "approved"
        assumption = "" if question["id"] in superseded else decision.get("assumption", "")
        rows.append({
            "question_id": question["id"], "round": int(question.get("round") or 1),
            "topic": question.get("topic") or "General", "question": question["question"],
            "answer": decision.get("answer", "") if approved else "",
            "assumption": client_assumption(assumption) if approved and assumption else "",
            "outcome": ("confirmed" if decision.get("answer") else "assumed") if approved else "open",
        })
    return rows


# --- Requirement changes ---------------------------------------------------------------------------------------

def change_review_rows(findings: Sequence[dict], stored: dict[str, dict]) -> list[dict]:
    """Findings with the consultant's decision (accepted findings show whether they were applied)."""
    rows = []
    for finding in findings:
        decision = stored.get(finding["id"]) or {}
        rows.append({**finding, "review": {
            "status": decision.get("status", "pending"),
            "text": decision.get("text", finding.get("proposed_text", "")),
            "applied": decision.get("applied", False),
            "applied_requirement_id": decision.get("applied_requirement_id"),
        }})
    return rows


def plan_change(finding: dict, decision: dict, requirements: Sequence[dict]) -> dict | None:
    """What an accepted, not yet applied finding does to the requirements:
    {"action": "update"|"reject"|"add"|"none", ...}. None when it no longer applies (the requirement is gone)."""
    if decision.get("status") != "approved" or decision.get("applied"):
        return None
    kind = finding["type"]
    text = (decision.get("text") or finding.get("proposed_text") or "").strip()
    if kind == "confirmed":
        return {"action": "none"}
    if kind == "new":
        return {"action": "add", "text": text, "module": finding.get("module") or None,
                "requirement_type": finding.get("requirement_type") or "functional"}
    target = next((record for record in requirements if record.get("requirement_id") == finding.get("requirement_id")),
                  None)
    if target is None:
        return None
    if kind == "removed":
        return {"action": "reject", "id": target["id"]}
    if kind == "changed" and text:
        return {"action": "update", "id": target["id"], "text": text}
    return None
