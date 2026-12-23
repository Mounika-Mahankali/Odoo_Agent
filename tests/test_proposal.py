"""Proposal drafting: outline rules, plan, figure checks and the DOCX output (no network)."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

from docx import Document

from api import proposal as pr


def fake_client(payload: dict, calls: list | None = None):
    def create(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def text_client(answer: str):
    def create(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def approved(item_id: str, fit: str, text: str, **classification) -> dict:
    return {
        "id": item_id, "requirement_id": item_id.upper(), "comparison_text": text, "module": "Finance",
        "source_reference": "Page 3", "comparison_kind": "requirement",
        "classification": {"fit": fit, "apps": ["accounting"], "gaps": [], "rationale": f"{text} is covered.",
                           "assumptions": [], **classification},
        "classification_review": {"status": "approved", "fit": fit},
    }


REQUESTS = [
    {"id": "REQ-090", "kind": "response_content_request", "text": "Company profile, at most 5 pages", "source": "p14"},
    {"id": "REQ-091", "kind": "response_content_request", "text": "Three industry references", "source": "p14"},
    {"id": "REQ-092", "kind": "response_content_request", "text": "Innovation proposals", "source": "p14"},
    {"id": "REQ-093", "kind": "submission_instruction", "text": "Prices as a separate document in INR", "source": "p15"},
]


def test_default_outline_without_rfp_structure():
    outline = pr.plan_outline([], api_key="x", model="m", client=fake_client({}), throttle=False)
    assert outline["source"] == "default"
    blocks = [block for section in outline["sections"] for block in section["blocks"]]
    assert {"executive_summary", "requirement_response", "commercials"} <= set(blocks)


def test_outline_keeps_rfp_structure_and_adds_what_is_missing():
    payload = {
        "sections": [
            {"number": "1", "title": "Company profile", "blocks": ["company_profile"], "request_ids": ["REQ-090"]},
            {"number": "2", "title": "References", "blocks": ["references", "made_up_block"], "request_ids": ["REQ-091"]},
            {"number": "3", "title": "Technical solution", "blocks": ["solution_overview"], "request_ids": []},
            "garbage",
        ],
        "rules": {"currency": "INR", "separate_pricing": True, "keep_numbering": True, "page_limits": ["1: 5 pages"]},
    }
    outline = pr.plan_outline(REQUESTS, api_key="x", model="m", client=fake_client(payload), throttle=False)
    titles = [section["title"] for section in outline["sections"]]
    assert titles[:3] == ["Company profile", "References", "Technical solution"]
    assert outline["sections"][1]["blocks"] == ["references"]
    # REQ-092 was not placed: it becomes its own section with the request as brief.
    innovation = next(s for s in outline["sections"] if "REQ-092" in s["request_ids"])
    assert innovation["blocks"] == ["rfp_specific"] and innovation["brief"] == "Innovation proposals"
    assert any("REQ-092" in note for note in outline["notes"])
    # Core blocks the RFP did not ask for are appended as appendices.
    assert {"Appendix: Requirement compliance matrix", "Appendix: Assumptions and exclusions",
            "Appendix: Clarifications requested"} <= set(titles)
    assert outline["rules"]["currency"] == "INR" and outline["rules"]["separate_pricing"] is True


def test_phase_plan_runs_migration_alongside_build():
    summary = {
        "hours_per_day": 8,
        "by_activity": {"analysis_design": 40, "configuration": 200, "custom_development": 120, "data_migration": 300,
                        "testing": 40},
        "allowances": [{"name": "project_management", "hours": 100}, {"name": "user_acceptance_testing", "hours": 40},
                       {"name": "training", "hours": 30}, {"name": "go_live_support", "hours": 20}],
    }
    plan = {row["phase"]: row for row in pr.phase_plan(summary, team_size=2)}  # 80 hours a week
    assert plan["analysis"]["start_week"] == 1 and plan["analysis"]["weeks"] == 1
    assert plan["build"]["start_week"] == 2 and plan["build"]["weeks"] == 4
    assert plan["migration"]["start_week"] == 2 and plan["migration"]["weeks"] == 4
    assert plan["testing"]["start_week"] == 6
    assert plan["management"]["person_days"] == 12.5


def test_unsupported_numbers_ignores_known_figures_small_counts_years_and_tokens():
    facts = "users: 1,200 across 4 plants; effort_person_days: 310.5"
    text = "About 1,200 users in 4 plants, 310.5 person-days, go-live in 2027, 3 phases, [ORG_14] and 75 sites."
    assert pr.unsupported_numbers(text, facts) == ["75"]


def test_write_sections_flags_invented_figures_and_verifies_user_count():
    requests = [{"id": "0:executive_summary", "title": "Executive summary", "block": "executive_summary",
                 "guidance": "short", "brief": ""}]
    answer = ("=== SECTION 1 ===\nWe save 37 percent for [ORG_1].\n\n- Bullet\n"
              "=== USERS ===\n150 | \u201cAround 150 users across two legal entities\u201d")
    written, licence = pr.write_sections(
        requests, "context: Around 150 users across two legal entities", ["Around 150 users across two legal entities"],
        api_key="x", model="m", version="20.0", client=text_client(answer), throttle=False,
    )
    assert written["0:executive_summary"]["text"] == "We save 37 percent for [ORG_1].\n\n- Bullet"
    assert written["0:executive_summary"]["flags"] == ["figure 37 is not in the extracted facts; check it"]
    assert licence == {"count": 150, "quote": "Around 150 users across two legal entities"}

    answer = "=== SECTION 1 ===\nText\n=== USERS ===\n500 | Around 500 users in total"
    _, licence = pr.write_sections(requests, "", ["Around 150 users across two legal entities"], api_key="x",
                                   model="m", version="20.0", client=text_client(answer), throttle=False)
    assert licence is None


def test_parse_written_handles_missing_sections_and_no_users():
    sections, users = pr.parse_written("intro\n=== SECTION 2 ===\nSecond\n=== SECTION 1 ===\nFirst\n=== USERS ===\nnone")
    assert sections == {2: "Second", 1: "First"} and users is None


def test_implementation_approach_is_written_only_without_a_methodology():
    outline = pr.default_outline()
    with_library = {r["block"] for r in pr.section_requests(outline, {"methodology": "Our method"})}
    without = {r["block"] for r in pr.section_requests(outline, {})}
    assert "implementation_approach" not in with_library and "implementation_approach" in without


def _inputs(outline: dict, **overrides) -> pr.DraftInputs:
    items = [approved("r1", "standard", "General ledger for [ORG_1]"),
             approved("r2", "custom", "Dealer incentive", gaps=["slab engine"])]
    summary = {"hours_per_day": 8, "total_days": 20.0, "range_80": [140, 180], "by_app": {"accounting": 120},
               "requirements_hours": 100, "app_setup_hours": 20, "allowances": [
                   {"name": "project_management", "percent": 15, "hours": 18}],
               "client_questions": [{"requirement_id": "R2", "question": "How many slabs for [ORG_1]?"}]}
    values = dict(
        title="Odoo ERP implementation proposal", client_name="Acme GmbH", company_name="", outline=outline,
        items=items, summary=summary, plan=pr.phase_plan({**summary, "by_activity": {"configuration": 80}}, 3),
        written={}, library={"company_profile": "We are an Odoo partner."}, replacements={"[ORG_1]": "Acme GmbH"},
        settings={"day_rate": None, "currency": "INR"}, licence_users=150, edition_note="Edition to be confirmed.",
        review_notes=["Check the plan."],
    )
    values.update(overrides)
    return pr.DraftInputs(**values)


def _text(content: bytes) -> str:
    document = Document(io.BytesIO(content))
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        parts.extend(cell.text for row in table.rows for cell in row.cells)
    return "\n".join(parts)


def test_documents_restore_names_highlight_placeholders_and_split_pricing():
    outline = pr.default_outline()
    outline["rules"]["separate_pricing"] = True
    outline["sections"][0]["title"] = "Summary for [ORG_1]"
    written = {"0:executive_summary": {"text": "We propose Odoo for [ORG_1].\n\n- **Fast**: yes\n- Simple", "flags": []}}
    documents = pr.build_documents(_inputs(outline, written=written, review_notes=["Ask [ORG_1] about scope."]))
    assert set(documents) == {"proposal", "commercial"}
    text = _text(documents["proposal"])
    assert "We propose Odoo for Acme GmbH." in text and "[ORG_1]" not in text
    assert "1. Summary for Acme GmbH" in text and "Ask Acme GmbH about scope." in text
    bold = [run.text for p in Document(io.BytesIO(documents["proposal"])).paragraphs for run in p.runs if run.bold]
    assert "Fast" in bold and "**" not in text
    assert "Internal review notes" in text
    assert "We are an Odoo partner." in text
    assert "Prices are provided in a separate commercial document." in text
    assert "[To be provided: Client references" in text  # empty library entry
    commercial = _text(documents["commercial"])
    assert "[To be provided: day rate]" in commercial and "150" in commercial
    highlighted = [run for paragraph in Document(io.BytesIO(documents["proposal"])).paragraphs
                   for run in paragraph.runs if run.text.startswith("[To be provided")]
    assert highlighted and all(run.font.highlight_color is not None for run in highlighted)


def test_day_rate_fills_amounts_in_a_single_document():
    outline = pr.default_outline()
    documents = pr.build_documents(_inputs(outline, settings={"day_rate": 500, "currency": "INR"}))
    assert set(documents) == {"proposal"}
    text = _text(documents["proposal"])
    assert "Amounts in INR." in text and "10,000" in text  # 20 person-days x 500


def test_template_body_is_replaced_but_styles_kept(tmp_path):
    template = Document()
    template.add_paragraph("Old client text that must not leak")
    path = tmp_path / "template.docx"
    template.save(path)
    documents = pr.build_documents(_inputs(pr.default_outline()), path)
    assert "Old client text" not in _text(documents["proposal"])


def test_review_notes_list_what_a_human_must_check():
    outline = pr.default_outline()
    outline["rules"].update(deadline="15 January", page_limits=["Company profile: 5 pages"])
    items = [approved("r1", "standard", "GL"), {**approved("r2", "custom", "X"), "classification_review": {}}]
    notes = pr.review_notes(outline=outline, items=items, requirements=[], summary=None,
                            written={"0:risks": {"flags": ["figure 75 is not in the extracted facts; check it"]}},
                            library={}, settings={}, licence={"count": 150, "quote": "150 users"})
    joined = "\n".join(notes)
    assert "Deadline: 15 January" in joined and "Company profile: 5 pages" in joined
    assert "R2" in joined and "No effort estimate yet" in joined and "figure 75" in joined
    assert "Company library is empty for: Implementation methodology" in joined
    assert "No day rate set" in joined and "User count 150" in joined


def test_changed_fit_uses_the_consultants_reason_not_the_models():
    from api import effort_estimate as ee

    with_note = approved("r1", "standard", "Dealer incentive")
    with_note["classification_review"] = {"status": "approved", "fit": "custom", "note": "Slab engine needs code."}
    without_note = approved("r2", "standard", "Rebates")
    without_note["classification_review"] = {"status": "approved", "fit": "custom", "note": ""}
    assert pr._remark(with_note) == "Slab engine needs code."
    assert pr._remark(without_note) == "[To be provided: reason for this response]"
    assert pr._remark(approved("r3", "standard", "GL")) == "GL is covered."

    block = ee._requirement_block(0, with_note, [])
    assert "changed the fit from standard to custom; reason: Slab engine needs code." in block
    assert "is covered" not in block  # the model's argument for "standard" is not passed on

    notes = pr.review_notes(outline=pr.default_outline(), items=[with_note, without_note], requirements=[],
                            summary=None, written={}, library={}, settings={}, licence=None)
    assert any("R2" in note and "no note" in note for note in notes)


def test_clarifications_use_the_merged_questions_when_current():
    base = _inputs(pr.default_outline())
    merged = [{"topic": "Incentives", "question": "How many incentive slabs does [ORG_1] use?",
               "about": ["R2", "R7"], "merged_from": 2}]
    text = _text(pr.build_documents(_inputs(pr.default_outline(),
                                            summary={**base.summary, "merged_questions": merged}))["proposal"])
    assert "How many incentive slabs does Acme GmbH use?" in text and "R2, R7" in text
    assert "How many slabs for Acme GmbH?" not in text
    # Without a current merged list the original questions are used.
    assert "How many slabs for Acme GmbH?" in _text(pr.build_documents(base)["proposal"])
