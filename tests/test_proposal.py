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
            "Appendix: Open clarifications"} <= set(titles)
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


def test_users_marker_on_one_line_is_parsed_and_never_printed():
    sections, users = pr.parse_written("=== SECTION 1 ===\nFirst\n=== USERS === 120 | 120 users")
    assert sections == {1: "First"} and users == (120, "120 users")
    sections, users = pr.parse_written("=== SECTION 1 ===\nFirst\n=== USERS === none")
    assert sections == {1: "First"} and users is None
    # A text cached before the fix still holds the marker: it is stripped when the document is built.
    written = {"0:executive_summary": {"text": "Summary text\n=== USERS === none", "flags": []}}
    text = _text(pr.build_documents(_inputs(pr.default_outline(), written=written))["proposal"])
    assert "Summary text" in text and "USERS" not in text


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
    assert "1. Summary for Acme GmbH" in text
    # Review notes are shown in the app next to the download, never in the client's document.
    assert "Ask Acme GmbH about scope." not in text and "Internal review notes" not in text
    bold = [run.text for p in Document(io.BytesIO(documents["proposal"])).paragraphs for run in p.runs if run.bold]
    assert "Fast" in bold and "**" not in text
    assert "We are an Odoo partner." in text
    assert "Prices are provided in a separate commercial document." in text
    assert "[To be provided: Client references" in text  # empty library entry
    commercial = _text(documents["commercial"])
    assert "[To be provided: implementation price]" in commercial and "150" in commercial
    highlighted = [run for paragraph in Document(io.BytesIO(documents["proposal"])).paragraphs
                   for run in paragraph.runs if run.text.startswith("[To be provided")]
    assert highlighted and all(run.font.highlight_color is not None for run in highlighted)


def test_day_rate_fills_amounts_in_a_single_document():
    outline = pr.default_outline()
    documents = pr.build_documents(_inputs(outline, settings={"day_rate": 500, "currency": "INR"}))
    assert set(documents) == {"proposal"}
    text = _text(documents["proposal"])
    assert "10,000 INR" in text  # 20 person-days x 500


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
    assert "How many incentive slabs does Acme GmbH use?" in text and "R2, R7" not in text
    assert "How many slabs for Acme GmbH?" not in text
    # Without a current merged list the original questions are used.
    assert "How many slabs for Acme GmbH?" in _text(pr.build_documents(base)["proposal"])


def test_outline_uses_each_block_once_and_keeps_rules_out_of_the_chapters():
    requests = [
        {"id": "R1", "kind": "submission_instruction", "text": "Questions until 22 August", "source": ""},
        {"id": "R2", "kind": "response_content_request", "text": "Technical solution", "source": ""},
        {"id": "R3", "kind": "response_content_request", "text": "Process model", "source": ""},
        {"id": "R4", "kind": "response_content_request", "text": "Compile everything into one offer document",
         "source": ""},
        {"id": "R5", "kind": "response_content_request", "text": "Filled-in bidder response list", "source": ""},
    ]
    payload = {
        "sections": [
            {"number": "1", "title": "Submission instructions", "blocks": ["rfp_specific"], "request_ids": ["R1"]},
            {"number": "2", "title": "Technical solution", "blocks": ["solution_overview", "implementation_approach"],
             "request_ids": ["R2"]},
            {"number": "3", "title": "Process model", "blocks": ["implementation_approach", "risks"],
             "request_ids": ["R3"]},
            {"number": "4", "title": "Bidder response list", "blocks": ["requirement_response"], "request_ids": ["R5"]},
        ],
        "rule_ids": ["R4"],
        "rules": {"keep_numbering": True},
    }
    outline = pr.plan_outline(requests, api_key="x", model="m", client=fake_client(payload), throttle=False)
    titles = [section["title"] for section in outline["sections"]]
    assert "Submission instructions" not in titles  # a rule, not a chapter
    assert not any("R4" in section["request_ids"] for section in outline["sections"])
    assert any("R4" in note and "submission rule" in note for note in outline["notes"])
    process = next(section for section in outline["sections"] if section["title"] == "Process model")
    assert process["blocks"] == ["risks"]
    assert process["refs"] == [{"block": "implementation_approach", "see": "2. Technical solution"}]
    # The response list is the matrix, so no extra appendix for it.
    assert "Appendix: Requirement compliance matrix" not in titles

    document = pr.build_documents(_inputs(outline, library={"methodology": "Six phases."}))["proposal"]
    text = _text(document)
    assert text.count("Six phases.") == 1
    assert "Implementation approach: see 2. Technical solution." in text


def test_library_sections_left_out_by_the_rfp_become_appendices():
    outline = {"sections": [{"number": "1", "title": "Solution", "blocks": ["solution_overview"], "refs": [],
                             "request_ids": [], "brief": ""}], "rules": {}, "source": "rfp", "notes": []}
    library = {"support": "Three months of free support.", "data_protection": "ISO 27001 controls.", "references": ""}
    completed = pr.complete_outline(outline, library)
    titles = [section["title"] for section in completed["sections"]]
    assert titles == ["Solution", "Appendix: Support and warranty", "Appendix: Data protection and security"]
    assert pr.complete_outline(completed, library) == completed  # idempotent
    assert len(outline["sections"]) == 1  # the cached outline is not changed


def test_identifiers_are_not_flagged_as_figures():
    assert pr.unsupported_numbers("REQ-013 and REQ-065 need FR_12 and section 4.2; 75 users.", "") == ["75"]


def test_markdown_tables_deep_headings_and_numbered_lists_are_rendered():
    written = {"0:executive_summary": {"text": (
        "### Executive summary\n#### Configuration (standard)\n1. First step\n2. Second step\n\n"
        "| Phase | Duration |\n| --- | --- |\n| Analysis | 2 weeks |\n---\nClosing line"), "flags": []}}
    content = pr.build_documents(_inputs(pr.default_outline(), written=written))["proposal"]
    document = Document(io.BytesIO(content))
    paragraphs = [(p.style.name, p.text) for p in document.paragraphs]
    assert ("Heading 4", "Configuration (standard)") in paragraphs
    assert ("Normal", "1.\tFirst step") in paragraphs and ("Normal", "2.\tSecond step") in paragraphs
    assert not any(text.startswith(("#", "|", "---")) for _, text in paragraphs)
    assert not any(text == "Executive summary" and style != "Heading 1" for style, text in paragraphs)
    cells = [[cell.text for cell in row.cells] for table in document.tables for row in table.rows]
    assert ["Phase", "Duration"] in cells and ["Analysis", "2 weeks"] in cells


def test_each_numbered_list_starts_from_its_own_numbers():
    written = {"0:executive_summary": {"text": "1. Alpha\n2. Beta\n\nBetween\n\n1. Gamma", "flags": []}}
    document = Document(io.BytesIO(pr.build_documents(_inputs(pr.default_outline(), written=written))["proposal"]))
    texts = [p.text for p in document.paragraphs]
    assert "1.\tGamma" in texts and "3.\tGamma" not in texts


def test_client_facing_wording():
    unreviewed = {**approved("r9", "custom", "Biometric integration"), "classification_review": {}}
    unreviewed["classification"]["rationale"] = "The supplied passages do not mention biometric devices."
    assert pr._remark(unreviewed) == pr.TO_CONFIRM_REMARK
    reviewed = approved("r8", "standard", "GL")
    reviewed["classification"]["rationale"] = "The supplied passages describe journals."
    assert pr._remark(reviewed) == "The Odoo documentation describes journals."

    items = [approved("r1", "standard", "GL for [ORG_1]"),
             {**approved("r2", "custom", "X", apps=["field_service"]), "classification_review": {}}]
    requirements = [{"record_kind": "requirement", "requirement_text": "[ORG_1] needs [ORG_2] data", "review_status": ""},
                    {"record_kind": "project_context", "requirement_text": "[ORG_1] has 3 plants", "review_status": ""}]
    facts = pr.build_facts(items, requirements, None, [], "20.0", client=pr.client_token(requirements),
                           edition="enterprise")
    text = pr.facts_text(facts)
    assert "_" not in text.replace("[ORG_1]", "").replace("[ORG_2]", "")
    assert "Client (the organisation that issued the RFP): [ORG_1]" in text
    assert "Odoo edition: Odoo Enterprise" in text and "Hosting: to be confirmed" in text
    assert "Standard: 1" in text and "To be confirmed: 1" in text
    assert "Field Service" not in text  # apps of unreviewed rows are not proposed


def test_review_notes_catch_currency_rate_and_edition_conflicts():
    outline = pr.default_outline()
    outline["rules"]["currency"] = "EUR"
    item = approved("r1", "standard", "Payroll", edition="enterprise")
    notes = "\n".join(pr.review_notes(outline=outline, items=[item], requirements=[], summary={"hours_per_day": 8.5},
                                      written={}, library={}, settings={"currency": "INR", "day_rate": 100,
                                                                        "edition": "community"}, licence=None))
    assert "Currency conflict" in notes and "EUR" in notes
    assert "Day rate 100 INR is per person-day of 8.5 hours" in notes
    assert "Edition is Community, but 1 answer(s) rely on Enterprise features: R1" in notes


def test_bundled_support_text_carries_the_amc_prices_and_they_render_as_a_table():
    from pathlib import Path

    from docx.oxml.ns import qn

    library = json.loads((Path(pr.__file__).parent / "defaults" / "company_library.json").read_text(encoding="utf-8"))
    support = library["support"]
    assert "3,50,000 INR per year" in support and "1,400 INR per hour" in support
    document = Document()
    pr._rich_text(document, support, 1)
    rows = [[cell.text for cell in row.cells] for row in document.tables[0].rows]
    assert rows[0] == ["Package validity", "Hours per pack", "Cost (INR)"]
    assert rows[1][:2] == ["6 months", "500"] and rows[2][:2] == ["1 year", "1,100"]
    # A short table stays on one page: header repeats, rows do not split, every row but the last keeps with next.
    table_rows = document.tables[0].rows
    assert table_rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None
    assert all(row._tr.trPr.find(qn("w:cantSplit")) is not None for row in table_rows)
    keeps = [row.cells[0].paragraphs[0].paragraph_format.keep_with_next for row in table_rows]
    assert keeps == [True, True, None]


def test_review_notes_flag_library_prices_in_another_currency():
    outline = pr.default_outline()
    library = {"support": "Annual maintenance fee: 3,50,000 INR per year.", "terms": "Billed at 1,400 INR per hour."}
    notes = "\n".join(pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written={},
                                      library=library, settings={"currency": "EUR"}, licence=None))
    assert "quotes prices in INR" in notes and "prices in EUR" in notes and "Support and warranty" in notes
    same = pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written={},
                           library=library, settings={"currency": "INR"}, licence=None)
    assert not any("quotes prices in" in note for note in same)


def test_cover_lists_who_prepared_it():
    content = pr.build_documents(_inputs(pr.default_outline(), company_name="Ahex",
                                         settings={"prepared_by": "A. Person\nSales lead"}))["proposal"]
    text = _text(content)
    assert "Prepared and submitted by\nA. Person\nSales lead" in text and "from\nAhex\nto\nAcme GmbH" in text


def test_template_from_pdf_copies_page_header_footer_logo_and_fonts():
    import pymupdf

    from api import pdf_template

    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 10), False)
    pixmap.set_rect(pixmap.irect, (200, 30, 30))
    logo = pixmap.tobytes("png")
    pdf = pymupdf.open()
    for number in range(1, 6):
        page = pdf.new_page(width=595, height=842)
        page.insert_image(pymupdf.Rect(72, 30, 523, 40), stream=logo, keep_proportion=False)
        page.insert_text((240, 820), f"example.com | Page {number}", fontsize=8)
        if number == 1:
            page.insert_image(pymupdf.Rect(220, 120, 375, 180), stream=logo)
            page.insert_text((72, 400), "Proposal title", fontsize=30, fontname="hebo")
        else:
            page.insert_text((72, 130), f"Chapter {number} heading", fontsize=16, fontname="hebo")
            page.insert_text((72, 160), "Second heading", fontsize=16, fontname="hebo")
            for line in range(30):
                page.insert_text((72, 150 + line * 20), "Body text line " * 5, fontsize=11)
    content, summary = pdf_template.template_from_pdf(pdf.tobytes())
    assert summary["page"] == "595 x 842 pt"
    assert summary["header"] == ["image (451 pt wide)"]
    assert summary["footer"] == ["text: example.com | Page 2 (page number)"]
    assert summary["cover_images"] == 2 and summary["body_font"].endswith("11 pt")

    document = Document(io.BytesIO(content))
    section = document.sections[0]
    assert round(section.page_width.pt) == 595 and section.different_first_page_header_footer
    footer_xml = section.footer._element.xml
    assert "PAGE" in footer_xml and "example.com | Page " in section.footer.paragraphs[0].text
    assert "graphicData" in section.header._element.xml
    assert document.styles["Heading 1"].font.size.pt == 16
    assert document.styles["Title"].font.size.pt == 30


def test_client_details_and_contact_are_restored_locally():
    replacements = {"[ORG_1]": "Acme GmbH", "[ORG_2]": "Tally", "[PERSON_1]": "A. Person",
                    "[EMAIL_1]": "a.person@acme.example", "[PHONE_1]": "+49 30 1234567"}
    requirements = [{"requirement_text": "[ORG_1] replaces [ORG_2]; [ORG_1] contact [PERSON_1], [EMAIL_1]"}]
    details = pr.client_details(requirements, replacements)
    assert [(row["kind"], row["value"]) for row in details] == [
        ("Organisation", "Acme GmbH"), ("Organisation", "Tally"), ("Person", "A. Person"),
        ("E-mail", "a.person@acme.example"), ("Phone", "+49 30 1234567")]
    assert details[0]["mentions"] == 2

    written = {"0:executive_summary": {"text": "Send questions to [EMAIL_1].", "flags": []}}
    content = pr.build_documents(_inputs(pr.default_outline(), written=written, replacements=replacements,
                                         settings={"client_contact": "A. Person\na.person@acme.example"}))
    text = _text(content["proposal"])
    assert "Send questions to a.person@acme.example." in text
    assert "Acme GmbH\nA. Person\na.person@acme.example" in text and "[EMAIL_1]" not in text


BLUEPRINT = {"title": "Implementation of Odoo ERP Solution", "sections": [
    {"title": "Company Profile", "blocks": ["company_profile"]},
    {"title": "Executive Summary", "blocks": ["executive_summary"]},
    {"title": "Scope of Work", "blocks": ["challenges_outcomes", "module_scope", "customisations"]},
    {"title": "Architecture", "blocks": ["architecture"], "image": "images/arch.png"},
    {"title": "Estimation and Pricing", "blocks": ["commercials"]},
    {"title": "Notes", "blocks": ["assumptions_exclusions"]},
    {"title": "Requirement Compliance Matrix", "blocks": ["requirement_response"], "annex": True},
]}


def test_company_structure_places_the_rfps_requests_in_the_blueprint():
    rfp = {"sections": [
        {"number": "1", "title": "Our understanding", "blocks": ["business_understanding"], "refs": [],
         "request_ids": ["REQ-1"], "brief": "Describe the client's goals"},
        {"number": "2", "title": "Signed declaration", "blocks": ["rfp_specific"], "refs": [],
         "request_ids": ["REQ-2"], "brief": "Signed declaration of conformity"},
        {"number": "3", "title": "Prices", "blocks": ["effort_estimate"], "refs": [], "request_ids": ["REQ-3"],
         "brief": ""},
    ], "rules": {**pr._Rules().model_dump(), "separate_pricing": True, "currency": "EUR"},
        "notes": [pr.PRICING_NOTE], "rule_ids": ["REQ-9"]}
    outline = pr.company_outline(BLUEPRINT, rfp)
    titles = [(section["number"], section["title"]) for section in outline["sections"]]
    assert titles[:6] == [("1", "Company Profile"), ("2", "Executive Summary"), ("3", "Scope of Work"),
                          ("4", "Architecture"), ("5", "Estimation and Pricing"), ("6", "Notes")]
    # RFP-specific chapters follow the company's chapters; annexes are lettered and come last.
    assert titles[6] == ("7", "Signed declaration")
    assert titles[7] == ("", "Annexure A: Requirement Compliance Matrix")
    # The open questions the blueprint lacks become the last annexure.
    assert titles[8] == ("", "Annexure B: Open clarifications") and len(titles) == 9
    summary = outline["sections"][1]
    assert summary["request_ids"] == ["REQ-1"] and "Describe the client's goals" in summary["brief"]
    assert outline["sections"][4]["request_ids"] == ["REQ-3"]
    assert outline["sections"][3]["image"] == "images/arch.png"
    # Our structure has a pricing chapter, so pricing is no longer forced into a separate document.
    assert outline["rules"]["separate_pricing"] is False and outline["rules"]["currency"] == "EUR"
    assert pr.PRICING_NOTE not in outline["notes"] and outline["rule_ids"] == ["REQ-9"]
    assert outline["source"] == "company"


def test_bundled_blueprint_keeps_long_tables_out_of_the_proposal():
    from pathlib import Path

    blueprint = json.loads((Path(pr.__file__).parent / "defaults" / "proposal_blueprint.json").read_text("utf-8"))
    blocks = {block for section in blueprint["sections"] for block in section["blocks"]}
    assert not blocks & {"requirement_response", "clarifications", "customisations"}
    listed = [s["title"] for s in blueprint["sections"] if s.get("toc_sections", True)]
    assert listed == ["Executive Summary", "Scope of Work", "Our Implementation Methodology", "Notes",
                      "Annual Maintenance Support"]
    # An RFP that asks for a compliance list or customisations gets a note and the scope chapter, not annexures.
    rfp = {"sections": [
        {"number": "1", "title": "Bidder responses", "blocks": ["requirement_response"], "refs": [],
         "request_ids": ["REQ-115"], "brief": ""},
        {"number": "2", "title": "Custom work", "blocks": ["customisations"], "refs": [], "request_ids": ["REQ-7"],
         "brief": ""},
    ], "rules": pr._Rules().model_dump(), "notes": [], "rule_ids": []}
    outline = pr.company_outline(blueprint, rfp)
    titles = [section["title"] for section in outline["sections"]]
    assert not any("Requirement Compliance" in title for title in titles)
    # The only annexure is the questions still open for the client.
    assert [title for title in titles if "Annexure" in title] == ["Annexure A: Open clarifications"]
    assert any("REQ-115" in note and "Excel" in note for note in outline["notes"])
    scope = next(section for section in outline["sections"] if section["title"] == "Scope of Work")
    assert scope["request_ids"] == ["REQ-7"]
    assert outline["sections"][0]["toc_sections"] is False and "toc_sections" not in outline["sections"][1]
    # The RFP's "offer document" chapter is this proposal; an appendix our RFP structure added gets no note.
    rfp["notes"] = ["REQ-114 was not placed in the RFP's structure; it was added as its own section."]
    rfp["sections"] += [
        {"number": "", "title": "Offer document of the supplier", "blocks": ["rfp_specific"], "refs": [],
         "request_ids": ["REQ-114"], "brief": "Offer document of the supplier"},
        {"number": "", "title": "Appendix: Clarifications requested", "blocks": ["clarifications"], "refs": [],
         "request_ids": [], "brief": ""},
    ]
    rfp["sections"].append({"number": "3", "title": "Questions of the bidder", "blocks": ["clarifications"],
                            "refs": [], "request_ids": ["REQ-120"], "brief": ""})
    outline = pr.company_outline(blueprint, rfp)
    annex = next(section for section in outline["sections"] if section["blocks"] == ["clarifications"])
    assert annex["title"] == "Annexure A: Open clarifications" and annex["request_ids"] == ["REQ-120"]
    assert "Offer document of the supplier" not in [section["title"] for section in outline["sections"]]
    assert any("REQ-114" in note and "this proposal itself" in note for note in outline["notes"])
    assert not any("clarifications" in note for note in outline["notes"])
    assert not any("REQ-114 was not placed" in note for note in outline["notes"])


def test_gaps_read_as_what_is_built():
    assert pr.to_build([
        "No documented mapping to cost centres, cost elements, and internal orders.",
        "Timestamped audit trail for approvals is not documented in the provided passages.",
        "The passages do not document end-to-end coverage for Sales and Projects.",
        "No passage explicitly ties approval logging to purchase orders.",
        "No feature for maintaining a customer communication history within Odoo.",
        "Support window is only implied through working hours, not explicitly stated here.",
        "Substitute part handling.",
    ]) == ("Mapping to cost centres, cost elements, and internal orders; Timestamped audit trail for approvals; "
           "End-to-end coverage for Sales and Projects; Approval logging to purchase orders; Maintaining a customer "
           "communication history within Odoo; Support window is only implied through working hours; "
           "Substitute part handling.")
    assert pr.to_build([]) == "" and pr.to_build(["   "]) == ""


def test_compliance_matrix_rows_and_excel():
    from openpyxl import load_workbook

    items = [approved("r1", "standard", "General ledger for [ORG_1]"),
             approved("r2", "partial", "Dealer incentive", gaps=["No documented slab engine in the passages."])]
    rows = pr.compliance_rows(items, {}, {"[ORG_1]": "Acme"})
    assert rows[0][:3] == [1, "General ledger for Acme", "Standard"] and rows[0][3] == pr.app_label("accounting")
    assert rows[1][4].endswith("To build: Slab engine.") and "R2" not in rows[1][1]
    sheet = load_workbook(io.BytesIO(pr.compliance_xlsx(rows, title="Sample RFP"))).active
    assert sheet["A1"].value == "Requirement compliance matrix \u2014 Sample RFP"
    assert [cell.value for cell in sheet[2]] == pr.COMPLIANCE_HEADERS
    assert sheet["B3"].value == "General ledger for Acme" and sheet.freeze_panes == "A3"


def test_brief_chapters_list_only_themselves_in_the_contents():
    document = Document()
    marker = document.add_paragraph("contents")
    profile = document.add_heading("1. Company Profile", 1)
    document.add_heading("At a glance", 2)
    document.add_heading("2. Executive Summary", 1)
    document.add_heading("Purpose", 2)
    entries = pr._number_headings(document, marker, (), {profile._p})
    assert [text for _level, text, _p in entries] == ["1. Company Profile", "2. Executive Summary", "2.1 Purpose"]
    assert "1.1 At a glance" in [p.text for p in document.paragraphs]  # still numbered in the body


def test_tall_diagrams_are_scaled_to_share_a_page():
    import pymupdf
    from docx.shared import Inches

    tall = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 400), False).tobytes("png")
    document = Document()
    pr._picture(document, tall, "First", max_height=pr.DIAGRAM_MAX_HEIGHT)
    pr._picture(document, tall, "Second")
    first, second = document.inline_shapes
    assert first.height <= Inches(pr.DIAGRAM_MAX_HEIGHT) < second.height


def test_rupees_use_indian_grouping_and_captions_stay_with_their_diagram():
    assert pr._money(5300260, "INR", "x") == "53,00,260 INR" and pr._money(300000, "INR", "x") == "3,00,000 INR"
    assert pr._money(999, "INR", "x") == "999 INR" and pr._money(5300260, "EUR", "x") == "5,300,260 EUR"
    import pymupdf

    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False).tobytes("png")
    document = Document()
    pr._picture(document, image, "Solution architecture")
    picture, caption = document.paragraphs[-2:]
    assert picture.paragraph_format.keep_with_next and caption.text == "Solution architecture"


def test_chosen_modules_are_proposed_apps_and_unpriced_ones_are_noted():
    items = [approved("r1", "standard", "Payslips", apps=["payroll"])]
    modules = [{"app": "payroll", "label": "Payroll", "hours": 20.0},
               {"app": "field_service", "label": "Field Service", "hours": 0.0}]
    facts = pr.build_facts(items, [], None, [], "18.0", in_scope=modules)
    assert facts["odoo_apps"] == {"Payroll": 1, "Field Service": 0}
    outline = {"sections": [{"number": "1", "title": "Scope of Work", "blocks": ["module_scope"], "refs": [],
                             "request_ids": [], "brief": ""}], "rules": pr._Rules().model_dump(), "notes": []}
    notes = "\n".join(pr.review_notes(outline=outline, items=items, requirements=[], summary=None, written={},
                                      library={}, settings={"modules": ["payroll", "field_service"]}, licence=None,
                                      modules=modules))
    assert "no estimated hours" in notes and "Field Service" in notes and "Payroll." not in notes


def test_review_notes_name_modules_from_one_shared_requirement():
    items = [approved("r1", "standard", "Authorisation", apps=["users", "point_of_sale"]),
             approved("r2", "standard", "Payslips", apps=["payroll"])]
    modules = [{"app": "point_of_sale", "label": "Point of Sale"}, {"app": "payroll", "label": "Payroll"}]
    outline = {"sections": [{"number": "1", "title": "Scope of Work", "blocks": ["module_scope"], "refs": [],
                             "request_ids": [], "brief": ""}], "rules": pr._Rules().model_dump(), "notes": []}
    notes = "\n".join(pr.review_notes(outline=outline, items=items, requirements=[], summary=None,
                                      written={}, library={}, settings={}, licence=None, modules=modules))
    assert "Point of Sale (R1)" in notes and "Payroll (" not in notes
    chosen = pr.review_notes(outline=outline, items=items, requirements=[], summary=None, written={},
                             library={}, settings={"modules": ["payroll"]}, licence=None, modules=modules[1:])
    assert not any("one requirement which also names" in note for note in chosen)


def test_modules_in_scope_leave_out_platform_and_covered_apps_in_business_order():
    items = [approved("r1", "standard", "Payslips", apps=["payroll"]),
             approved("r2", "standard", "Leads", apps=["crm", "contacts"]),
             approved("r3", "custom", "Pipeline", apps=["crm", "users"]),
             approved("r4", "standard", "Ledger", apps=["accounting", "documents"]),
             {**approved("r5", "standard", "Rejected", apps=["fleet"]), "classification_review": {}}]
    items[4]["classification"]["fit"] = "needs_review"
    summary = {"by_app": {"crm": 40, "payroll": 10, "accounting": 30},
               "app_setup": [{"app": "documents", "covered_by": "accounting"}]}
    categories = {"payroll": "hr", "crm": "sales", "contacts": "essentials", "users": "general",
                  "accounting": "finance", "documents": "productivity", "fleet": "hr"}
    modules = pr.modules_in_scope(items, summary, categories)
    assert [m["app"] for m in modules] == ["crm", "accounting", "payroll"]
    assert modules[0] == {"app": "crm", "label": "Crm", "category": "sales", "hours": 40.0, "count": 2}
    chosen = pr.modules_in_scope(items, summary, categories, ["payroll", "fleet"])
    assert [m["app"] for m in chosen] == ["payroll", "fleet"]


def test_team_timeline_and_milestones_come_from_the_estimate():
    summary = {"hours_per_day": 8, "total_hours": 800, "range_80": [640, 1000],
               "by_activity": {"analysis_design": 80, "configuration": 200, "custom_development": 160,
                               "testing": 40},
               "allowances": [{"name": "project_management", "hours": 80},
                              {"name": "training", "hours": 40}]}
    plan = pr.phase_plan(summary, 3)
    weeks = pr.plan_weeks(plan)
    assert pr.timeline_range(plan, summary) == (round(weeks * 0.8), -(-weeks * 1000 // 800))
    team = {row["role"]: row for row in pr.team_configuration(summary, plan)}
    assert list(team) == ["Project manager", "Functional consultant", "Developer (Odoo/Python)", "QA / tester"]
    assert team["Developer (Odoo/Python)"]["person_weeks"] == 4  # 160 h / 8 / 5
    assert team["Functional consultant"]["person_weeks"] == 8  # (80 + 200 + 40) h
    # Each role is engaged for the weeks of the phases it works in, not for its effort alone.
    phases = {row["phase"]: row for row in plan}
    assert (team["Project manager"]["start_week"], team["Project manager"]["end_week"]) == (1, weeks)
    testing = phases["testing"]
    assert (team["QA / tester"]["start_week"], team["QA / tester"]["weeks"]) == (testing["start_week"], testing["weeks"])
    build = phases["build"]
    assert team["Developer (Odoo/Python)"]["start_week"] == build["start_week"]
    for row in team.values():
        assert row["end_week"] <= weeks and row["people"] * row["weeks"] >= row["person_weeks"] - 1
    modules = [{"app": "crm", "label": "CRM", "category": "sales", "hours": 100},
               {"app": "sales", "label": "Sales", "category": "sales", "hours": 50},
               {"app": "accounting", "label": "Accounting", "category": "finance", "hours": 150}]
    milestones = pr.milestone_plan(plan, modules, ["accounting"])
    names = [row["milestone"] for row in milestones]
    assert names[0] == "Analysis and solution design" and "CRM, Sales, Accounting" in milestones[0]["scope"]
    waves = [row for row in milestones if row["milestone"].startswith("Module-wise")]
    build = next(row for row in plan if row["phase"] == "build")
    assert waves[0]["start_week"] == build["start_week"]
    assert waves[-1]["end_week"] == build["start_week"] + build["weeks"] - 1
    if len(waves) == 2:
        assert "CRM, Sales" in waves[0]["scope"] and "custom developments" in waves[1]["scope"]
    assert pr.weeks_text(3, 3) == "Week 3" and pr.weeks_text(3, 5) == "Weeks 3\u20135"


def test_company_draft_has_modules_with_features_and_images_and_no_internal_ids(tmp_path):
    import pymupdf

    image = tmp_path / "images" / "crm.png"
    image.parent.mkdir()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 30), False)
    pixmap.set_rect(pixmap.irect, (40, 90, 200))
    image.write_bytes(pixmap.tobytes("png"))
    (tmp_path / "images" / "arch.png").write_bytes(pixmap.tobytes("png"))
    outline = pr.company_outline(BLUEPRINT, pr.default_outline())
    modules = [{"app": "crm", "label": "Crm", "category": "sales", "hours": 10, "count": 1},
               {"app": "accounting", "label": "Accounting", "category": "finance", "hours": 10, "count": 1}]
    scope_index = next(i for i, s in enumerate(outline["sections"]) if "module_scope" in s["blocks"])
    written = {f"{scope_index}:module_features:accounting": {
        "text": "Journals :: Record entries per journal.\n- **Bank sync** :: Import statements.", "flags": []}}
    library = {"company_profile": "We are an Odoo partner.", "terms": "- Payment terms in the contract.",
               "architecture": "Three tiers.\n\n### Odoo.sh\nManaged cloud.\n\n### On-premise\nYour servers.",
               "deliverables": "- A configured Odoo system"}
    inputs = _inputs(outline, modules=modules, written=written, library=library, assets_dir=tmp_path,
                     app_features={"crm": {"title": "Customer Relationship Management", "image": "images/crm.png",
                                           "features": [["Lead scoring", "Rank leads automatically."]]}},
                     settings={"day_rate": 500, "currency": "INR", "hosting": "odoo_sh", "licence_price": 100},
                     subtitle="Proposal")
    content = pr.build_documents(inputs)["proposal"]
    text = _text(content)
    document = Document(io.BytesIO(content))
    assert "1. Company Profile" in text and "Annexure A: Requirement Compliance Matrix" in text
    assert "Customer Relationship Management" in text and "Lead scoring" in text
    assert "Journals" in text and "Bank sync" in text and "Import statements." in text
    # CRM: library diagram; Accounting: drawn from its features; this project's architecture; the timeline of the
    # milestone plan; the blueprint image. No integrations were named, so no integration diagram.
    assert len(document.inline_shapes) == 5
    assert "Indicative timeline" in text and "Integrations and the data exchanged" not in text
    assert "Solution architecture for this project" in text
    assert "Managed cloud." in text and "Your servers." not in text  # only the chosen hosting option
    assert "Implementation line items" in text and "Team configuration" in text and "Milestone plan" in text
    assert "15,000 INR" in text  # licence: 150 users x 100
    assert "A configured Odoo system" in text and "Payment terms in the contract." in text
    # The compliance matrix numbers rows; internal ids and page references stay out of the client's document.
    headers = [[cell.text for cell in table.rows[0].cells] for table in document.tables]
    assert ["#", "Requirement", "Response", "Odoo apps", "Remarks"] in headers
    assert ["#", "Requirement", "Type", "Gap in standard Odoo"] in headers
    assert "R1" not in text and "Page 3" not in text
    # Table of contents field with the entries already written in. It is not updated on open: after Protected
    # View Word would update it before laying out the pages and number every entry 1. Without a PDF renderer the
    # entries have no page numbers (and no dot leader).
    body = document.element.body.xml
    assert 'TOC \\o "1-3"' in body and "updateFields" not in document.settings.element.xml
    assert 'w:dirty' not in body
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    toc_at = paragraphs.index("Table of Contents")
    assert paragraphs[toc_at + 1] == "1. Company Profile"
    entries = paragraphs[toc_at + 1:paragraphs.index("1. Company Profile", toc_at + 2)]
    assert "Annexure A: Requirement Compliance Matrix" in entries
    assert not any("Internal review notes" in entry or pr._PAGE_PLACEHOLDER in entry for entry in entries)
    # Modules are listed under their chapter section, numbered like it (4.2.1 ...).
    crm = next(entry for entry in entries if entry.endswith("Customer Relationship Management"))
    import re
    assert re.match(r"^\d+\.\d+\.1 Customer", crm)
    assert any(p.text == crm and p.style.name == "Heading 3" for p in document.paragraphs)


def test_project_plan_table_has_no_effort_column():
    outline = {**pr.default_outline(), "sections": [{"number": "1", "title": "Plan", "blocks": ["project_plan"],
                                                    "refs": [], "request_ids": [], "brief": ""}]}
    document = Document(io.BytesIO(pr.build_documents(_inputs(outline))["proposal"]))
    assert [cell.text for cell in document.tables[0].rows[0].cells] == ["Phase", "Start week", "Duration (weeks)"]


def test_feature_lists_written_by_the_model_are_parsed_and_requested_per_missing_module():
    assert pr.parse_features("1. Payslips :: Monthly payslips\nnot a feature line\n- Accruals - Leave accrual") == [
        ["Payslips", "Monthly payslips"], ["Accruals", "Leave accrual"]]
    outline = pr.company_outline(BLUEPRINT, pr.default_outline())
    requests = pr.section_requests(outline, {"risks": "Standard risks."}, [
        {"app": "payroll", "label": "Payroll", "topics": ["Payslips", "Salary structures"],
         "requirements": ["Monthly payroll"]}])
    feature = next(r for r in requests if r["block"] == "module_features")
    assert feature["id"].endswith(":module_features:payroll")
    assert "Payslips; Salary structures" in feature["brief"] and "Monthly payroll" in feature["brief"]
    assert {r["block"] for r in requests} >= {"executive_summary", "challenges_outcomes", "assumptions_exclusions"}


def test_chapters_without_content_of_their_own_are_left_out_and_numbers_close_up():
    assert not pr.has_words("[ORG_27]") and not pr.has_words(" [ORG_1], [PERSON_2] ") and pr.has_words("Offer")
    rfp = {"sections": [
        {"number": "8", "title": "Supplementary Documents", "blocks": ["rfp_specific"], "refs": [],
         "request_ids": ["REQ-114"], "brief": "Any further documents the bidder wishes to add"},
        {"number": "", "title": "[ORG_27]", "blocks": ["rfp_specific"], "refs": [], "request_ids": ["REQ-117"],
         "brief": "[ORG_27]"},
        {"number": "9", "title": "Declaration", "blocks": ["rfp_specific"], "refs": [], "request_ids": ["REQ-120"],
         "brief": "Signed declaration"},
    ], "rules": pr._Rules().model_dump(), "notes": [], "rule_ids": []}
    outline = pr.company_outline(BLUEPRINT, rfp)
    titles = [section["title"] for section in outline["sections"]]
    assert "[ORG_27]" not in titles and any("has no content of its own" in note for note in outline["notes"])
    offer = titles.index("Supplementary Documents")
    declaration = titles.index("Declaration")
    written = {f"{offer}:rfp_specific": {"text": "NONE", "flags": []},
               f"{declaration}:rfp_specific": {"text": "[To be provided: signed declaration]", "flags": []}}
    assert pr.omitted_sections(outline, written) == {offer}
    text = _text(pr.build_documents(_inputs(outline, written=written))["proposal"])
    assert "Supplementary Documents" not in text
    assert f"{offer + 1}. Declaration" in text  # numbered as if the declined chapter were never there
    notes = pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written=written,
                            library={}, settings={}, licence=None)
    assert any("Supplementary Documents" in note and "REQ-114" in note and "left out" in note for note in notes)
    # A chapter the RFP did not place is noted as added, unless it was then left out: never both.
    outline["notes"].append("REQ-114 was not placed in the RFP's structure; it was added as its own section.")
    notes = pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written=written,
                            library={}, settings={}, licence=None)
    assert not any("REQ-114 was not placed" in note for note in notes)


def test_feature_rows_are_unique_and_titles_tidy():
    rows = pr.unique_features([["Electronic Signature", "Sign quotes"], ["Electronic signature", "Sign quotes online"],
                               ["Quotations", "Templates"]])
    assert rows == [["Electronic Signature", "Sign quotes online"], ["Quotations", "Templates"]]
    assert pr.tidy_title("Customer Relationship Management ( CRM )") == "Customer Relationship Management (CRM)"
    library = json.loads((pr.Path(__file__).resolve().parents[1] / "api/defaults/app_features.json").read_text("utf-8"))
    for app, entry in library.items():
        assert entry["title"] == pr.tidy_title(entry["title"]), app
        assert len(pr.unique_features(entry["features"])) == len(entry["features"]), app


def test_columns_are_wide_enough_for_their_longest_word():
    from docx.shared import Inches

    document = Document()
    rows = [[n, "A long requirement sentence " * 6, "Standard", "Description", 10] for n in range(1, 12)]
    pr._table(document, ["#", "Requirement", "Response", "Remarks", "Weeks"], rows)
    widths = [cell.width for cell in document.tables[0].rows[1].cells]
    assert widths[2] >= Inches(0.085) * len("Standard") + Inches(0.2) - 635  # Word stores twips
    assert widths[3] >= Inches(0.085) * len("Description") + Inches(0.2) - 635
    assert widths[1] == max(widths)  # the long text still gets the most room


def test_terms_name_only_the_work_the_estimate_has_hours_for():
    summary = {**_inputs(pr.default_outline()).summary, "by_activity": {"custom_development": 120, "integration": 0}}
    text = _text(pr.build_documents(_inputs(pr.default_outline(), summary=summary))["proposal"])
    assert "Our estimate includes 120 hours for custom development." in text
    summary["by_activity"]["integration"] = 30
    text = _text(pr.build_documents(_inputs(pr.default_outline(), summary=summary))["proposal"])
    assert "Our estimate includes 150 hours for custom development and integrations." in text


def test_clarification_topics_spelled_differently_stay_together():
    summary = {**_inputs(pr.default_outline()).summary, "merged_questions": [
        {"topic": "Users and access", "question": "Which roles?"},
        {"topic": "Payroll", "question": "Which countries run payroll?"},
        {"topic": "Users & Access", "question": "Which login method?"},
    ]}
    document = Document(io.BytesIO(pr.build_documents(_inputs(pr.default_outline(), summary=summary))["proposal"]))
    rows = [[cell.text for cell in row.cells] for table in document.tables for row in table.rows]
    table = [row for row in rows if len(row) == 3 and row[0] in ("1", "2", "3") and "?" in row[2]]
    assert [row[1] for row in table] == ["Users and access", "Users and access", "Payroll"]


def test_documentation_names_label_the_modules():
    items = [approved("r1", "standard", "Leads", apps=["crm"])]
    modules = pr.modules_in_scope(items, None, {"crm": "sales"}, names={"crm": "CRM"})
    assert modules[0]["label"] == "CRM" and pr.app_label("field_service") == "Field Service"
    facts = pr.build_facts(items, [], None, [], in_scope=modules)
    assert facts["odoo_apps"] == {"CRM": 1}


def test_diagrams_are_drawn_from_the_projects_data():
    from api import diagrams

    with_systems = diagrams.architecture(groups=[("Sales & CRM", ["Sales", "CRM"]), ("Finance", ["Accounting"])],
                                         hosting="Odoo.sh", edition="Odoo Enterprise", custom_count=3,
                                         integrations=["SAP SuccessFactors", "Biometric devices"])
    without = diagrams.architecture(groups=[("Finance", ["Accounting"])], hosting="Hosting to be confirmed",
                                    edition="Odoo Community")
    assert with_systems.startswith(b"\x89PNG") and without.startswith(b"\x89PNG") and with_systems != without
    assert diagrams.module_overview("Payroll", ["Payslips", "Salary rules"]).startswith(b"\x89PNG")


def test_external_systems_are_named_by_the_writer_and_restored_for_the_diagram():
    outline = pr.company_outline(BLUEPRINT, pr.default_outline())
    home = pr.diagram_home(outline)
    assert home and outline["sections"][home[0]]["blocks"] == ["architecture"]
    requests = pr.section_requests(outline, {}, (), ["Integrate with [ORG_2] for employee data"])
    request = next(r for r in requests if r["block"] == "integration_systems")
    assert request["id"] == f"{home[0]}:integration_systems" and "[ORG_2]" in request["brief"]
    assert not any(r["block"] == "integration_systems" for r in pr.section_requests(outline, {}))
    written = {request["id"]: {"text": "- [ORG_2] SuccessFactors :: employee master data\n2. Biometric devices.\n",
                               "flags": []}}
    assert pr.integration_names(outline, written) == ["[ORG_2] SuccessFactors", "Biometric devices"]
    assert pr.integration_details(outline, written) == [("[ORG_2] SuccessFactors", "employee master data"),
                                                       ("Biometric devices", "")]
    modules = [{"app": "payroll", "label": "Payroll", "category": "hr", "hours": 5, "count": 1}]
    inputs = _inputs(outline, written=written, modules=modules, replacements={"[ORG_2]": "SAP"})
    text = _text(pr.build_documents(inputs)["proposal"])
    assert "Integrations and the data exchanged" in text and "Solution architecture for this project" in text
    assert pr.integration_names(outline, {request["id"]: {"text": "NONE", "flags": []}}) == []
    notes = pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written=written, library={},
                            settings={}, licence=None)
    assert any("named by AI" in note and "Biometric devices" in note for note in notes)
    # In the RFP's own structure the diagram goes with the solution chapter.
    rfp_outline = {**pr.default_outline()}
    assert pr.diagram_home(rfp_outline)[1] == "solution_overview"


def test_timeline_and_integration_diagrams_are_pngs():
    from api import diagrams

    chart = diagrams.timeline([("1. Analysis", 1, 2), ("2. Build", 3, 8), ("3. Go-live", 9, 9)], 9)
    flow = diagrams.integration_flow([("SAP SuccessFactors", "employee master data"), ("Biometric devices", "")])
    assert chart.startswith(b"\x89PNG") and flow.startswith(b"\x89PNG")


def test_compliance_matrix_shows_list_elements_as_full_sentences():
    item = {**approved("r1", "standard", "invoicing"), "source_text": "invoicing", "comparison_kind": "requirement"}
    derived = {**approved("r2", "standard", "The solution must consolidate reports."), "source_text": "reporting",
               "comparison_kind": "pain_point"}
    statements = {"r1": "Automate repetitive tasks such as invoicing to reduce manual work.",
                  "r2": "Difficulties such as reporting."}
    assert pr.requirement_wording(item, statements) == statements["r1"]
    assert pr.requirement_wording(derived, statements) == "The solution must consolidate reports."
    outline = {**pr.default_outline(), "sections": [{"number": "1", "title": "Matrix", "refs": [],
               "blocks": ["requirement_response"], "request_ids": [], "brief": ""}]}
    text = _text(pr.build_documents(_inputs(outline, items=[item, derived], statements=statements))["proposal"])
    assert statements["r1"] in text and "Difficulties such as reporting." not in text


def test_non_breaking_hyphens_print_as_plain_hyphens():
    from api import diagrams

    assert diagrams.clean("Real\u2011time, two\u2011factor") == "Real-time, two-factor"
    written = {"0:executive_summary": {"text": "Real\u2011time dashboards", "flags": []}}
    text = _text(pr.build_documents(_inputs(pr.default_outline(), written=written))["proposal"])
    assert "Real-time dashboards" in text and "\u2011" not in text
    assert diagrams.custom_label(3) == "3 custom developments"
    assert diagrams.custom_label(1, 2) == "1 custom development and 2 integrations"


def test_repeated_requirements_appear_once_and_are_noted():
    items = [approved("r1", "standard", "Vendor evaluation process"),
             approved("r2", "standard", "Vendor evaluation process."),
             approved("r3", "standard", "Goods receipt")]
    items[0]["classification_review"] = {"status": "pending_review"}
    unique = pr.unique_items(items)
    assert [item["requirement_id"] for item in unique] == ["R2", "R3"]
    assert pr.duplicate_requirements(items) == [["R1", "R2"]]
    notes = pr.review_notes(outline=pr.default_outline(), items=items, requirements=[], summary=None, written={},
                            library={}, settings={}, licence=None)
    assert any(note.startswith("R1, R2 have the same wording") for note in notes)


def test_rationales_never_mention_the_provided_documentation():
    assert pr.client_wording("The provided documentation does not mention it.") == \
        "The Odoo documentation does not mention it."
    assert pr.client_wording("as the documentation describes") == "as the Odoo documentation describes"


def test_open_requirements_are_facts_so_the_text_does_not_solve_them():
    items = [approved("r1", "standard", "General ledger"),
             {"requirement_id": "r2", "comparison_text": "Link employee master data with SuccessFactors",
              "classification": {}, "module": "HR"}]
    facts = pr.build_facts(items, [], None, [])
    assert facts["open_points"] == ["Link employee master data with SuccessFactors"]


def test_milestones_mention_integrations_only_when_there_are_some():
    summary = {"hours_per_day": 8, "by_activity": {"configuration": 80, "custom_development": 40}}
    plan = pr.phase_plan(summary, 2)
    modules = [{"app": "crm", "label": "CRM", "category": "sales", "hours": 10}]
    scope = " ".join(row["scope"] for row in pr.milestone_plan(plan, modules, ["crm"], integrations=False))
    assert "custom developments" in scope and "integrations" not in scope


def test_markers_written_loosely_still_split_sections():
    sections, _ = pr.parse_written("**=== SECTION 1: Risks ===**\nFirst\n=== Section 2 ===\nSecond")
    assert sections == {1: "First", 2: "Second"}


def test_a_skipped_section_is_asked_for_once_more():
    requests = [{"id": f"{n}:{block}", "title": block, "block": block, "guidance": "short", "brief": ""}
                for n, block in ((0, "executive_summary"), (1, "risks"))]
    answers = ["=== SECTION 1 ===\nSummary\n=== USERS ===\nnone", "=== SECTION 1 ===\n- Data quality risk"]
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = answers[min(len(calls), len(answers)) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    written, _ = pr.write_sections(requests, "", [], api_key="x", model="m", version="20.0", client=client,
                                   throttle=False)
    assert len(calls) == 2 and "Section 1: risks" in calls[1]["messages"][1]["content"]
    assert written["0:executive_summary"]["text"] == "Summary"
    assert written["1:risks"] == {"text": "- Data quality risk", "flags": []}

    # Skipped twice: one retry only, and the section is flagged.
    calls.clear()
    answers[1] = ""
    written, _ = pr.write_sections(requests, "", [], api_key="x", model="m", version="20.0", client=client,
                                   throttle=False)
    assert len(calls) == 2 and written["1:risks"]["flags"] == ["the model returned no text for this section"]


def test_indented_bullets_become_sub_items():
    written = {"0:executive_summary": {
        "text": "- Custom development for:\n  - Warranty capture\n  - Cost elements\n- Phased plan", "flags": []}}
    document = Document(io.BytesIO(pr.build_documents(_inputs(pr.default_outline(), written=written))["proposal"]))
    styles = {p.text: p.style.name for p in document.paragraphs
              if p.text in ("Custom development for:", "Warranty capture", "Cost elements", "Phased plan")}
    assert styles["Custom development for:"] == styles["Phased plan"] == "List Bullet"
    assert styles["Warranty capture"] == styles["Cost elements"] == "List Bullet 2"


def test_ai_text_naming_a_to_be_confirmed_system_is_flagged():
    items = [approved("r1", "standard", "GDPR compliant access control"),
             {**approved("r2", "custom", "Link the employee master in Success Factors (SFS) with the ERP"),
              "classification_review": {"status": "pending_review"}}]
    written = {"0:executive_summary": {"text": "Unified employee data between SuccessFactors and Odoo, GDPR ready.",
                                       "flags": []},
               "1:risks": {"text": "- Data migration risk", "flags": []}}
    assert pr.open_point_mentions(items, written) == [("0:executive_summary", "Success Factors", ["R2"])]
    notes = "\n".join(pr.review_notes(outline=pr.default_outline(), items=items, requirements=[], summary=None,
                                      written=written, library={}, settings={}, licence=None))
    assert "Section executive summary mentions \u201cSuccess Factors\u201d" in notes and "(R2)" in notes
    assert "GDPR" not in pr.open_point_terms(items)
    # Saying it is confirmed in analysis is the right handling: no note.
    handled = {"0:executive_summary": {"text": "- The SuccessFactors link will be confirmed with the client during "
                                               "analysis.", "flags": []}}
    assert pr.open_point_mentions(items, handled) == []


def test_client_wording_keeps_capital_and_verb_after_replacing_passages():
    assert pr.client_wording("The passages describe vendor bills but do not mention ratings.") == \
        "The Odoo documentation describes vendor bills but does not mention ratings."
    assert pr.client_wording("the provided passages do not show a budget import.") == \
        "The Odoo documentation does not show a budget import."


def test_summary_counts_repeated_wordings_once():
    same = "Vendor evaluation with standard parameters"
    items = [approved("r1", "standard", "General ledger"), approved("r2", "standard", same),
             approved("r3", "standard", same)]
    facts = pr.build_facts(items, [], None, [])
    assert sum(facts["requirements_by_fit"].values()) == 2


def test_licence_price_without_users_is_noted():
    def notes(settings, licence=None):
        return "\n".join(pr.review_notes(outline=pr.default_outline(), items=[], requirements=[], summary=None,
                                         written={}, library={}, settings=settings, licence=licence))

    assert "number of licence users is not" in notes({"licence_price": 100})
    assert "number of licence users is not" not in notes({"licence_price": 100, "licence_users": 40})
    assert "number of licence users is not" not in notes({"licence_price": 100}, {"count": 40, "quote": "40 users"})


def test_a_retried_section_answered_without_its_marker_is_kept():
    requests = [{"id": f"{n}:{block}", "title": block, "block": block, "guidance": "short", "brief": ""}
                for n, block in ((0, "executive_summary"), (1, "rfp_specific"))]
    answers = ["=== SECTION 1 ===\nSummary\n=== USERS ===\nnone", "NONE"]
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = answers[len(calls) - 1]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    written, _ = pr.write_sections(requests, "", [], api_key="x", model="m", version="20.0", client=client,
                                   throttle=False)
    assert pr.declined(written["1:rfp_specific"])
    # With several sections asked for, an answer without markers is not guessed at.
    assert pr.parse_written("Some text")[0] == {} and pr.parse_written("Some text", single=True)[0] == {1: "Some text"}


def test_an_empty_rfp_chapter_names_the_chapter_not_the_internal_block():
    outline = pr.default_outline()
    outline["sections"].append({"number": "", "title": "Offer document of the supplier", "blocks": ["rfp_specific"],
                                "refs": [], "request_ids": [], "brief": ""})
    text = _text(pr.build_documents(_inputs(outline))["proposal"])
    assert "[To be provided: what the RFP asks for under \u201cOffer document of the supplier\u201d]" in text
    assert "no other block covers" not in text


def _fake_renderer(calls: list):
    """A PDF renderer stand-in: every heading on its own page from page 3, with a bookmark per heading."""
    import pymupdf

    def render(content: bytes) -> bytes:
        calls.append(content)
        document = Document(io.BytesIO(content))
        headings = [p.text for p in document.paragraphs
                    if p.style is not None and p.style.name in ("Heading 1", "Heading 2", "Heading 3") and p.text]
        pdf = pymupdf.open()
        for _ in range(len(headings) + 2):
            pdf.new_page()
        pdf.set_toc([[1, heading, position + 3] for position, heading in enumerate(headings)])
        return pdf.tobytes()

    return render


def test_sub_sections_are_numbered_and_the_contents_get_page_numbers_from_the_rendered_pdf():
    outline = pr.default_outline()
    index = next(i for i, s in enumerate(outline["sections"]) if s["blocks"] == ["executive_summary"])
    steps = next(i for i, s in enumerate(outline["sections"]) if s["blocks"] == ["business_understanding"])
    written = {f"{index}:executive_summary": {"text": "### Purpose of the project\nWhy.\n\n### Conclusion\nDone.",
                                              "flags": []},
               f"{steps}:business_understanding": {"text": "### Step 1: Analysis\nWorkshops.\n\n### Training\nUsers.",
                                                   "flags": []}}
    library = {"company_profile": "We are an Odoo partner."}
    calls: list = []
    documents = pr.build_documents(_inputs(outline, written=written, library=library),
                                   render_pdf=_fake_renderer(calls))
    assert len(calls) == 2 and documents["proposal_pdf"].startswith(b"%PDF")  # laid out, then rendered numbered
    document = Document(io.BytesIO(documents["proposal"]))
    paragraphs = document.paragraphs
    chapter = next(p.text for p in paragraphs if p.style.name == "Heading 1" and "executive summary" in p.text.lower())
    number = chapter.split(".")[0]
    headings = [p.text for p in paragraphs if p.style.name == "Heading 3"]
    assert f"{number}.1 Purpose of the project" in headings and f"{number}.2 Conclusion" in headings
    # A chapter that numbers its own sections ("Step 1") gets no extra numbers, not even on "Training".
    assert "Step 1: Analysis" in headings and "Training" in headings
    toc_at = next(i for i, p in enumerate(paragraphs) if p.text == "Table of Contents")
    entries = []
    for paragraph in paragraphs[toc_at + 1:]:
        if paragraph.style.name.startswith("Heading"):
            break
        entries.append(paragraph.text)
    # Every entry: its text, a tab with a dot leader, and the page the renderer put the heading on (from page 3).
    all_headings = [p.text for p in paragraphs if p.style.name in ("Heading 1", "Heading 2", "Heading 3")]
    for entry in entries:
        title, page = entry.rsplit("\t", 1)
        assert int(page) == all_headings.index(title) + 3
    assert any(entry.startswith(f"{number}.1 Purpose of the project\t") for entry in entries)
    assert 'w:leader="dot"' in paragraphs[toc_at + 1]._p.xml


def test_without_a_renderer_the_contents_have_no_page_numbers():
    assert pr.build_documents(_inputs(pr.default_outline()), render_pdf=lambda content: None).get(
        "proposal_pdf") is None
    document = Document(io.BytesIO(pr.build_documents(_inputs(pr.default_outline()))["proposal"]))
    toc_at = next(i for i, p in enumerate(document.paragraphs) if p.text == "Table of Contents")
    assert "\t" not in document.paragraphs[toc_at + 1].text


def test_page_matching_follows_document_order():
    from api import page_layout

    headings = [("1. Scope", 3), ("Sales", 4), ("2. Plan", 6), ("Sales", 7)]
    assert page_layout.match_pages(["1. Scope", "Sales", "2. Plan", "Sales", "Missing"], headings) == [
        3, 4, 6, 7, None]


def test_remark_verbs_agree_with_the_odoo_documentation():
    def remark(rationale):
        item = approved("r1", "standard", "X")
        item["classification"]["rationale"] = rationale
        return pr._remark(item)

    assert remark("The passages describe vendor bills but do not mention approvals.") == \
        "The Odoo documentation describes vendor bills but does not mention approvals."
    assert remark("The passages only demonstrate fleet costs; they do not cover tyres.") == \
        "The Odoo documentation only demonstrates fleet costs; it does not cover tyres."
    assert remark("The passages do not describe tyres.") == "The Odoo documentation does not describe tyres."
    overridden = approved("r2", "standard", "2FA")
    overridden["classification"]["fit"] = "custom"
    overridden["classification_review"]["note"] = "Odoo has built-in two-factor authentication for users"
    assert pr._remark(overridden) == "Odoo has built-in two-factor authentication for users."


def test_an_exclusion_of_what_a_custom_item_builds_is_noted():
    items = [approved("r1", "partial", "GDPR compliance",
                      gaps=["No explicit GDPR mechanisms for data-subject rights, data erasure, or anonymisation"])]
    written = {"5:assumptions_exclusions": {"text": (
        "### Assumptions\n- The client provides data.\n\n### Exclusions\n"
        "- Any custom GDPR mechanism for data erasure, anonymisation, or data-subject-rights handling is excluded.\n"
        "- Hardware is excluded.\n"
        "- GDPR mechanisms for data erasure and anonymisation beyond those listed in this proposal are excluded."),
        "flags": []}}
    found = pr.excluded_builds(items, written)
    assert [requirement for _, requirement in found] == ["R1"] and found[0][0].startswith("Any custom GDPR")
    notes = "\n".join(pr.review_notes(outline=pr.default_outline(), items=items, requirements=[], summary=None,
                                      written=written, library={}, settings={}, licence=None))
    assert "seems to rule out what R1 builds" in notes


def test_a_note_on_an_approved_row_replaces_the_remark_even_when_the_fit_is_kept():
    item = approved("r1", "standard", "Cost centres")
    item["classification"]["rationale"] = "The controlling overview is provided by accounting reports."
    item["classification_review"]["note"] = "Cost centres are tracked with analytic accounts and analytic plans"
    assert pr._remark(item) == "Cost centres are tracked with analytic accounts and analytic plans."
    changed = approved("r2", "standard", "Vendor master")
    changed["classification"]["fit"] = "needs_review"
    assert pr._remark(changed) == pr.PLACEHOLDER.format("reason for this response")
    pending = {**approved("r3", "standard", "X"), "classification_review": {"status": "pending_review", "note": "x"}}
    assert pr._remark(pending) == pr.TO_CONFIRM_REMARK


def test_apps_set_in_the_review_replace_the_classifier_apps():
    item = approved("r1", "standard", "Quality management, equipment maintenance", apps=["inventory"])
    item["classification_review"]["apps"] = ["quality", "maintenance"]
    assert pr.item_apps(item) == ["quality", "maintenance"]
    assert sorted(m["app"] for m in pr.modules_in_scope([item], None, {})) == ["maintenance", "quality"]
    facts = pr.build_facts([item], [], None, [], "20.0")
    assert facts["odoo_apps"].keys() == {"Quality", "Maintenance"}
    pending = {**item, "classification_review": {"status": "pending_review", "apps": ["quality"]}}
    assert pr.item_apps(pending) == ["inventory"]


def test_facts_say_which_client_problems_standard_odoo_meets():
    problem = {**approved("r1", "configuration", "Track demo equipment issued", apps=["maintenance"]),
               "comparison_kind": "pain_point"}
    facts = pr.build_facts([problem, approved("r2", "standard", "General ledger")], [], None, [], "20.0")
    assert facts["problems_met_by_standard"] == ["Track demo equipment issued (Configuration: Maintenance)"]


def test_a_consultant_note_on_a_partial_row_is_the_whole_remark():
    item = approved("r1", "partial", "Vendor evaluation", gaps=["Missing evidence of scoring"])
    item["classification_review"]["note"] = "A formal scorecard is added as a small extension"
    rows = _matrix_rows(item)
    assert "To build" not in rows and "A formal scorecard is added as a small extension." in rows


def _matrix_rows(item: dict) -> str:
    return _text(pr.build_documents(_inputs(pr.default_outline(), items=[item]))["proposal"])


def test_passage_wording_never_glues_words_to_the_odoo_documentation():
    assert pr.client_wording("No passage explicitly mentions purchase approval timestamps.") == \
        "Nothing in the Odoo documentation explicitly mentions purchase approval timestamps."
    assert pr.client_wording("No passages mention payroll.") == "Nothing in the Odoo documentation mentions payroll."
    assert pr.client_wording("These passages show stock moves.") == "The Odoo documentation shows stock moves."
    assert pr.client_wording("The payroll passages cover it.") == "The Odoo documentation on payroll covers it."
    for text in ("No passage covers it; these passages and the payroll passages do not.",):
        assert "Nothe" not in pr.client_wording(text) and "thesethe" not in pr.client_wording(text)


def test_open_clarifications_list_only_what_is_still_open_after_the_workshops():
    inputs = _inputs(pr.default_outline())
    inputs.summary["workshop_clarifications"] = [
        {"topic": "HR", "question": "Which master?", "answer": "SuccessFactors.", "outcome": "confirmed",
         "assumption": ""}]
    inputs.summary["open_clarifications"] = {"state": "draft", "stale": 0, "rows": [
        {"topic": "Attendance", "question": "Which biometric source feeds BioTime?"}]}
    text = _text(pr.build_documents(inputs)["proposal"])
    assert "11. Open clarifications" in text and pr.CLARIFICATIONS_INTRO in text
    assert "Which biometric source feeds BioTime?" in text and "Which master?" not in text
    assert pr.version_snapshot(inputs)["open_questions"] == 1
    # Nothing left to ask: the annexure (and its contents entry) is left out, unless an RFP chapter asked for it;
    # not drafted yet: a placeholder the review notes explain.
    inputs.summary["open_clarifications"] = {"state": "closed", "stale": 0, "rows": []}
    text = _text(pr.build_documents(inputs)["proposal"])
    assert "Open clarifications" not in text and pr.CLARIFICATIONS_CLOSED not in text
    assert "Which biometric" not in text
    assert pr.version_snapshot(inputs)["open_questions"] == 0
    asked = next(section for section in inputs.outline["sections"] if section["blocks"] == ["clarifications"])
    asked["request_ids"] = ["REQ-120"]
    assert pr.CLARIFICATIONS_CLOSED in _text(pr.build_documents(inputs)["proposal"])
    asked["request_ids"] = []
    inputs.summary["open_clarifications"] = {"state": "not_checked", "stale": 0, "rows": []}
    assert pr.CLARIFICATIONS_NOT_CHECKED in _text(pr.build_documents(inputs)["proposal"])


def test_an_exclusion_of_an_included_service_is_left_out_and_noted():
    text = ("### Assumptions\n- The client provides data.\n### Exclusions\n"
            "- End-user training, UAT support, go-live support, and project management are excluded from the scope "
            "unless explicitly included in the final agreement.\n"
            "- Training beyond the agreed key users is excluded.\n"
            "- No bespoke BI tool is introduced.\n")
    kept, dropped = pr.drop_included_service_exclusions(text)
    assert dropped == ["End-user training, UAT support, go-live support, and project management are excluded from "
                       "the scope unless explicitly included in the final agreement."]
    assert "Training beyond the agreed key users" in kept and "bespoke BI" in kept and "client provides" in kept
    # An assumption about the same services is not an exclusion and stays.
    assert pr.drop_included_service_exclusions("### Assumptions\n- The client joins the UAT.\n")[1] == []


def test_diagram_systems_leave_out_platform_functions_and_merge_repeats():
    outline = pr.company_outline(BLUEPRINT, pr.default_outline())
    request_id = f"{pr.diagram_home(outline)[0]}:integration_systems"
    written = {request_id: {"flags": [], "text": (
        "Tally :: financial and accounting data\n"
        "SAP SuccessFactors :: employee master data\n"
        "SAP Marketing Cloud, SuccessFactors :: business data for transition\n"
        "Payment gateway / Bank portal :: payments\n"
        "Cloud hosting services :: backup, recovery, access administration\n"
        "Encryption services :: data encryption in transit and at rest\n"
        "Odoo :: everything\n")}}
    kept, dropped = pr.integration_systems(outline, written)
    assert kept == [("Tally", "financial and accounting data"), ("SAP SuccessFactors", "employee master data"),
                    ("SAP Marketing Cloud", "business data for transition"), ("Payment gateway", "payments"),
                    ("Bank portal", "payments")]
    assert dropped == ["Cloud hosting services", "Encryption services"]
    notes = pr.review_notes(outline=outline, items=[], requirements=[], summary=None, written=written, library={},
                            settings={}, licence=None)
    assert any("part of the hosting platform" in note and "Encryption services" in note for note in notes)
    # A more specific name that comes later replaces the shorter one, keeping its data when it has none.
    later = {request_id: {"flags": [], "text": "SuccessFactors :: employee codes\nSAP SuccessFactors\n"}}
    assert pr.integration_details(outline, later) == [("SAP SuccessFactors", "employee codes")]
    # A placeholder can stand for two systems: the list is cleaned after the names are restored.
    redacted = {request_id: {"flags": [], "text": "SAP SuccessFactors :: employee codes\n[ORG_17] :: transition\n"}}
    assert pr.integration_names(outline, redacted, {"[ORG_17]": "SAP Marketing Cloud, SuccessFactors"}) == [
        "SAP SuccessFactors", "SAP Marketing Cloud"]
