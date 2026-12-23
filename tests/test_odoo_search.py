"""Offline tests for documentation structure, country detection, fusion and query rewriting."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from api import odoo_catalog, odoo_search, retrieval_eval


BASE = "https://www.odoo.com/documentation/20.0/"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("applications/finance/accounting/get_started.html", ("applications", "finance", "accounting", None)),
        ("applications/finance/accounting.html", ("applications", "finance", "accounting", None)),
        ("applications/sales.html", ("applications", "sales", None, None)),
        ("applications/finance/fiscal_localizations/india.html", ("applications", "finance", "fiscal_localizations", "india")),
        ("applications/finance/fiscal_localizations.html", ("applications", "finance", "fiscal_localizations", None)),
        ("applications/hr/payroll/payroll_localizations/belgium/salary.html", ("applications", "hr", "payroll", "belgium")),
        ("developer/reference/backend/orm.html", ("developer", "reference", None, None)),
        ("administration/upgrade.html", ("administration", "upgrade", None, None)),
        ("", (None, None, None, None)),
    ],
)
def test_classify_doc_url(path, expected):
    location = odoo_catalog.classify_doc_url(BASE + path)
    assert (location.area, location.category, location.app, location.localization) == expected


def test_detect_countries_counts_names_and_adjectives():
    text = "Indian GST applies. Entities in India and one in India again. Belgium is mentioned once."
    found = odoo_catalog.detect_countries(text, ["belgium", "india", "united_kingdom"])
    assert found == ["india"]
    assert odoo_catalog.detect_countries("United  Kingdom and United Kingdom", ["united_kingdom"]) == ["united_kingdom"]


def test_allowed_areas_depend_on_requirement_type():
    assert odoo_search.allowed_areas("functional") == ["applications"]
    assert odoo_search.allowed_areas(None) == ["applications"]
    assert "developer" in odoo_search.allowed_areas("integration")


def test_requirement_query_adds_module_once():
    assert odoo_search.requirement_query({"comparison_text": "Cost Centres", "module": "CONTROLLING"}) == "CONTROLLING: Cost Centres"
    assert odoo_search.requirement_query({"comparison_text": "Payroll processing", "module": "payroll"}) == "Payroll processing"
    assert odoo_search.rewrite_key({"comparison_text": "a"}) != odoo_search.rewrite_key({"comparison_text": "b"})


def test_fuse_rewards_agreement_across_lists():
    scores = odoo_search.fuse([["a", "b", "c"], ["b", "c"], ["b"]], k=60)
    assert max(scores, key=scores.get) == "b"
    assert scores["a"] == pytest.approx(1 / 61)


@pytest.mark.parametrize(
    ("evidence", "reranked", "expected"),
    [
        ([], True, "no_match"),
        ([{"rerank_score": 0.9}], True, "strong_match"),
        ([{"rerank_score": 0.3}], True, "possible_match"),
        ([{"rerank_score": 0.05}], True, "weak_match"),
        ([{"semantic_score": 0.5}], False, "possible_match"),
        ([{"semantic_score": 0.1}], False, "weak_match"),
    ],
)
def test_evidence_status(evidence, reranked, expected):
    assert odoo_search.evidence_status(evidence, reranked) == expected


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, *, messages, **_kwargs):
        self.calls.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.responses.pop(0))))])


def test_rewrite_queries_keeps_only_catalog_apps(monkeypatch):
    monkeypatch.setattr(odoo_search, "REWRITE_BATCH", 2)
    catalog = [{"app": "purchase", "name": "Purchase", "category": "inventory_and_mrp"},
               {"app": "accounting", "name": "Accounting", "category": "finance"}]
    items = [{"id": "x1", "comparison_text": "Info Records"},
             {"id": "x2", "comparison_text": "Cost Centres"},
             {"id": "x3", "comparison_text": "Payroll"}]
    completions = FakeCompletions([
        {"items": [
            {"id": "0", "queries": ["vendor pricelist  per product", "", "a", "b", "c"], "apps": ["purchase", "made_up", "purchase"]},
            {"id": "1", "queries": ["analytic accounts"], "apps": ["accounting"]},
            {"id": "7", "queries": ["out of range"], "apps": []},
        ]},
        {"items": [{"id": "0", "queries": ["payslips"], "apps": ["payroll"]}]},
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    result = odoo_search.rewrite_queries(items, catalog, api_key="k", model="m", client=client, delay=0)

    assert result["x1"] == {"queries": ["vendor pricelist per product", "a", "b"], "apps": ["purchase"]}
    assert result["x2"]["apps"] == ["accounting"]
    assert result["x3"] == {"queries": ["payslips"], "apps": []}
    assert len(completions.calls) == 2
    # Internal IDs are not sent; positional IDs are.
    assert "x1" not in completions.calls[0][1]["content"]


def test_eval_labels_and_scoring():
    items = [
        {"id": "A", "odoo_evidence": [{"app": "inventory"}, {"app": "purchase"}]},
        {"id": "B", "odoo_evidence": [{"app": None, "doc_area": "developer", "app_category": "reference"}]},
        {"id": "C", "odoo_evidence": [{"app": "fiscal_localizations", "localization": "india"}]},
        {"id": "D", "odoo_evidence": []},
    ]
    expected = {"A": {"purchase"}, "B": {"developer"}, "C": {"india"}, "D": {"crm"}}
    metrics = retrieval_eval.score(items, expected)
    assert metrics["ranks"] == [2, 1, 1, None]
    assert metrics["hit@1"] == 0.5 and metrics["hit@5"] == 0.75


def test_diverse_top_caps_passages_per_page():
    page_of = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "c1": "C"}
    assert odoo_search.diverse_top(["a1", "a2", "a3", "b1", "c1"], page_of, 4, 2) == ["a1", "a2", "b1", "c1"]
    assert odoo_search.diverse_top(["a1", "a2", "a3"], page_of, 5, 1) == ["a1"]
