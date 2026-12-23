"""Offline tests for grounded classification: quote checks, downgrades and batching."""

from __future__ import annotations

import json
from types import SimpleNamespace

from api import odoo_classify as oc


PASSAGE = (
    "<h2> Blanket orders\n<p> Blanket orders are long-term purchase agreements between a company and a vendor.\n"
    "<p> To create blanket orders, enable the Purchase Agreements feature from the Purchase app settings."
)
ITEM = {
    "id": "r1",
    "comparison_text": "Outline Agreement",
    "module": "MATERIALS MANAGEMENT",
    "comparison_kind": "requirement",
    "odoo_evidence": [
        {"chunk_id": "c1", "title": "Blanket orders", "app": "purchase", "source_url": "https://x/blanket", "excerpt": PASSAGE},
        {"chunk_id": "c2", "title": "Other", "app": "inventory", "source_url": "https://x/other", "excerpt": "Unrelated."},
    ],
}
APPS = {"purchase", "inventory", "accounting"}


def verdict(**fields):
    base = {"id": "0", "fit": "configuration", "apps": ["purchase"], "rationale": "r", "confidence": 0.8}
    return oc._Verdict.model_validate({**base, **fields})


def test_quote_matching_ignores_markup_and_allows_marked_omissions():
    assert oc.quote_in_passage("Blanket orders are long-term purchase agreements between a company", PASSAGE)
    # Spans a <p> tag boundary.
    assert oc.quote_in_passage("and a vendor. To create blanket orders, enable", PASSAGE)
    assert oc.quote_in_passage("Blanket orders are long-term ... enable the Purchase Agreements feature", PASSAGE)
    # Pieces out of order, reworded, or too short are rejected.
    assert not oc.quote_in_passage("enable the Purchase Agreements feature ... Blanket orders are long-term", PASSAGE)
    assert not oc.quote_in_passage("Blanket orders are long-term sales agreements", PASSAGE)
    assert not oc.quote_in_passage("Blanket orders", PASSAGE)


def test_verified_citation_keeps_covered_verdict():
    result = oc.verify_verdict(
        verdict(citations=[{"passage": 1, "quote": "enable the Purchase Agreements feature from the Purchase app"}]),
        ITEM, APPS,
    )
    assert result["fit"] == "configuration" and result["flags"] == []
    assert result["citations"][0]["chunk_id"] == "c1"
    assert result["citations"][0]["source_url"] == "https://x/blanket"


def test_unverifiable_covered_verdict_is_downgraded():
    result = oc.verify_verdict(
        verdict(fit="standard", citations=[{"passage": 1, "quote": "Odoo fully supports outline agreements out of the box"},
                                           {"passage": 9, "quote": "nonexistent passage quote here"}],
                edition="enterprise"),
        ITEM, APPS,
    )
    assert result["fit"] == "needs_review" and result["model_fit"] == "standard"
    assert result["edition"] == "unknown"
    assert any("not found word for word" in flag for flag in result["flags"])
    assert any("does not exist" in flag for flag in result["flags"])


def test_custom_needs_no_citation_and_unknown_fit_is_flagged():
    assert oc.verify_verdict(verdict(fit="custom", citations=[]), ITEM, APPS)["fit"] == "custom"
    result = oc.verify_verdict(verdict(fit="Out of the box"), ITEM, APPS)
    assert result["fit"] == "needs_review" and result["flags"]


def test_apps_limited_to_catalog_or_evidence_and_confidence_clamped():
    result = oc.verify_verdict(verdict(fit="custom", apps=["purchase", "made_up", "inventory"], confidence=3), ITEM, APPS)
    assert result["apps"] == ["purchase", "inventory"]
    assert result["confidence"] == 1.0


def test_classification_key_tracks_wording_and_evidence():
    key = oc.classification_key(ITEM)
    assert key == oc.classification_key(dict(ITEM))
    assert key != oc.classification_key({**ITEM, "comparison_text": "Blanket order"})
    assert key != oc.classification_key({**ITEM, "odoo_evidence": ITEM["odoo_evidence"][:1]})


def test_pack_batches_respects_token_budget(monkeypatch):
    monkeypatch.setattr(oc, "MAX_REQUEST_TOKENS", 2000)
    items = [dict(ITEM, id=str(n)) for n in range(6)]
    batches = oc.pack_batches(items, system_tokens=500)
    assert sum(len(batch) for batch in batches) == 6
    assert len(batches) > 1
    # A single oversized item still gets its own batch rather than being dropped.
    monkeypatch.setattr(oc, "MAX_REQUEST_TOKENS", 10)
    assert [len(batch) for batch in oc.pack_batches(items[:2], system_tokens=500)] == [1, 1]


def test_classify_items_with_fake_client():
    response = {"items": [
        # Numeric id must be accepted.
        {"id": 0, "fit": "configuration", "apps": ["purchase"],
         "citations": [{"passage": "1", "quote": "To create blanket orders, enable the Purchase Agreements feature"}],
         "rationale": "Blanket orders.", "assumptions": [], "gaps": [], "edition": "unknown", "confidence": "0.9"},
    ]}
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    second = dict(ITEM, id="r2", comparison_text="Something else")
    batches_seen = []
    results = oc.classify_items([ITEM, second], api_key="k", model="m", version="20.0", valid_apps=APPS,
                                client=client, throttle=False, on_batch=batches_seen.append)
    (_, first), (_, missing) = results
    assert first["fit"] == "configuration" and first["key"] == oc.classification_key(ITEM)
    assert missing["fit"] == "needs_review" and "no verdict" in missing["flags"][0]
    assert len(calls) == 1 and batches_seen
    prompt = calls[0]["messages"][1]["content"]
    assert "<p>" not in prompt and "[passage 1] app: purchase" in prompt


def test_broken_model_json_splits_the_batch_instead_of_failing_the_job():
    import httpx
    from openai import BadRequestError

    def groq_json_error():
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
        return BadRequestError("Failed to generate JSON", response=response,
                               body={"code": "json_validate_failed", "message": "Failed to generate JSON"})

    calls = []

    def create(**kwargs):
        content = kwargs["messages"][1]["content"]
        calls.append(content.count("### Requirement"))
        if "POISON" in content:
            raise groq_json_error()
        verdicts = [{"id": str(i), "fit": "custom", "rationale": "No feature."}
                    for i in range(content.count("### Requirement"))]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"items": verdicts})))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    items = [dict(ITEM, id=f"r{i}", comparison_text=f"Requirement text {i}") for i in range(4)]
    items[2]["comparison_text"] = "POISON requirement"
    results = oc.classify_items(items, api_key="x", model="m", version="20.0", valid_apps=set(),
                                client=client, throttle=False)
    by_id = {item["id"]: verdict for item, verdict in results}
    assert len(results) == 4
    assert by_id["r0"]["fit"] == "custom" and by_id["r3"]["fit"] == "custom"
    assert by_id["r2"]["fit"] == "needs_review" and by_id["r2"]["flags"] == [oc.FAILED_TWICE]
    assert calls.count(1) >= 2  # the poisoned item alone was tried twice


def test_other_bad_requests_still_fail_loudly():
    import httpx
    import pytest
    from openai import BadRequestError

    def create(**kwargs):
        response = httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com"))
        raise BadRequestError("context too long", response=response, body={"code": "context_length_exceeded"})

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(BadRequestError):
        oc.classify_items([ITEM], api_key="x", model="m", version="20.0", valid_apps=set(), client=client,
                          throttle=False)


def test_daily_limit_moves_to_the_next_model_and_minute_limits_do_not():
    import httpx
    import pytest
    from openai import RateLimitError
    from api import llm

    def limit_error(kind: str):
        response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
        return RateLimitError(
            f"Rate limit reached for model `big` on {kind}: Limit 200000, Used 199999. Please try again in 4m21.36s.",
            response=response, body=None)

    used = []

    def create(**kwargs):
        used.append(kwargs["model"])
        if kwargs["model"] == "big":
            raise limit_error("tokens per day (TPD)")
        return SimpleNamespace(model=kwargs["model"], choices=[])

    llm._exhausted_until.clear()
    client = llm.GroqClient("x", fallbacks=["small"], client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert client.chat.completions.create(model="big", messages=[]).model == "small"
    assert client.chat.completions.create(model="big", messages=[]).model == "small"
    assert used == ["big", "small", "small"]  # the exhausted model is skipped until it recovers
    assert 255 < llm.exhausted_models()["big"] - __import__("time").time() <= 262

    def per_minute(**kwargs):
        raise limit_error("tokens per minute (TPM)")

    llm._exhausted_until.clear()
    client = llm.GroqClient("x", fallbacks=["small"], client=SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=per_minute))))
    with pytest.raises(RateLimitError):
        client.chat.completions.create(model="big", messages=[])
    assert llm.retry_after_seconds(limit_error("x").__class__("try again in 1h2m3s", response=httpx.Response(
        429, request=httpx.Request("POST", "https://x")), body=None)) == 3723
