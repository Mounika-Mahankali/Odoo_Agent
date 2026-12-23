"""Measure how often Odoo documentation search returns the right app for labelled requirements.

Usage (inside the API container, with the project mounted):
    python -m api.retrieval_eval evals/odoo_retrieval_eval.jsonl --variants baseline,full --countries india

Each line of the eval file is {"id", "text", "module", "type", "expected": [app or area slugs]}.
An evidence passage counts as correct when its app, its localisation country, or (for pages
outside any app) its documentation category or area is in "expected".

Variants:
    baseline  original wording only, no filters, no rewriting, no reranking
    filters   + documentation-area and localisation filters
    rewrite   + LLM query rewriting and app suggestions
    rerank    filters + reranking, without rewriting
    full      filters + rewriting + reranking against the requirement plus its rewrite
    full_original  as full, but reranking against the requirement wording alone
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from api import odoo_catalog, odoo_search


VARIANTS = {
    "baseline": dict(rewrite=False, rerank=False, filter_areas=False, localize=False),
    "filters": dict(rewrite=False, rerank=False, filter_areas=True, localize=True),
    "rewrite": dict(rewrite=True, rerank=False, filter_areas=True, localize=True),
    "rerank": dict(rewrite=False, rerank=True, filter_areas=True, localize=True),
    "full": dict(rewrite=True, rerank=True, filter_areas=True, localize=True),
    "full_original": dict(rewrite=True, rerank=True, filter_areas=True, localize=True, rerank_query="original"),
}


def evidence_labels(evidence: dict) -> set[str]:
    labels = {evidence.get("app"), evidence.get("localization")}
    if not evidence.get("app"):
        labels |= {evidence.get("app_category"), evidence.get("doc_area")}
    return {label for label in labels if label}


def score(items: list[dict], expected: dict[str, set[str]]) -> dict[str, object]:
    ranks = []
    for item in items:
        rank = next(
            (position for position, evidence in enumerate(item["odoo_evidence"], start=1)
             if evidence_labels(evidence) & expected[item["id"]]),
            None,
        )
        ranks.append(rank)
    count = len(ranks) or 1
    return {
        "hit@1": sum(rank == 1 for rank in ranks) / count,
        "hit@3": sum(rank is not None and rank <= 3 for rank in ranks) / count,
        "hit@5": sum(rank is not None for rank in ranks) / count,
        "mrr": sum(1 / rank for rank in ranks if rank) / count,
        "ranks": ranks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("eval_file", type=Path)
    parser.add_argument("--variants", default="baseline,filters,rewrite,full")
    parser.add_argument("--countries", default="", help="Comma-separated localisation countries, e.g. india")
    parser.add_argument("--details", action="store_true", help="Print the top evidence for every item")
    parser.add_argument("--limit", type=int, default=0, help="Only evaluate the first N items")
    parser.add_argument("--rewrite-cache", type=Path, help="JSON file to reuse query rewrites across runs")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    items = [
        {"id": row["id"], "comparison_text": row["text"], "module": row.get("module"),
         "requirement_type": row.get("type")}
        for row in rows
    ]
    expected = {row["id"]: set(row["expected"]) for row in rows}
    countries = [country.strip() for country in args.countries.split(",") if country.strip()]
    variants = [name.strip() for name in args.variants.split(",") if name.strip()]

    odoo_catalog.ensure_page_metadata()
    rewrites: dict[str, dict] = {}
    if args.rewrite_cache and args.rewrite_cache.is_file():
        rewrites = json.loads(args.rewrite_cache.read_text(encoding="utf-8"))
    missing = [item for item in items if item["id"] not in rewrites]
    if missing and any(VARIANTS[name]["rewrite"] for name in variants):
        rewrites.update(odoo_search.rewrite_queries(
            missing, odoo_catalog.app_catalog(),
            api_key=os.environ["GROQ_API_KEY"], model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        ))
        if args.rewrite_cache:
            args.rewrite_cache.write_text(json.dumps(rewrites, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Query rewrites available for {sum(item['id'] in rewrites for item in items)}/{len(items)} items.")

    summary = {}
    for name in variants:
        config = VARIANTS[name]
        options = odoo_search.SearchOptions(
            rewrite=config["rewrite"], rerank=config["rerank"], filter_areas=config["filter_areas"],
            countries=countries if config["localize"] else None,
            rerank_query=config.get("rerank_query", "expanded"),
        )
        results = odoo_search.search_items(items, options, rewrites=rewrites)
        metrics = score(results, expected)
        summary[name] = metrics
        print(f"\n=== {name}: hit@1 {metrics['hit@1']:.2f}  hit@3 {metrics['hit@3']:.2f}  "
              f"hit@5 {metrics['hit@5']:.2f}  MRR {metrics['mrr']:.2f}")
        top_scores = {True: [], False: []}
        for item, rank in zip(results, metrics["ranks"]):
            top = item["odoo_evidence"][0] if item["odoo_evidence"] else {}
            if top.get("rerank_score") is not None:
                top_scores[rank == 1].append(top["rerank_score"])
            if args.details or rank != 1:
                labels = ",".join(sorted(evidence_labels(top))) or "-"
                print(f"  {item['id']} rank={rank} top={labels:<28} {item['comparison_status']:<15} "
                      f"{(top.get('title') or '')[:45]!r}  <- {item['comparison_text'][:60]!r}")
                if config["rewrite"] and args.details:
                    print(f"      queries={item['search_queries'][1:]} apps={item['candidate_apps']}")
        for hit, values in top_scores.items():
            if values:
                print(f"  top rerank score when top-1 is {'right' if hit else 'wrong'}: "
                      f"median {statistics.median(values):.2f}, min {min(values):.2f}, max {max(values):.2f}")

    print("\nSummary")
    for name, metrics in summary.items():
        print(f"  {name:<9} hit@1 {metrics['hit@1']:.2f}  hit@3 {metrics['hit@3']:.2f}  "
              f"hit@5 {metrics['hit@5']:.2f}  MRR {metrics['mrr']:.2f}")


if __name__ == "__main__":
    main()
