"""Structure of the Odoo documentation, derived from page URLs rather than hand-written lists.

The documentation tree is laid out as <area>/<category>/<app>/... (for example
applications/finance/accounting/...), and localisation pages sit under a
"*_localizations/<country>" segment. Everything here is read from the indexed pages,
so it follows whatever documentation version was crawled.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

from api import storage


@dataclass(frozen=True)
class DocLocation:
    area: str | None
    category: str | None
    app: str | None
    localization: str | None


def classify_doc_url(url: str) -> DocLocation:
    """Place a documentation URL in the area/category/app tree, plus any localisation country."""
    parts = [part for part in urlparse(url).path.split("/") if part]
    # Drop the "documentation/<version>" prefix when present.
    if len(parts) >= 2 and parts[0] == "documentation":
        parts = parts[2:]
    parts = [re.sub(r"\.html?$", "", part) for part in parts]
    if not parts:
        return DocLocation(None, None, None, None)

    area = parts[0]
    category = parts[1] if len(parts) >= 2 else None
    # An app exists only under applications/<category>/<app>; category landing pages have none.
    app = parts[2] if area == "applications" and len(parts) >= 3 else None
    localization = None
    for index, part in enumerate(parts[:-1]):
        if part.endswith("_localizations"):
            localization = parts[index + 1]
            break
    return DocLocation(area, category, app, localization)


def ensure_page_metadata() -> int:
    """Add and fill area/category/app/localisation columns on indexed pages. Idempotent."""
    with storage.connect() as connection:
        exists = connection.execute("SELECT to_regclass('public.odoo_doc_pages') AS name").fetchone()["name"]
        if not exists:
            return 0
        connection.execute(
            """ALTER TABLE odoo_doc_pages
               ADD COLUMN IF NOT EXISTS doc_area TEXT,
               ADD COLUMN IF NOT EXISTS app_category TEXT,
               ADD COLUMN IF NOT EXISTS localization TEXT"""
        )
        rows = connection.execute(
            "SELECT page_id, source_url, application, doc_area, app_category, localization FROM odoo_doc_pages"
        ).fetchall()
        updated = 0
        for row in rows:
            location = classify_doc_url(row["source_url"])
            current = (row["doc_area"], row["app_category"], row["application"], row["localization"])
            wanted = (location.area, location.category, location.app, location.localization)
            if current != wanted:
                connection.execute(
                    """UPDATE odoo_doc_pages SET doc_area = %s, app_category = %s, application = %s,
                       localization = %s WHERE page_id = %s""",
                    (*wanted, row["page_id"]),
                )
                updated += 1
        connection.execute("CREATE INDEX IF NOT EXISTS idx_odoo_pages_area ON odoo_doc_pages (doc_area)")
    return updated


def _display_name(slug: str) -> str:
    return slug.replace("_", " ").title()


def app_catalog() -> list[dict[str, object]]:
    """Apps present in the indexed documentation, with page counts and landing pages."""
    with storage.connect() as connection:
        rows = connection.execute(
            """SELECT application AS app, app_category AS category, count(*) AS page_count,
                      min(source_url) FILTER (
                          WHERE source_url ~ ('/' || app_category || '/' || application || '\\.html$')
                      ) AS landing_url,
                      min(title) FILTER (
                          WHERE source_url ~ ('/' || app_category || '/' || application || '\\.html$')
                      ) AS landing_title
               FROM odoo_doc_pages
               WHERE doc_area = 'applications' AND application IS NOT NULL AND localization IS NULL
               GROUP BY application, app_category
               ORDER BY app_category, application"""
        ).fetchall()
    return [
        {
            "app": row["app"],
            "category": row["category"],
            "name": row["landing_title"] or _display_name(row["app"]),
            "page_count": row["page_count"],
            "url": row["landing_url"],
        }
        for row in rows
    ]


def app_topics(apps: list[str], limit: int = 30) -> dict[str, list[str]]:
    """Titles of each app's documentation pages: what the app covers, to ground feature lists."""
    if not apps:
        return {}
    with storage.connect() as connection:
        rows = connection.execute(
            """SELECT application AS app, title FROM odoo_doc_pages
               WHERE application = ANY(%s) AND localization IS NULL
               ORDER BY application, source_url""",
            (list(apps),),
        ).fetchall()
    topics: dict[str, list[str]] = {}
    for row in rows:
        titles = topics.setdefault(row["app"], [])
        title = " ".join(str(row["title"] or "").split())
        if title and title not in titles and len(titles) < limit:
            titles.append(title)
    return topics


def available_localizations() -> list[str]:
    """Countries that have localisation pages in the indexed documentation."""
    with storage.connect() as connection:
        rows = connection.execute(
            "SELECT DISTINCT localization FROM odoo_doc_pages WHERE localization IS NOT NULL ORDER BY 1"
        ).fetchall()
    return [row["localization"] for row in rows]


def detect_countries(text: str, localizations: list[str], *, min_mentions: int = 2) -> list[str]:
    """Localisation countries the RFP mentions, most mentioned first.

    Matches the country's name and words that start with it ("India", "Indian").
    """
    counts: dict[str, int] = {}
    for slug in localizations:
        name = r"\s+".join(re.escape(word) for word in slug.split("_"))
        mentions = len(re.findall(rf"(?i)\b{name}\w*", text))
        if mentions >= min_mentions:
            counts[slug] = mentions
    return sorted(counts, key=lambda slug: (-counts[slug], slug))


def docs_version() -> str:
    """The documentation version most indexed pages belong to (for example "20.0")."""
    with storage.connect() as connection:
        row = connection.execute(
            "SELECT version FROM odoo_doc_pages GROUP BY version ORDER BY count(*) DESC LIMIT 1"
        ).fetchone()
    return str(row["version"]) if row else ""
