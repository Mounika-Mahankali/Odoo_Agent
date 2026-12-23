"""Resumable, polite, no-LLM crawler for the Odoo 20.0 documentation."""
from __future__ import annotations

import json
import os
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from bs4 import BeautifulSoup

from api.odoo_catalog import classify_doc_url
from api.text_cleanup import repair_text

BASE = "https://www.odoo.com/documentation/20.0/"
HOST = "www.odoo.com"
UA = "OdooAgentKnowledgeCrawler/1.0"
OUTPUT = Path(os.environ.get("ODOO_KB_DIR", "/data/knowledge_base")) / "odoo-20.0-pages.jsonl"
DELAY = float(os.environ.get("ODOO_CRAWL_DELAY", "1.0"))
MAX_PAGES = int(os.environ.get("ODOO_CRAWL_MAX_PAGES", "20000"))


def fetch(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xml,*/*"})
    with urlopen(req, timeout=30) as response:
        return response.read()


def fetch_html(url: str) -> str:
    request = Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                content_type = response.headers.get_content_type()
                if content_type != "text/html":
                    raise ValueError(f"Skipped non-HTML response ({content_type})")
                body = response.read()
                # The documentation is UTF-8; trusting a wrong header charset garbles dashes and quotes.
                try:
                    return body.decode("utf-8")
                except UnicodeDecodeError:
                    charset = response.headers.get_content_charset() or "utf-8"
                    return repair_text(body.decode(charset, errors="replace"))
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            time.sleep(DELAY * (attempt + 2))
        except (URLError, TimeoutError, IncompleteRead):
            if attempt == 2: raise
            time.sleep(DELAY * (attempt + 2))


def is_doc_url(url: str, robots: RobotFileParser) -> bool:
    p = urlparse(url)
    path = p.path.lower()
    document_route = path.endswith("/") or not Path(path).suffix or Path(path).suffix == ".html"
    return (p.scheme == "https" and p.netloc == HOST and path.startswith("/documentation/20.0/")
            and "/_downloads/" not in path and document_route and robots.can_fetch(UA, url))


def sitemap_urls(robots: RobotFileParser) -> list[str]:
    found: list[str] = []
    pending = list(robots.site_maps() or ["https://www.odoo.com/sitemap.xml"])
    seen_maps: set[str] = set()
    while pending and len(seen_maps) < 100:
        sm = pending.pop(0)
        if sm in seen_maps: continue
        seen_maps.add(sm)
        try:
            root = ET.fromstring(fetch(sm))
            for node in root.iter():
                if not node.tag.endswith("loc") or not node.text: continue
                loc = node.text.strip()
                if loc.endswith(".xml") and urlparse(loc).netloc == HOST: pending.append(loc)
                elif is_doc_url(loc, robots): found.append(urldefrag(loc)[0])
        except Exception as error:
            print(f"Sitemap unavailable ({type(error).__name__}): {sm}")
    return list(dict.fromkeys(found))


def extract_page(url: str, html: str) -> tuple[dict, list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    main = soup.select_one("main") or soup.select_one("article") or soup.select_one(".document") or soup.body or soup
    for node in main.select(
        "script,style,nav,footer,header,.toc,.toctree-wrapper,[class*='toctree'],"
        ".breadcrumb,.related,.sphinxsidebar,.wy-nav-side,.o_not_editable"
    ):
        node.decompose()
    parts: list[str] = []
    for node in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "table", "pre", "blockquote"]):
        if node.name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [" ".join(c.stripped_strings) for c in tr.find_all(["th", "td"], recursive=False)]
                if cells: rows.append(" | ".join(cells))
            if rows: parts.append("<table>\n" + "\n".join(rows) + "\n</table>")
        elif not node.find_parent("table") and not (node.name == "p" and node.find_parent("li")):
            if node.name == "li" and node.find("li"):
                continue
            text = " ".join(node.stripped_strings)
            if text: parts.append(f"<{node.name}> {text}")
    links = [urljoin(url, a["href"]) for a in main.select("a[href]")]
    path = [p for p in urlparse(url).path.split("/") if p]
    # Remove structural URL prefixes while preserving the discovered hierarchy.
    section_path = path[3:-1] if len(path) > 3 and path[2] in {"applications", "developer"} else (path[2:-1] if len(path) > 2 else [])
    # The app is the segment after the category (applications/<category>/<app>/...).
    location = classify_doc_url(url)
    record = {"title": title, "application": location.app, "doc_area": location.area,
              "app_category": location.category, "localization": location.localization,
              "version": "20.0", "section_path": section_path, "content": "\n\n".join(parts),
              "source_url": url, "crawl_status": "ok"}
    return record, links


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    robots = RobotFileParser()
    robots.set_url("https://www.odoo.com/robots.txt")
    robots.read()
    # Always seed the homepage: sitemap access may fail transiently, and the
    # homepage is the durable route into the discovered documentation graph.
    queue = deque([BASE, *sitemap_urls(robots)])
    done: set[str] = set()
    saved: dict[str, dict] = {}
    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as previous:
            for line in previous:
                try:
                    row = json.loads(line)
                    if row.get("crawl_status") == "ok":
                        done.add(row["source_url"])
                        saved[row["source_url"]] = row
                        queue.extend(row.get("outgoing_links", []))
                except (ValueError, KeyError): pass
        # A prior interrupted run may have appended an updated record for a
        # sample URL. Compact the archive by URL, keeping the latest version.
        compacted = OUTPUT.with_suffix(".dedupe.tmp")
        with compacted.open("w", encoding="utf-8") as clean:
            for row in saved.values():
                clean.write(json.dumps(row, ensure_ascii=False) + "\n")
        compacted.replace(OUTPUT)
    mode = "a" if OUTPUT.exists() else "w"
    visited = 0
    with OUTPUT.open(mode, encoding="utf-8") as out:
        while queue and len(done) < MAX_PAGES:
            url = urldefrag(queue.popleft())[0]
            if not is_doc_url(url, robots): continue
            if url in done and saved.get(url, {}).get("outgoing_links"):
                continue
            try:
                time.sleep(DELAY)
                record, links = extract_page(url, fetch_html(url))
                record["outgoing_links"] = [urldefrag(link)[0] for link in links if is_doc_url(urldefrag(link)[0], robots)]
                if record["title"] or record["content"]:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    done.add(url)
                    saved[url] = record
                    visited += 1
                for link in record["outgoing_links"]:
                    link = urldefrag(link)[0]
                    if link not in saved or not saved[link].get("outgoing_links"):
                        queue.append(link)
            except Exception as error:
                # Failures stay retryable on the next run and never replace successful records.
                print(f"Page failed ({type(error).__name__}): {url}")
                with (OUTPUT.parent / "odoo-20.0-crawl-failures.jsonl").open("a", encoding="utf-8") as failures:
                    failures.write(json.dumps({"source_url": url, "error_type": type(error).__name__}, ensure_ascii=False) + "\n")
    print(f"Added {visited} pages; {len(done)} successful pages total: {OUTPUT}")


if __name__ == "__main__":
    main()
