"""Diagrams drawn from each project's own data (no stock images), as PNG bytes for the proposal.

- architecture(): users -> Odoo (edition, hosting) with the modules in scope grouped by business area,
  the project's custom modules, the external systems it integrates with, and the database.
- module_overview(): a module in the centre with its key features around it.
Drawn with PyMuPDF on a PDF page and rendered to PNG, so no extra dependency is needed.
"""

from __future__ import annotations

import math
from typing import Sequence

import pymupdf

WIDTH = 900
INK = (0.18, 0.18, 0.22)
WHITE = (1, 1, 1)
BRAND = (0.443, 0.294, 0.404)        # Odoo purple
BRAND_LIGHT = (0.95, 0.92, 0.94)
ACCENT = (0.16, 0.42, 0.66)
ACCENT_LIGHT = (0.89, 0.94, 0.99)
GREEN = (0.20, 0.52, 0.36)
GREEN_LIGHT = (0.90, 0.96, 0.92)
ORANGE = (0.80, 0.45, 0.12)
ORANGE_LIGHT = (0.99, 0.94, 0.88)
GREY = (0.45, 0.45, 0.50)
GREY_LIGHT = (0.95, 0.95, 0.96)

def _font(bold: bool) -> str:
    return "hebo" if bold else "helv"


_PUNCTUATION = str.maketrans({"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
                              "\u201d": '"', "\u2022": "\u00b7", "\u2026": "...", "\u00a0": " ",
                              # Non-breaking and other hyphens the model writes ("Real\u2011time"), narrow spaces.
                              "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2212": "-", "\u202f": " ",
                              "\u2007": " "})


def clean(text: str) -> str:
    """The built-in PDF font covers Latin-1: common typographic characters become their plain equivalents and
    anything else outside Latin-1 is dropped instead of printing as "?"."""
    import unicodedata

    text = unicodedata.normalize("NFKC", str(text).translate(_PUNCTUATION)).translate(_PUNCTUATION)
    return "".join(ch for ch in text if ord(ch) < 256 or ch == "\n")


def custom_label(custom_count: int, integration_count: int = 0) -> str:
    parts = []
    if custom_count:
        parts.append(f"{custom_count} custom development{'s' if custom_count != 1 else ''}")
    if integration_count:
        parts.append(f"{integration_count} integration{'s' if integration_count != 1 else ''}")
    return " and ".join(parts)


def text_height(text: str, width: float, size: float, bold: bool = False) -> float:
    """Height the text needs when wrapped into `width` (measured on a scratch page)."""
    text = clean(text)
    page = pymupdf.open().new_page(width=WIDTH, height=2000)
    left = page.insert_textbox(pymupdf.Rect(0, 0, width, 1900), text, fontsize=size, fontname=_font(bold), align=1)
    return 1900 - left if left >= 0 else 1900


def _text(page, rect: pymupdf.Rect, text: str, size: float = 11, bold: bool = False, color=INK) -> None:
    """Centred text, shrunk until it fits the box, vertically centred."""
    text = clean(text)
    while size > 6 and text_height(text, rect.width, size, bold) > rect.height:
        size -= 0.5
    used = min(text_height(text, rect.width, size, bold), rect.height)
    top = rect.y0 + (rect.height - used) / 2
    page.insert_textbox(pymupdf.Rect(rect.x0, top, rect.x1, rect.y1 + size), text, fontsize=size,
                        fontname=_font(bold), color=color, align=1)


def _box(page, rect: pymupdf.Rect, fill, border, radius: float = 0.1, width: float = 1.2) -> None:
    page.draw_rect(rect, color=border, fill=fill, width=width, radius=radius)


def _arrow(page, start: pymupdf.Point, end: pymupdf.Point, color=GREY, both: bool = False) -> None:
    page.draw_line(start, end, color=color, width=1.6)
    for tip, tail in ((end, start), (start, end)) if both else ((end, start),):
        length = math.hypot(tip.x - tail.x, tip.y - tail.y) or 1
        ux, uy = (tip.x - tail.x) / length, (tip.y - tail.y) / length
        base = pymupdf.Point(tip.x - ux * 10, tip.y - uy * 10)
        side = pymupdf.Point(-uy * 5, ux * 5)
        page.draw_polyline([tip, base + side, base - side], color=color, fill=color, closePath=True)


def _png(page) -> bytes:
    return page.get_pixmap(dpi=160).tobytes("png")


def architecture(*, groups: Sequence[tuple[str, Sequence[str]]], hosting: str, edition: str,
                 custom_count: int = 0, integrations: Sequence[str] = (), integration_count: int = 0) -> bytes:
    """Solution architecture of this project. `groups` are (business area, module names)."""
    margin, gap = 20, 14
    systems = [name for name in dict.fromkeys(integrations) if name][:8]
    side = 200 if systems else 0
    main_w = WIDTH - 2 * margin - (side + 60 if systems else 0)
    inner_w = main_w - 2 * gap
    columns = max(1, min(4, len(groups)))
    box_w = (inner_w - (columns - 1) * gap) / columns

    def group_height(modules: Sequence[str]) -> float:
        body = "\n".join(modules)
        return 34 + text_height(body, box_w - 12, 10) + 12

    rows = [groups[index:index + columns] for index in range(0, len(groups), columns)] or [[]]
    row_heights = [max((group_height(modules) for _area, modules in row), default=40) for row in rows]
    users_h, header_h, custom_h, db_h, link = 54, 40, 46, 54, 44
    container_h = header_h + sum(row_heights) + gap * (len(rows) - 1) + (custom_h + gap if custom_count or integration_count else 0) + gap
    systems_h = 30 + len(systems) * 46
    container_top = margin + users_h + link
    height = max(container_top + container_h + link + db_h, container_top + systems_h) + margin

    document = pymupdf.open()
    page = document.new_page(width=WIDTH, height=height)
    centre = margin + main_w / 2

    users = pymupdf.Rect(centre - main_w * 0.32, margin, centre + main_w * 0.32, margin + users_h)
    _box(page, users, ACCENT_LIGHT, ACCENT)
    _text(page, users + (8, 4, -8, -4), "Users\nWeb browser  \u00b7  Mobile app  \u00b7  Portal", 11, True, ACCENT)
    _arrow(page, pymupdf.Point(centre, users.y1), pymupdf.Point(centre, container_top), ACCENT, both=True)

    container = pymupdf.Rect(margin, container_top, margin + main_w, container_top + container_h)
    _box(page, container, BRAND_LIGHT, BRAND, radius=0.04, width=1.6)
    header = pymupdf.Rect(container.x0, container.y0, container.x1, container.y0 + header_h)
    _box(page, header, BRAND, BRAND, radius=0.25)
    _text(page, header + (10, 3, -10, -3), f"{edition}  \u00b7  {hosting}", 13, True, WHITE)

    y = header.y1 + gap
    for row, row_h in zip(rows, row_heights):
        for position, (area, modules) in enumerate(row):
            x = container.x0 + gap + position * (box_w + gap)
            box = pymupdf.Rect(x, y, x + box_w, y + row_h)
            _box(page, box, WHITE, BRAND, radius=0.08)
            _text(page, pymupdf.Rect(box.x0 + 6, box.y0 + 4, box.x1 - 6, box.y0 + 30), area, 11, True, BRAND)
            page.draw_line(pymupdf.Point(box.x0 + 8, box.y0 + 30), pymupdf.Point(box.x1 - 8, box.y0 + 30),
                           color=BRAND_LIGHT, width=1)
            _text(page, pymupdf.Rect(box.x0 + 6, box.y0 + 34, box.x1 - 6, box.y1 - 6), "\n".join(modules), 10)
        y += row_h + gap
    if custom_count or integration_count:
        custom = pymupdf.Rect(container.x0 + gap, y, container.x1 - gap, y + custom_h)
        _box(page, custom, ORANGE_LIGHT, ORANGE, radius=0.2)
        _text(page, custom + (10, 4, -10, -4),
              "Custom modules  \u00b7  " + custom_label(custom_count, integration_count) + " for this project",
              11, True, ORANGE)

    database = pymupdf.Rect(centre - main_w * 0.32, container.y1 + link, centre + main_w * 0.32,
                            container.y1 + link + db_h)
    _arrow(page, pymupdf.Point(centre, container.y1), pymupdf.Point(centre, database.y0), GREEN, both=True)
    _box(page, database, GREEN_LIGHT, GREEN)
    _text(page, database + (8, 4, -8, -4), "PostgreSQL database\nEncrypted connections  \u00b7  Automated backups",
          11, True, GREEN)

    if systems:
        x0 = WIDTH - margin - side
        title = pymupdf.Rect(x0, container_top, x0 + side, container_top + 24)
        _text(page, title, "External systems", 12, True, GREY)
        for index, name in enumerate(systems):
            top = container_top + 30 + index * 46
            box = pymupdf.Rect(x0, top, x0 + side, top + 36)
            _box(page, box, GREY_LIGHT, GREY, radius=0.2)
            _text(page, box + (8, 2, -8, -2), name, 10.5, True)
            level = min(max(box.y0 + 18, container.y0 + header_h + 8), container.y1 - 8)
            _arrow(page, pymupdf.Point(container.x1, level), pymupdf.Point(box.x0, box.y0 + 18), GREY, both=True)
    return _png(page)


def module_overview(module: str, features: Sequence[str]) -> bytes:
    """The module in the centre, up to eight of its key features around it."""
    features = [name for name in dict.fromkeys(f.strip() for f in features) if name][:8]
    left, right = features[0::2], features[1::2]
    rows = max(len(left), len(right), 1)
    row_h, box_w, box_h = 62, 250, 44
    height = rows * row_h + 40
    document = pymupdf.open()
    page = document.new_page(width=WIDTH, height=height)
    centre = pymupdf.Rect(WIDTH / 2 - 105, height / 2 - 38, WIDTH / 2 + 105, height / 2 + 38)
    for column, names in ((0, left), (1, right)):
        offset = (rows - len(names)) * row_h / 2
        for index, name in enumerate(names):
            top = 20 + offset + index * row_h + (row_h - box_h) / 2
            x0 = 30 if column == 0 else WIDTH - 30 - box_w
            box = pymupdf.Rect(x0, top, x0 + box_w, top + box_h)
            start = pymupdf.Point(centre.x0 if column == 0 else centre.x1, centre.y0 + centre.height / 2)
            end = pymupdf.Point(box.x1 if column == 0 else box.x0, box.y0 + box_h / 2)
            page.draw_line(start, end, color=ACCENT, width=1.4, dashes="[4 3] 0")
            _box(page, box, ACCENT_LIGHT, ACCENT, radius=0.25)
            _text(page, box + (10, 3, -10, -3), name, 11, True, ACCENT)
    _box(page, centre, BRAND, BRAND, radius=0.18)
    _text(page, centre + (10, 6, -10, -6), module, 14, True, WHITE)
    return _png(page)


def timeline(milestones: Sequence[tuple[str, int, int]], weeks: int) -> bytes:
    """Gantt-style chart of the milestone plan: (milestone, start week, end week) as bars over the weeks."""
    weeks = max(weeks, max((end for _name, _start, end in milestones), default=1))
    label_w, row_h, top, margin = 300, 34, 46, 20
    chart_x0, chart_x1 = margin + label_w, WIDTH - margin
    week_w = (chart_x1 - chart_x0) / weeks
    height = top + len(milestones) * row_h + margin
    document = pymupdf.open()
    page = document.new_page(width=WIDTH, height=height)
    step = max(1, math.ceil(weeks / 20))   # at most ~20 week labels
    for week in range(1, weeks + 1):
        x = chart_x0 + (week - 1) * week_w
        if week % 2 == 0:
            page.draw_rect(pymupdf.Rect(x, top - 4, x + week_w, height - margin), color=None, fill=GREY_LIGHT)
        if (week - 1) % step == 0:
            _text(page, pymupdf.Rect(x - 6, top - 30, x + week_w + 6, top - 8), f"W{week}", 9, True, GREY)
    palette = [(BRAND, BRAND_LIGHT), (ACCENT, ACCENT_LIGHT), (GREEN, GREEN_LIGHT), (ORANGE, ORANGE_LIGHT)]
    for index, (name, start, end) in enumerate(milestones):
        y = top + index * row_h
        _text(page, pymupdf.Rect(margin, y + 2, margin + label_w - 10, y + row_h - 2), name, 10, False)
        border, _fill = palette[index % len(palette)]
        bar = pymupdf.Rect(chart_x0 + (start - 1) * week_w + 2, y + 7, chart_x0 + end * week_w - 2, y + row_h - 7)
        _box(page, bar, border, border, radius=0.3)
        page.draw_line(pymupdf.Point(margin, y + row_h), pymupdf.Point(chart_x1, y + row_h), color=GREY_LIGHT,
                       width=0.8)
    return _png(page)


def integration_flow(systems: Sequence[tuple[str, str]]) -> bytes:
    """Odoo on the left, each external system on the right, the data exchanged written on the link."""
    systems = [(name, data) for name, data in systems if name][:8]
    row_h, margin = 70, 20
    height = max(len(systems), 1) * row_h + 2 * margin
    document = pymupdf.open()
    page = document.new_page(width=WIDTH, height=height)
    odoo = pymupdf.Rect(margin, margin + 10, margin + 190, height - margin - 10)
    _box(page, odoo, BRAND, BRAND, radius=0.08)
    _text(page, odoo + (10, 10, -10, -10), "Odoo", 16, True, WHITE)
    for index, (name, data) in enumerate(systems):
        y = margin + index * row_h
        box = pymupdf.Rect(WIDTH - margin - 230, y + 14, WIDTH - margin, y + row_h - 14)
        _box(page, box, GREY_LIGHT, GREY, radius=0.25)
        _text(page, box + (10, 3, -10, -3), name, 11, True)
        level = box.y0 + box.height / 2
        start = pymupdf.Point(odoo.x1, min(max(level, odoo.y0 + 10), odoo.y1 - 10))
        _arrow(page, start, pymupdf.Point(box.x0, level), ACCENT, both=True)
        if data:
            _text(page, pymupdf.Rect(odoo.x1 + 20, level - 26, box.x0 - 20, level - 3), data, 10, False, ACCENT)
    return _png(page)
