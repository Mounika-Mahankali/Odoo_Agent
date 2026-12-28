"""Turn a branded PDF (for example a past proposal) into a Word template for the drafts.

A PDF has no styles, so the template is reconstructed from what is on the pages:
- page size and margins from where the body text sits,
- header and footer: text lines and images found in the top or bottom band of most pages
  (page numbers become a page-number field),
- the cover: images on the first page (the logo) go in a first-page-only header,
- fonts: the most used font and size for body text, the larger bold sizes for headings,
  the largest text on the cover for the title.
Nothing is sent anywhere; this runs locally with PyMuPDF and python-docx.
"""

from __future__ import annotations

import hashlib
import io
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

EDGE_BAND = 0.12      # top and bottom share of the page searched for header and footer items
REPEAT_SHARE = 0.5    # an item is part of the header/footer when it is on at least this share of pages
MAX_PAGES = 80        # enough to find what repeats without reading huge documents
MAX_MARGIN = 144     # points (2 inches); short last pages must not stretch the margins
_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")


@dataclass
class _Item:
    kind: str                     # "text" or "image"
    zone: str                     # "header" or "footer"
    top: float
    x0: float
    x1: float
    spans: list[dict] = field(default_factory=list)
    image: bytes = b""
    width: float = 0.0
    page_number: bool = False


def _font_name(raw: str) -> str:
    """'ABCDEF+Calibri-Bold' -> 'Calibri'; 'TimesNewRomanPSMT' -> 'Times New Roman'."""
    name = raw.split("+", 1)[-1]
    name = re.split(r"[-,]", name)[0]
    name = re.sub(r"(?:PSMT|MT|PS)$", "", name)
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).strip() or "Calibri"


def _bold(span: dict) -> bool:
    return bool(span.get("flags", 0) & 16) or "bold" in span.get("font", "").casefold()


def _lines(page) -> list[dict]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            spans = [span for span in line["spans"] if _ZERO_WIDTH.sub("", span["text"]).strip()]
            if spans:
                out.append({"bbox": line["bbox"], "spans": spans,
                            "text": _ZERO_WIDTH.sub("", "".join(span["text"] for span in spans)).strip()})
    return out


def _zone(top: float, bottom: float, height: float) -> str | None:
    if bottom <= height * EDGE_BAND:
        return "header"
    if top >= height * (1 - EDGE_BAND):
        return "footer"
    return None


def analyse(pdf: bytes) -> dict[str, Any]:
    """Measure the PDF: page, margins, repeated header/footer items, cover images and fonts."""
    try:
        import pymupdf as fitz
    except ImportError:  # Older PyMuPDF.
        import fitz

    document = fitz.open(stream=pdf, filetype="pdf")
    if document.page_count == 0:
        raise ValueError("The PDF has no pages.")
    first = document[0]
    width, height = first.rect.width, first.rect.height
    pages = [document[index] for index in range(min(document.page_count, MAX_PAGES))]
    body_pages = pages[1:] or pages

    text_seen: dict[tuple, set[int]] = defaultdict(set)
    text_items: dict[tuple, _Item] = {}
    image_seen: dict[tuple, set[int]] = defaultdict(set)
    image_items: dict[tuple, _Item] = {}
    body_x0, body_x1, body_top, body_bottom = [], [], [], []
    fonts: Counter = Counter()
    bold_sizes: Counter = Counter()
    bold_colors: dict[float, Counter] = defaultdict(Counter)
    bold_fonts: dict[float, Counter] = defaultdict(Counter)

    for page in body_pages:
        page_tops, page_bottoms = [], []
        for line in _lines(page):
            x0, top, x1, bottom = line["bbox"]
            zone = _zone(top, bottom, height)
            if zone:
                digits = re.sub(r"\d+", "#", line["text"])
                key = (zone, digits)
                text_seen[key].add(page.number)
                if key not in text_items:
                    text_items[key] = _Item("text", zone, top, x0, x1, line["spans"],
                                            page_number=str(page.number + 1) in re.findall(r"\d+", line["text"]))
                continue
            body_x0.append(x0)
            body_x1.append(x1)
            page_tops.append(top)
            page_bottoms.append(bottom)
            for span in line["spans"]:
                size = round(span["size"] * 2) / 2
                fonts[(_font_name(span["font"]), size)] += len(span["text"])
                if _bold(span) and len(line["text"]) < 120:
                    bold_sizes[size] += 1
                    bold_colors[size][span.get("color", 0)] += 1
                    bold_fonts[size][_font_name(span["font"])] += len(span["text"])
        # The body's first and last line on each page; full pages give the margins.
        if page_tops:
            body_top.append(min(page_tops))
            body_bottom.append(max(page_bottoms))
        for info in page.get_images(full=True):
            try:
                rect = page.get_image_bbox(info)
            except Exception:  # Some image references cannot be placed; they are not layout.
                continue
            zone = _zone(rect.y0, rect.y1, height)
            if not zone or rect.is_empty:
                continue
            content = document.extract_image(info[0])
            digest = hashlib.sha256(content["image"]).hexdigest()
            key = (zone, digest)
            image_seen[key].add(page.number)
            image_items.setdefault(key, _Item("image", zone, rect.y0, rect.x0, rect.x1, image=content["image"],
                                              width=rect.width))

    needed = max(1, int(len(body_pages) * REPEAT_SHARE))
    repeated = [item for key, item in text_items.items() if len(text_seen[key]) >= needed]
    repeated += [item for key, item in image_items.items() if len(image_seen[key]) >= needed]
    repeated.sort(key=lambda item: (item.zone, item.top))

    cover_images = []
    for info in first.get_images(full=True):
        try:
            rect = first.get_image_bbox(info)
        except Exception:
            continue
        if rect.is_empty or rect.y1 > height / 2:
            continue
        content = document.extract_image(info[0])
        cover_images.append(_Item("image", "cover", rect.y0, rect.x0, rect.x1, image=content["image"],
                                  width=rect.width))
    cover_images.sort(key=lambda item: item.top)

    title_span = max((span for line in _lines(first) for span in line["spans"]), key=lambda s: s["size"],
                     default=None)
    (body_font, body_size), _ = fonts.most_common(1)[0] if fonts else (("Calibri", 11.0), 0)
    heading_sizes = sorted((size for size, count in bold_sizes.items() if size > body_size and count >= 2),
                           reverse=True)[:3]
    headings = []
    for size in heading_sizes:
        headings.append({"size": size, "color": bold_colors[size].most_common(1)[0][0],
                         "font": bold_fonts[size].most_common(1)[0][0]})

    def quantile(values: list[float], share: float, default: float) -> float:
        if len(values) < 5:
            return default
        return statistics.quantiles(values, n=20)[int(share * 20) - 1]

    header_bottom = max((i.top for i in repeated if i.zone == "header"), default=0)
    footer_top = min((i.top for i in repeated if i.zone == "footer"), default=height)
    return {
        "width": width, "height": height,
        "left": max(quantile(body_x0, 0.05, 72), 18),
        "right": max(width - quantile(body_x1, 0.95, width - 72), 18),
        "top": min(max(quantile(body_top, 0.25, 72), header_bottom + 14, 36), MAX_MARGIN),
        "bottom": min(max(height - quantile(body_bottom, 0.9, height - 72), height - footer_top + 6, 36), MAX_MARGIN),
        "header_distance": min((i.top for i in repeated if i.zone == "header"), default=36),
        "footer_distance": max(height - max((i.top for i in repeated if i.zone == "footer"), default=height - 36)
                               - 12, 12),
        "items": repeated, "cover_images": cover_images,
        "body_font": body_font, "body_size": body_size, "headings": headings,
        "title": {"font": _font_name(title_span["font"]), "size": round(title_span["size"]),
                  "color": title_span.get("color", 0)} if title_span else None,
    }


# ---------------------------------------------------------------- DOCX

def _set_font(target, name: str) -> None:
    """Set a style or run font everywhere Word looks, replacing theme fonts."""
    from docx.oxml.ns import qn

    target.font.name = name
    properties = target.element.get_or_add_rPr()
    fonts = properties.find(qn("w:rFonts"))
    if fonts is None:
        fonts = properties.makeelement(qn("w:rFonts"), {})
        properties.insert(0, fonts)
    for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attribute), None)
    for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attribute), name)


def _color(value: int):
    from docx.shared import RGBColor

    return RGBColor.from_string(f"{int(value) & 0xFFFFFF:06X}")


def _alignment(item: _Item, width: float, left: float, right: float):
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    usable = width - left - right
    middle = (item.x0 + item.x1) / 2
    if item.x1 - item.x0 >= usable * 0.9:
        return WD_ALIGN_PARAGRAPH.LEFT
    if abs(middle - width / 2) <= usable * 0.1:
        return WD_ALIGN_PARAGRAPH.CENTER
    return WD_ALIGN_PARAGRAPH.RIGHT if item.x0 > width / 2 else WD_ALIGN_PARAGRAPH.LEFT


def _page_field(paragraph) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for kind, text in (("begin", None), (None, "PAGE"), ("separate", None), (None, "1"), ("end", None)):
        run = paragraph.add_run()
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        elif text == "PAGE":
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = " PAGE "
        else:
            run.text = text
            continue
        run._r.append(element)


def _write_items(container, items: list[_Item], layout: dict) -> None:
    from docx.shared import Pt

    usable = layout["width"] - layout["left"] - layout["right"]
    paragraph = container.paragraphs[0] if container.paragraphs and not container.paragraphs[0].text else None
    for item in items:
        paragraph = paragraph or container.add_paragraph()
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.alignment = _alignment(item, layout["width"], layout["left"], layout["right"])
        if item.kind == "image":
            try:
                paragraph.add_run().add_picture(io.BytesIO(item.image), width=Pt(min(item.width, usable)))
            except Exception:  # A format Word cannot embed; the rest of the template still works.
                pass
        else:
            for span in item.spans:
                text = _ZERO_WIDTH.sub("", span["text"])
                pieces = [text]
                if item.page_number:
                    pieces = re.split(r"(\d+)", text)
                for piece in pieces:
                    if item.page_number and piece.isdigit():
                        _page_field(paragraph)
                        continue
                    if not piece:
                        continue
                    run = paragraph.add_run(piece)
                    run.font.size = Pt(round(span["size"] * 2) / 2)
                    run.bold = _bold(span)
                    _set_font(run, _font_name(span["font"]))
                    if span.get("color"):
                        run.font.color.rgb = _color(span["color"])
        paragraph = None


def build_template(layout: dict) -> bytes:
    from docx import Document
    from docx.shared import Pt

    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Pt(layout["width"]), Pt(layout["height"])
    section.left_margin, section.right_margin = Pt(layout["left"]), Pt(layout["right"])
    section.top_margin, section.bottom_margin = Pt(layout["top"]), Pt(layout["bottom"])
    section.header_distance = Pt(layout["header_distance"])
    section.footer_distance = Pt(layout["footer_distance"])

    header = [item for item in layout["items"] if item.zone == "header"]
    footer = [item for item in layout["items"] if item.zone == "footer"]
    _write_items(section.header, header, layout)
    _write_items(section.footer, footer, layout)
    if layout["cover_images"]:
        section.different_first_page_header_footer = True
        _write_items(section.first_page_header, layout["cover_images"], layout)
        _write_items(section.first_page_footer, footer, layout)

    normal = document.styles["Normal"]
    _set_font(normal, layout["body_font"])
    normal.font.size = Pt(layout["body_size"])
    for level, heading in enumerate(layout["headings"], start=1):
        style = document.styles[f"Heading {level}"]
        _set_font(style, heading["font"])
        style.font.size = Pt(heading["size"])
        style.font.bold = True
        style.font.color.rgb = _color(heading["color"])
    if layout["title"]:
        style = document.styles["Title"]
        _set_font(style, layout["title"]["font"])
        style.font.size = Pt(layout["title"]["size"])
        style.font.bold = True
        style.font.color.rgb = _color(layout["title"]["color"])
        # Word's default Title has a coloured rule under it that the PDF does not.
        from docx.oxml.ns import qn

        paragraph_properties = style.element.find(qn("w:pPr"))
        if paragraph_properties is not None:
            for border in paragraph_properties.findall(qn("w:pBdr")):
                paragraph_properties.remove(border)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def describe(layout: dict) -> dict[str, Any]:
    """What was taken from the PDF, for the consultant to check."""
    def label(item: _Item) -> str:
        if item.kind == "image":
            return f"image ({item.width:.0f} pt wide)"
        text = "".join(span["text"] for span in item.spans).strip()
        return f"text: {text}" + (" (page number)" if item.page_number else "")

    return {
        "page": f"{layout['width']:.0f} x {layout['height']:.0f} pt",
        "margins_pt": [round(layout[key]) for key in ("top", "right", "bottom", "left")],
        "header": [label(item) for item in layout["items"] if item.zone == "header"],
        "footer": [label(item) for item in layout["items"] if item.zone == "footer"],
        "cover_images": len(layout["cover_images"]),
        "body_font": f"{layout['body_font']} {layout['body_size']:g} pt",
        "headings": [f"{h['font']} {h['size']:g} pt" for h in layout["headings"]],
    }


def template_from_pdf(pdf: bytes) -> tuple[bytes, dict[str, Any]]:
    layout = analyse(pdf)
    return build_template(layout), describe(layout)
