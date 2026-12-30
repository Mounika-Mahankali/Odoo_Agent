"""Workshop transcript intake (phase 2): parse any text transcript into speaker segments and redact it locally.

Transcripts arrive in many layouts: WebVTT and SRT subtitle files (Teams, Zoom, Meet), DOCX or PDF exports, and plain
text. Every layout is turned into the same segment list, ``[{"id", "speaker", "time", "text"}]``, which the later
phase-2 steps cite by segment id. Audio is not accepted; upload the meeting tool's transcript instead.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections import Counter
from typing import Iterable

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from api import extraction
from api import requirements_extraction as rx
from api.text_cleanup import repair_text


TRANSCRIPT_EXTENSIONS = ("txt", "vtt", "srt", "docx", "pdf")
# Consecutive lines from one speaker are joined up to this size, so segments stay quotable.
MAX_SEGMENT_CHARS = 1500
NO_VALUE = "\u2014"  # Marker reference part when a segment has no time or no speaker.

_TIME = r"\d{1,2}:\d{2}(?::\d{2})?(?:[.,]\d{1,3})?"
_CUE_TIMING = re.compile(rf"^\s*({_TIME})\s*-->\s*{_TIME}")
_TIME_PREFIX = re.compile(rf"^\s*[\[(]?(?P<time>{_TIME})[\])]?\s*(?:[-\u2013\u2014|]\s*)?(?P<rest>.*)$")
_TIME_ONLY = re.compile(rf"^\s*[\[(]?(?P<time>{_TIME})[\])]?\s*$")
_LABEL = r"[^\W\d_][\w .'\u2019()&/-]{0,48}?"
_SPEAKER_TEXT = re.compile(rf"^(?P<speaker>{_LABEL})\s*:\s+(?P<text>\S.*)$")
_HEADER = re.compile(rf"^(?P<speaker>{_LABEL})\s+[\[(]?(?P<time>{_TIME})[\])]?$")
_VOICE = re.compile(r"<v(?:\.[^\s>]+)*\s+([^>]+)>")
_TAG = re.compile(r"</?[^>\n]+>")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
# Labels that are speaker roles or tool defaults, not names; never masked.
_GENERIC_LABEL_WORDS = frozenset({
    "speaker", "unknown", "guest", "participant", "moderator", "interviewer", "interviewee", "host", "client",
    "consultant", "vendor", "customer", "team", "me", "you", "user", "attendee", "presenter", "facilitator",
    # Job titles and departments, so "Finance Manager" stays readable and "Busch IT Lead" is read as a role.
    "manager", "lead", "head", "analyst", "sponsor", "owner", "director", "officer", "engineer", "specialist",
    "coordinator", "executive", "administrator", "admin", "architect", "developer", "supervisor", "controller",
    "planner", "technician", "assistant", "representative", "chief", "president", "ceo", "cfo", "cto", "cio",
    "coo", "vp", "it", "hr", "project", "business", "finance", "sales", "service", "procurement", "purchasing",
    "inventory", "warehouse", "operations", "marketing", "accounts", "accounting", "payroll", "quality",
    "production", "support", "legal", "security", "logistics", "program", "programme", "product", "delivery",
})
# Words that make a "Label: text" line a heading or minute item rather than a speaker turn.
_NOT_SPEAKER_WORDS = frozenset({
    "action", "actions", "agenda", "attendees", "date", "decision", "decisions", "item", "items", "location",
    "meeting", "minutes", "next", "note", "notes", "participants", "point", "points", "steps", "subject",
    "summary", "time", "title", "topic", "topics", "transcript", "venue",
})


# --- Reading files ---------------------------------------------------------------------------------------------

def decode_text(file_bytes: bytes) -> str:
    """Decode a text transcript (UTF-8, UTF-16 with BOM or Windows-1252) and repair mis-decoded characters."""
    if file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = file_bytes.decode("utf-16")
    else:
        if b"\x00" in file_bytes[:4096]:
            raise ValueError("This file is not a text transcript.")
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("cp1252", errors="replace")
    return repair_text(text)


def _docx_lines(file_bytes: bytes) -> list[str]:
    """Paragraph and table text in reading order, keeping line breaks inside paragraphs."""
    with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("The DOCX package is missing its document content.")
    document = Document(io.BytesIO(file_bytes))
    lines: list[str] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            lines.extend(Paragraph(child, document).text.split("\n"))
            lines.append("")
        elif tag == "tbl":
            for row in Table(child, document).rows:
                cells = [cell.text.strip() for cell in row.cells]
                lines.append(" | ".join(dict.fromkeys(cell for cell in cells if cell)))
            lines.append("")
    return lines


def _subtitle_lines(text: str) -> list[str]:
    """WebVTT or SRT cues as "[start] Speaker: text" lines; the line parser then merges and labels them."""
    lines: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        rows = [row.strip() for row in block.strip().split("\n") if row.strip()]
        timing_at = next((index for index, row in enumerate(rows) if _CUE_TIMING.match(row)), None)
        if timing_at is None:
            continue  # WEBVTT header, NOTE, STYLE and REGION blocks have no cue timing.
        start = _short_time(_CUE_TIMING.match(rows[timing_at]).group(1))
        cue = " ".join(rows[timing_at + 1:])
        voice = _VOICE.search(cue)
        body = " ".join(_TAG.sub("", cue).split())
        if not body:
            continue
        lines.append(f"[{start}] {voice.group(1).strip()}: {body}" if voice else f"[{start}] {body}")
    return lines


def read_lines(file_bytes: bytes, extension: str) -> list[str]:
    if extension not in TRANSCRIPT_EXTENSIONS:
        raise ValueError("Choose a TXT, VTT, SRT, DOCX or PDF transcript.")
    if extension in ("pdf", "docx"):
        extraction.validate_signature(file_bytes, extension)
        if extension == "docx":
            lines = _docx_lines(file_bytes)
        else:
            lines = []
            for page in extraction.extract_pdf(file_bytes):
                lines.extend(page["text"].split("\n"))
                lines.append("")
        return [repair_text(line) for line in lines]
    text = decode_text(file_bytes)
    if extension in ("vtt", "srt") or _CUE_TIMING.search(text[:5000] or ""):
        return _subtitle_lines(text)
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


# --- Turning lines into segments -------------------------------------------------------------------------------

def _short_time(value: str) -> str:
    """00:12:30.500 -> 00:12:30; 1:05 stays 1:05."""
    return re.split(r"[.,]", value)[0]


def _clean_line(line: str) -> str:
    return " ".join(line.replace("\u00a0", " ").replace("\u200b", "").split())


def _plausible_label(label: str) -> bool:
    words = label.split()
    return 1 <= len(words) <= 5 and not any(char in label for char in ".?!") and not (
        {word.casefold().strip("()") for word in words} & _NOT_SPEAKER_WORDS
    )


def _full_name(label: str) -> bool:
    """Two to four capitalised words, e.g. "Ravi Prasad" or "Anna van Dijk"."""
    words = label.split()
    return 2 <= len(words) <= 4 and words[0][:1].isupper() and words[-1][:1].isupper()


def _classify(line: str) -> tuple:
    """One of:
    ("blank",) | ("time", t) | ("text", t, text)
    ("turn", speaker, t, text, fallback) | ("header", speaker, t, fallback)
    where fallback is the (time, text) to use when the label turns out not to be a speaker."""
    line = _clean_line(line)
    if not line:
        return ("blank",)
    match = _TIME_ONLY.match(line)
    if match:
        return ("time", _short_time(match.group("time")))
    time = None
    prefix = _TIME_PREFIX.match(line)
    if prefix and prefix.group("rest"):
        time, line = _short_time(prefix.group("time")), prefix.group("rest")
    turn = _SPEAKER_TEXT.match(line)
    if turn and _plausible_label(turn.group("speaker")):
        speaker, text = turn.group("speaker").strip(), turn.group("text").strip()
        return ("turn", speaker, time, text, (time, f"{speaker}: {text}"))
    if time:  # "0:03 Ravi Prasad": the time first, then the speaker on its own.
        if re.fullmatch(_LABEL, line) and _plausible_label(line):
            return ("header", line.strip(), time, (time, line))
        return ("text", time, line)
    header = _HEADER.match(line)  # "Ravi Prasad   0:03" (Teams and Otter exports)
    if header and _plausible_label(header.group("speaker")):
        return ("header", header.group("speaker").strip(), _short_time(header.group("time")), (None, line))
    return ("text", None, line)


def _accepted_speakers(rows: list[tuple]) -> set[str]:
    """Labels that are speakers: repeated ones, plus one-off full names once any label repeats; every label
    when at least two labels start most lines (a short subtitle file where each person speaks once).

    Otherwise a label seen only once ("Decision: ...") is usually a heading inside meeting notes, not a speaker."""
    counts = Counter(row[1] for row in rows if row[0] in ("turn", "header"))
    content_lines = sum(1 for row in rows if row[0] in ("turn", "header", "text"))
    if len(counts) >= 2 and sum(counts.values()) * 2 >= content_lines:
        return set(counts)
    speakers = {label for label, count in counts.items() if count >= 2}
    if speakers:
        speakers |= {label for label in counts if _full_name(label)}
    return speakers


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_SEGMENT_CHARS:
        return [text]
    pieces, current = [], ""
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > MAX_SEGMENT_CHARS:  # A run-on with no sentence breaks.
            cut = sentence.rfind(" ", 0, MAX_SEGMENT_CHARS)
            cut = cut if cut > 0 else MAX_SEGMENT_CHARS
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > MAX_SEGMENT_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def segment_lines(lines: Iterable[str]) -> list[dict]:
    """Speaker turns in order. Without speaker labels, each paragraph becomes a segment."""
    rows = [_classify(line) for line in lines]
    speakers = _accepted_speakers(rows)
    labelled = bool(speakers)
    turns: list[dict] = []
    last_time: str | None = None
    current: dict | None = None
    paragraph_break = False

    def start(speaker: str | None, time: str | None) -> dict:
        turn = {"speaker": speaker, "time": time, "parts": []}
        turns.append(turn)
        return turn

    for row in rows:
        kind = row[0]
        if kind == "blank":
            paragraph_break = True
            continue
        if kind == "time":
            last_time = row[1]
            if current is not None and not current["parts"] and not current["time"]:
                current["time"] = last_time
            continue
        if kind in ("turn", "header") and row[1] in speakers:
            last_time = row[2] or last_time
            current = start(row[1], row[2] or last_time)
            if kind == "turn":
                current["parts"].append(row[3])
            paragraph_break = False
            continue
        # Plain text, or a "Label: text" / "Label 10:30" line whose label is not a speaker.
        time, text = (row[1], row[2]) if kind == "text" else row[-1]
        last_time = time or last_time
        if current is None or (not labelled and paragraph_break):
            current = start(None, time or last_time)
        current["parts"].append(text)
        paragraph_break = False

    merged: list[dict] = []
    for turn in turns:
        text = " ".join(turn["parts"]).strip()
        if not text:
            continue
        previous = merged[-1] if merged else None
        if (labelled and previous and previous["speaker"] == turn["speaker"]
                and len(previous["text"]) + 1 + len(text) <= MAX_SEGMENT_CHARS):
            previous["text"] = f"{previous['text']} {text}"
            continue
        merged.append({"speaker": turn["speaker"], "time": turn["time"], "text": text})

    segments: list[dict] = []
    for turn in merged:
        for piece in _split_long(turn["text"]):
            segments.append({"id": f"S-{len(segments) + 1:03d}", "speaker": turn["speaker"],
                             "time": turn["time"], "text": piece})
    return segments


def parse_transcript(file_bytes: bytes, extension: str) -> list[dict]:
    segments = segment_lines(read_lines(file_bytes, extension))
    if not segments:
        raise ValueError("No readable text was found in this transcript.")
    return segments


def speaker_summary(segments: list[dict]) -> list[dict]:
    """Speakers in order of first appearance with their segment counts."""
    counts = Counter(segment["speaker"] for segment in segments if segment.get("speaker"))
    return [{"speaker": speaker, "segments": count} for speaker, count in counts.items()]


# --- Local redaction -------------------------------------------------------------------------------------------

def _generic_label(label: str, vocabulary: rx.Vocabulary) -> bool:
    """Roles and tool defaults ("Speaker 2", "Finance Head", "Client") are not names."""
    words = re.findall(r"[A-Za-z][A-Za-z'\u2019]*", label)
    return not words or all(
        word.casefold() in _GENERIC_LABEL_WORDS or rx._word_key(word) in vocabulary.words for word in words
    )


def segment_reference(segment: dict, speaker: str | None) -> str:
    """Marker reference: always "S-001 · time · speaker", with a dash for a missing part."""
    return " \u00b7 ".join([segment["id"], segment.get("time") or NO_VALUE, speaker or NO_VALUE])


def parse_reference(reference: str) -> tuple[str, str | None, str | None]:
    segment_id, time, speaker = (reference.split(" \u00b7 ", 2) + [NO_VALUE, NO_VALUE])[:3]
    return segment_id, (None if time == NO_VALUE else time), (None if speaker == NO_VALUE else speaker)


def _placeholder_label(placeholder: str) -> str:
    return placeholder[1:-1].rsplit("_", 1)[0]


def align_placeholders(result: rx.RedactionResult, known: dict[str, str]) -> rx.RedactionResult:
    """Renumber a redaction so a name already masked elsewhere for this RFP keeps its placeholder.

    `known` maps placeholder -> original for the RFP and the RFP's other transcripts. Without this, [ORG_1] in a
    transcript could be a different organisation from [ORG_1] in the RFP, and prompts that combine both would mix
    them up. New names get the next free number of their kind."""
    by_original = {(_placeholder_label(placeholder), original.casefold()): placeholder
                   for placeholder, original in known.items()}
    used: dict[str, set[int]] = {}
    for placeholder in known:
        label, _, number = placeholder[1:-1].rpartition("_")
        if number.isdigit():
            used.setdefault(label, set()).add(int(number))
    rename: dict[str, str] = {}
    for placeholder, original in result.replacements.items():
        label = _placeholder_label(placeholder)
        target = by_original.get((label, original.casefold()))
        if target is None:
            number = max(used.get(label, {0})) + 1
            used.setdefault(label, set()).add(number)
            target = f"[{label}_{number}]"
            by_original[(label, original.casefold())] = target
        rename[placeholder] = target
    if all(old == new for old, new in rename.items()):
        return result

    def renamed(text: str) -> str:  # One pass, so [ORG_1] -> [ORG_2] and [ORG_2] -> [ORG_3] do not chain.
        return rx._PLACEHOLDER.sub(lambda match: rename.get(match.group(0), match.group(0)), text)

    for block in result.blocks:
        block["reference"] = renamed(str(block["reference"]))
        block["text"] = renamed(str(block["text"]))
    result.text = renamed(result.text)
    result.replacements = {rename[placeholder]: original for placeholder, original in result.replacements.items()}
    return result


def redact_transcript(
    segments: list[dict], vocabulary: rx.Vocabulary | None = None, keep_terms: Iterable[str] = (),
    known: dict[str, str] | None = None,
) -> rx.RedactionResult:
    """Mask speaker names first ([SPEAKER_n]), then contacts and other names with the RFP redaction.

    Speaker labels are names by construction, so they are masked even when NER would miss them, and so are their
    capitalised name parts wherever they appear in the text ("Ravi said ..."). Role labels stay readable.
    With `known` (the RFP's and earlier transcripts' placeholder maps), names already masked keep their placeholder."""
    vocabulary = vocabulary or rx.Vocabulary()
    keep = {term.strip().casefold() for term in keep_terms if term.strip()}
    known_kinds = {original.casefold(): _placeholder_label(placeholder) for placeholder, original in (known or {}).items()}
    speaker_tokens: dict[str, str] = {}
    label_tokens: dict[str, str] = {}
    part_names: dict[str, str] = {}  # temporary placeholder -> original, renumbered by align_placeholders

    def generic(word: str) -> bool:
        return word.casefold() in _GENERIC_LABEL_WORDS or rx._word_key(word) in vocabulary.words

    for summary in speaker_summary(segments):
        label = summary["speaker"]
        if label.casefold() in keep or _generic_label(label, vocabulary):
            continue
        placeholder = f"[SPEAKER_{len(speaker_tokens) + 1}]"
        speaker_tokens[label] = placeholder
        words = re.findall(r"[A-Za-z][A-Za-z'\u2019]{2,}", label)
        # "Busch IT Lead", "Ahex Project Manager": a role label whose other word is a company or team, not the
        # speaker's own name. That word gets its own placeholder (the RFP's when it has one), so "Busch branding"
        # does not become the speaker and restores as "Busch".
        role_label = any(generic(word) for word in re.findall(r"[A-Za-z][A-Za-z'\u2019]*", label))
        for word in words:
            if not word[0].isupper() or word.casefold() in keep or generic(word) or word in label_tokens:
                continue
            if role_label:
                kind = known_kinds.get(word.casefold(), "ORG")
                temporary = f"[{kind}_{900 + len(part_names)}]"
                part_names[temporary] = word
                label_tokens[word] = temporary
            else:
                label_tokens[word] = placeholder

    surfaces = {**label_tokens, **speaker_tokens}  # A full label wins over its parts.
    pattern = (re.compile(r"(?<!\w)(?:" + "|".join(re.escape(s) for s in sorted(surfaces, key=len, reverse=True))
                          + r")(?!\w)") if surfaces else None)

    def mask(text: str) -> str:
        return pattern.sub(lambda match: surfaces[match.group(0)], text) if pattern else text

    sections = [
        {"reference": segment_reference(segment, speaker_tokens.get(segment.get("speaker"), segment.get("speaker"))),
         "text": mask(segment["text"])}
        for segment in segments
    ]
    result = rx.redact_sections(sections, vocabulary, keep_terms)
    result.replacements = {**{placeholder: label for label, placeholder in speaker_tokens.items()},
                           **part_names, **result.replacements}
    return align_placeholders(result, known or {})


def approved_segments(approved_text: str, redaction: rx.RedactionResult, segments: list[dict]) -> list[dict]:
    """The consultant's edited, redacted preview as segments. Markers must be unchanged; empty segments are dropped.

    Segment id and time come from the parsed transcript; the speaker comes from the redacted marker."""
    approved = []
    for block in rx.parse_approved_preview(approved_text, redaction.blocks):
        if not block["text"]:
            continue
        original = segments[int(block["source_index"])]
        speaker = parse_reference(str(block["reference"]))[2]
        approved.append({"id": original["id"], "source_index": block["source_index"], "speaker": speaker,
                         "time": original.get("time"), "text": block["text"]})
    return approved
