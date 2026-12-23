"""Repair text that was decoded with the wrong character set (for example "â€”" for "—")."""

from __future__ import annotations

import ftfy


def repair_text(value: str | None) -> str:
    return ftfy.fix_text(value, normalization="NFC") if value else (value or "")
