"""Visible numeric fields, local speech revisions and independent readback."""

import re


def numeric_text(text):
    """Only discard separators in canonical, three-digit groups."""
    value = text.strip()
    if re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]+)?", value):
        return value.replace(",", "")
    return value
