"""Small request helpers for flask_app.py (standard library only, unit-tested)."""
from __future__ import annotations

import os
import re
from typing import Optional

ALLOWED_UPLOADS = {"pdf", "csv"}


def clamp_report_count(value, maximum: int = 5) -> int:
    """Number of messages for a report: a whole number from 1 to maximum.

    The old code wrote `no_of_msg == 5` (a comparison, not an assignment), so
    asking for 50 messages really used 50.
    """
    try:
        n = int(value)
    except (TypeError, ValueError):
        raise ValueError("number must be a whole number")
    if n < 1:
        raise ValueError("number must be at least 1")
    return min(n, maximum)


def safe_filename(name: Optional[str]) -> str:
    """Keep only a plain file name (no folders), so uploads can't write outside the temp dir."""
    base = os.path.basename((name or "").replace("\\", "/"))
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return base or "upload"


def file_extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def mask_key(key: Optional[str]) -> str:
    """For logs: show that a key was sent without printing it."""
    if not key:
        return "<none>"
    return f"<{len(key)} chars>"
