"""Load Instagram and YouTube analytics exports into one normalized table.

Both platforms export CSVs whose column names change between versions and
locales, so each canonical field is matched against a list of aliases.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CANONICAL_COLUMNS = [
    "platform",
    "post_id",
    "title",
    "published_at",
    "format",
    "views",
    "likes",
    "comments",
    "shares",
    "saves",
]

# First alias found wins, so order matters (e.g. prefer "views" over "reach").
COLUMN_ALIASES: dict[str, list[str]] = {
    "post_id": ["post id", "media id", "content", "video", "id"],
    "title": ["video title", "title", "description", "caption"],
    "published_at": [
        "publish time",
        "video publish time",
        "published",
        "post time",
        "timestamp",
        "date",
    ],
    "format": ["post type", "media type", "type", "format"],
    "views": ["views", "plays", "reach"],
    "likes": ["likes"],
    "comments": ["comments", "comments added"],
    "shares": ["shares"],
    "saves": ["saves"],
    "duration": ["duration", "duration (seconds)"],
}

COUNT_COLUMNS = ["views", "likes", "comments", "shares", "saves"]

SHORTS_MAX_SECONDS = 60


def _find_column(columns: dict[str, str], aliases: list[str]) -> str | None:
    for alias in aliases:
        if alias in columns:
            return columns[alias]
    return None


def _to_number(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").fillna(0)


def normalize(raw: pd.DataFrame, platform: str) -> pd.DataFrame:
    """Map a raw export onto the canonical schema and drop non-post rows."""
    lookup = {str(c).strip().lower(): c for c in raw.columns}
    out = pd.DataFrame(index=raw.index)

    for field, aliases in COLUMN_ALIASES.items():
        source = _find_column(lookup, aliases)
        out[field] = raw[source] if source is not None else pd.NA

    out["platform"] = platform
    out["published_at"] = pd.to_datetime(out["published_at"], errors="coerce")
    for col in COUNT_COLUMNS:
        out[col] = _to_number(out[col])

    if platform == "youtube" and out["format"].isna().all():
        seconds = _to_number(out["duration"])
        out["format"] = seconds.map(
            lambda s: "short" if 0 < s <= SHORTS_MAX_SECONDS else "video"
        )
    out["format"] = out["format"].fillna("unknown").astype(str).str.strip().str.lower()

    # YouTube Studio exports include a "Total" summary row.
    is_total = out["post_id"].astype(str).str.strip().str.lower() == "total"
    out = out[~is_total & out["published_at"].notna()]

    out["post_id"] = out["post_id"].astype(str)
    out["title"] = out["title"].fillna("").astype(str)
    return out[CANONICAL_COLUMNS].reset_index(drop=True)


def load_export(path: str | Path, platform: str) -> pd.DataFrame:
    if platform not in {"instagram", "youtube"}:
        raise ValueError(f"Unsupported platform: {platform}")
    return normalize(pd.read_csv(path), platform)


def load_all(instagram: str | Path | None = None, youtube: str | Path | None = None) -> pd.DataFrame:
    frames = []
    if instagram:
        frames.append(load_export(instagram, "instagram"))
    if youtube:
        frames.append(load_export(youtube, "youtube"))
    if not frames:
        raise ValueError("Pass at least one export file.")
    return pd.concat(frames, ignore_index=True).sort_values("published_at").reset_index(drop=True)
