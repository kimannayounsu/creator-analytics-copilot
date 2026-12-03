"""Engagement metrics and the summary that gets sent to the model."""

from __future__ import annotations

import pandas as pd

DIMENSIONS = ("format", "weekday", "hour_bucket")


def hour_bucket(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add engagement, engagement rate, and the posting-time features."""
    out = df.copy()
    out["engagement"] = out[["likes", "comments", "shares", "saves"]].sum(axis=1)
    views = out["views"].where(out["views"] > 0)
    out["engagement_rate"] = out["engagement"] / views
    out["weekday"] = out["published_at"].dt.day_name().str.lower()
    out["hour_bucket"] = out["published_at"].dt.hour.map(hour_bucket)
    return out


def breakdown(df: pd.DataFrame, dimension: str, min_posts: int = 1) -> pd.DataFrame:
    """Median and mean engagement rate per value of one dimension."""
    grouped = (
        df.dropna(subset=["engagement_rate"])
        .groupby(dimension)["engagement_rate"]
        .agg(posts="count", median_er="median", mean_er="mean")
        .reset_index()
        .rename(columns={dimension: "value"})
    )
    grouped = grouped[grouped["posts"] >= min_posts]
    return grouped.sort_values("median_er", ascending=False).reset_index(drop=True)


def summarize(df: pd.DataFrame, top_n: int = 5) -> dict:
    """Build a compact, JSON-serializable summary of channel performance."""
    rated = df.dropna(subset=["engagement_rate"])
    ranked = rated.sort_values("engagement_rate", ascending=False)

    def post_rows(rows: pd.DataFrame) -> list[dict]:
        return [
            {
                "platform": r.platform,
                "title": r.title[:80],
                "format": r.format,
                "weekday": r.weekday,
                "hour_bucket": r.hour_bucket,
                "engagement_rate": round(float(r.engagement_rate), 4),
            }
            for r in rows.itertuples()
        ]

    return {
        "posts": int(len(rated)),
        "platforms": sorted(rated["platform"].unique().tolist()),
        "overall_median_er": round(float(rated["engagement_rate"].median()), 4),
        "breakdowns": {
            dim: [
                {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                for row in breakdown(rated, dim).to_dict("records")
            ]
            for dim in DIMENSIONS
        },
        "top_posts": post_rows(ranked.head(top_n)),
        "bottom_posts": post_rows(ranked.tail(top_n)),
    }
