"""Generate synthetic Instagram and YouTube exports for demos and tests.

The numbers are made up. A mild pattern is built in (reels and evening
posts do a bit better) so the pipeline has something to find.
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "data"
START = pd.Timestamp("2026-06-01")


def instagram(n: int = 90) -> pd.DataFrame:
    rows = []
    for i in range(n):
        published = START + pd.Timedelta(days=int(i * 1.6)) + pd.Timedelta(hours=int(rng.choice([9, 13, 19, 23])))
        kind = rng.choice(["Reel", "Carousel", "Image"], p=[0.5, 0.3, 0.2])
        boost = {"Reel": 1.3, "Carousel": 1.1, "Image": 0.8}[kind]
        if 17 <= published.hour < 22:
            boost *= 1.25
        views = int(rng.integers(8_000, 60_000))
        rate = max(0.005, rng.normal(0.045, 0.012) * boost)
        engagement = views * rate
        rows.append(
            {
                "Post ID": f"ig_{i:03d}",
                "Description": f"Sample post {i}",
                "Publish time": published.strftime("%m/%d/%Y %H:%M"),
                "Post type": kind,
                "Views": f"{views:,}",
                "Likes": int(engagement * 0.75),
                "Comments": int(engagement * 0.05),
                "Shares": int(engagement * 0.08),
                "Saves": int(engagement * 0.12),
            }
        )
    return pd.DataFrame(rows)


def youtube(n: int = 50) -> pd.DataFrame:
    rows = [{"Content": "Total", "Video title": "", "Video publish time": "", "Duration": "",
             "Views": "", "Likes": "", "Comments added": "", "Shares": ""}]
    for i in range(n):
        published = START + pd.Timedelta(days=int(i * 2.9)) + pd.Timedelta(hours=int(rng.choice([10, 15, 20])))
        seconds = int(rng.choice([35, 50, 420, 780]))
        boost = 1.2 if seconds <= 60 else 0.9
        views = int(rng.integers(3_000, 40_000))
        rate = max(0.003, rng.normal(0.035, 0.01) * boost)
        engagement = views * rate
        rows.append(
            {
                "Content": f"yt_{i:03d}",
                "Video title": f"Sample video {i}",
                "Video publish time": published.strftime("%b %d, %Y %H:%M"),
                "Duration": seconds,
                "Views": views,
                "Likes": int(engagement * 0.85),
                "Comments added": int(engagement * 0.1),
                "Shares": int(engagement * 0.05),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    instagram().to_csv(OUT / "sample_instagram.csv", index=False)
    youtube().to_csv(OUT / "sample_youtube.csv", index=False)
    print(f"Wrote sample data to {OUT}")
