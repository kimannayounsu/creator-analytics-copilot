"""Check recommendations against posts that came after them.

Method: sort posts by publish time, generate recommendations from the
earlier part (train), then look at the later part (test). A recommendation
is a hit if test posts matching it have a higher median engagement rate
than all test posts. The metric is fixed before any prompt change, so
prompt versions can be compared on the same footing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .metrics import DIMENSIONS, breakdown
from .recommend import Recommendation


@dataclass
class RecResult:
    dimension: str
    value: str
    test_posts: int
    median_er: float | None
    lift: float | None
    hit: bool | None  # None = no matching test posts


@dataclass
class EvalResult:
    label: str
    baseline_er: float
    results: list[RecResult] = field(default_factory=list)

    @property
    def testable(self) -> list[RecResult]:
        return [r for r in self.results if r.hit is not None]

    @property
    def hit_rate(self) -> float | None:
        testable = self.testable
        if not testable:
            return None
        return sum(r.hit for r in testable) / len(testable)

    @property
    def mean_lift(self) -> float | None:
        lifts = [r.lift for r in self.testable if r.lift is not None]
        return sum(lifts) / len(lifts) if lifts else None


def time_split(df: pd.DataFrame, test_fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    ordered = df.dropna(subset=["engagement_rate"]).sort_values("published_at")
    cut = int(len(ordered) * (1 - test_fraction))
    return ordered.iloc[:cut], ordered.iloc[cut:]


def baseline_recommendations(train: pd.DataFrame, min_posts: int = 3) -> list[Recommendation]:
    """Naive baseline: repeat whatever had the best median rate in train."""
    recs = []
    for dim in DIMENSIONS:
        table = breakdown(train, dim, min_posts=min_posts)
        if not table.empty:
            recs.append(Recommendation(dim, str(table.iloc[0]["value"]), "best median in train"))
    return recs


def score(recs: list[Recommendation], test: pd.DataFrame, label: str = "model") -> EvalResult:
    baseline_er = float(test["engagement_rate"].median())
    result = EvalResult(label=label, baseline_er=baseline_er)
    for rec in recs:
        matched = test[test[rec.dimension].astype(str).str.lower() == rec.value]
        if matched.empty:
            result.results.append(RecResult(rec.dimension, rec.value, 0, None, None, None))
            continue
        median_er = float(matched["engagement_rate"].median())
        lift = median_er / baseline_er - 1 if baseline_er else None
        result.results.append(
            RecResult(rec.dimension, rec.value, len(matched), median_er, lift, median_er > baseline_er)
        )
    return result


def report(results: list[EvalResult]) -> str:
    lines = []
    for res in results:
        hit_rate = "n/a" if res.hit_rate is None else f"{res.hit_rate:.0%}"
        lift = "n/a" if res.mean_lift is None else f"{res.mean_lift:+.1%}"
        lines.append(
            f"[{res.label}] hit rate {hit_rate} on {len(res.testable)} testable recs, "
            f"mean lift {lift} (test median ER {res.baseline_er:.4f})"
        )
        for r in res.results:
            if r.hit is None:
                lines.append(f"  - {r.dimension}={r.value}: no matching test posts")
            else:
                mark = "HIT " if r.hit else "MISS"
                lines.append(
                    f"  - {mark} {r.dimension}={r.value}: {r.test_posts} posts, "
                    f"median ER {r.median_er:.4f} ({r.lift:+.1%})"
                )
    return "\n".join(lines)
