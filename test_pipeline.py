from types import SimpleNamespace

import pandas as pd
import pytest

from copilot import evaluate as ev
from copilot.ingest import load_all, normalize
from copilot.metrics import add_metrics, breakdown, hour_bucket, summarize
from copilot.recommend import Recommendation, generate, parse_recommendations

DATA = "data"


@pytest.fixture(scope="module")
def df():
    return add_metrics(load_all(f"{DATA}/sample_instagram.csv", f"{DATA}/sample_youtube.csv"))


def test_load_drops_total_row_and_parses_counts(df):
    assert len(df) == 140
    assert "total" not in set(df["post_id"].str.lower())
    assert df["views"].min() > 0  # "12,345" strings parsed as numbers


def test_youtube_format_inferred_from_duration(df):
    yt_formats = set(df.loc[df["platform"] == "youtube", "format"])
    assert yt_formats == {"short", "video"}


def test_alias_matching_and_missing_columns():
    raw = pd.DataFrame(
        {"Media ID": ["a"], "Caption": ["hi"], "Date": ["2026-07-01 18:00"], "Reach": [100], "Likes": [10]}
    )
    out = normalize(raw, "instagram")
    row = out.iloc[0]
    assert row["post_id"] == "a" and row["views"] == 100 and row["likes"] == 10
    assert row["saves"] == 0 and row["format"] == "unknown"


def test_engagement_rate_and_zero_views():
    raw = pd.DataFrame(
        {
            "platform": ["instagram"] * 2,
            "published_at": pd.to_datetime(["2026-07-01 19:00", "2026-07-02 08:00"]),
            "views": [1000, 0],
            "likes": [40, 5],
            "comments": [5, 0],
            "shares": [3, 0],
            "saves": [2, 0],
        }
    )
    out = add_metrics(raw)
    assert out.loc[0, "engagement_rate"] == pytest.approx(0.05)
    assert pd.isna(out.loc[1, "engagement_rate"])
    assert list(out["hour_bucket"]) == ["evening", "morning"]


@pytest.mark.parametrize("hour,bucket", [(5, "morning"), (12, "afternoon"), (17, "evening"), (22, "night"), (2, "night")])
def test_hour_bucket_edges(hour, bucket):
    assert hour_bucket(hour) == bucket


def test_breakdown_sorted_and_filtered(df):
    table = breakdown(df, "format", min_posts=5)
    assert table["median_er"].is_monotonic_decreasing
    assert (table["posts"] >= 5).all()


def test_summary_is_json_ready(df):
    import json

    summary = summarize(df)
    json.dumps(summary)
    assert summary["posts"] == 140
    assert set(summary["breakdowns"]) == {"format", "weekday", "hour_bucket"}


def test_parse_recommendations_filters_bad_items():
    text = """Sure, here you go:
    [{"dimension": "format", "value": "Reel", "rationale": "best median"},
     {"dimension": "color", "value": "pink"},
     {"dimension": "weekday", "value": "funday"},
     "not a dict"]"""
    recs = parse_recommendations(text, {"format": {"reel"}, "weekday": {"monday"}})
    assert recs == [Recommendation("format", "reel", "best median")]


def test_parse_recommendations_handles_garbage():
    assert parse_recommendations("no json here") == []
    assert parse_recommendations("[not valid json]") == []


def test_generate_uses_client_and_validates(df):
    reply = '[{"dimension": "hour_bucket", "value": "evening", "rationale": "x"},' \
            ' {"dimension": "format", "value": "hologram", "rationale": "y"}]'

    class FakeMessages:
        def create(self, **kwargs):
            self.kwargs = kwargs
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)])

    client = SimpleNamespace(messages=FakeMessages())
    recs = generate(summarize(df), client=client, model="test-model")
    assert [(r.dimension, r.value) for r in recs] == [("hour_bucket", "evening")]
    assert client.messages.kwargs["model"] == "test-model"


def test_time_split_keeps_order(df):
    train, test = ev.time_split(df, 0.3)
    assert len(train) + len(test) == 140
    assert train["published_at"].max() <= test["published_at"].min()


def test_score_hit_miss_and_untestable():
    test = pd.DataFrame(
        {"format": ["reel", "reel", "image", "image"], "weekday": ["monday"] * 4,
         "hour_bucket": ["evening"] * 4, "engagement_rate": [0.06, 0.05, 0.02, 0.03]}
    )
    recs = [Recommendation("format", "reel"), Recommendation("format", "image"), Recommendation("format", "story")]
    result = ev.score(recs, test)
    assert [r.hit for r in result.results] == [True, False, None]
    assert result.hit_rate == 0.5
    assert len(result.testable) == 2


def test_baseline_and_report_run_end_to_end(df):
    train, test = ev.time_split(df)
    result = ev.score(ev.baseline_recommendations(train), test, label="baseline")
    text = ev.report([result])
    assert text.startswith("[baseline] hit rate")
