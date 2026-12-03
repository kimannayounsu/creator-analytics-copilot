"""Ask Claude for posting recommendations that can be tested later.

Each recommendation names one dimension (format, weekday, or hour_bucket)
and one value. Keeping them that concrete is what makes them checkable
against future posts in evaluate.py.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

from .metrics import DIMENSIONS

DEFAULT_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")

PROMPT_TEMPLATE = """You are helping a beauty and lifestyle creator decide what to post next.

Here is a summary of their recent performance. Engagement rate (er) is
(likes + comments + shares + saves) / views.

{summary}

Give up to {max_recs} recommendations. Each one must pick exactly one
dimension from {dimensions} and one value that appears in the summary for
that dimension. Prefer values backed by more posts. Do not invent values.

Reply with only a JSON array, no other text, in this shape:
[{{"dimension": "format", "value": "reel", "rationale": "one sentence"}}]
"""


@dataclass
class Recommendation:
    dimension: str
    value: str
    rationale: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def build_prompt(summary: dict, max_recs: int = 5) -> str:
    return PROMPT_TEMPLATE.format(
        summary=json.dumps(summary, indent=2),
        max_recs=max_recs,
        dimensions=", ".join(DIMENSIONS),
    )


def parse_recommendations(text: str, allowed_values: dict[str, set[str]] | None = None) -> list[Recommendation]:
    """Pull the JSON array out of a model reply and keep only valid items."""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    recs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        dimension = str(item.get("dimension", "")).strip().lower()
        value = str(item.get("value", "")).strip().lower()
        if dimension not in DIMENSIONS or not value:
            continue
        if allowed_values is not None and value not in allowed_values.get(dimension, set()):
            continue
        recs.append(Recommendation(dimension, value, str(item.get("rationale", "")).strip()))
    return recs


def allowed_values_from(summary: dict) -> dict[str, set[str]]:
    return {
        dim: {str(row["value"]).lower() for row in rows}
        for dim, rows in summary["breakdowns"].items()
    }


def generate(summary: dict, client=None, model: str = DEFAULT_MODEL, max_recs: int = 5) -> list[Recommendation]:
    """Call the Claude API and return validated recommendations."""
    if client is None:
        import anthropic

        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": build_prompt(summary, max_recs)}],
    )
    text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    return parse_recommendations(text, allowed_values_from(summary))[:max_recs]
