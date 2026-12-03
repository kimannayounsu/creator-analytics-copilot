"""Command-line entry point: summarize, recommend, evaluate."""

from __future__ import annotations

import argparse
import json
import sys

from . import evaluate as ev
from .ingest import load_all
from .metrics import add_metrics, summarize
from .recommend import DEFAULT_MODEL, build_prompt, generate


def _load(args) -> "object":
    return add_metrics(load_all(args.instagram, args.youtube))


def cmd_summarize(args) -> int:
    print(json.dumps(summarize(_load(args)), indent=2))
    return 0


def cmd_recommend(args) -> int:
    summary = summarize(_load(args))
    if args.dry_run:
        print(build_prompt(summary, args.max_recs))
        return 0
    recs = generate(summary, model=args.model, max_recs=args.max_recs)
    print(json.dumps([r.to_dict() for r in recs], indent=2))
    return 0


def cmd_evaluate(args) -> int:
    df = _load(args)
    train, test = ev.time_split(df, args.test_fraction)
    print(f"train: {len(train)} posts, test: {len(test)} posts\n")

    results = [ev.score(ev.baseline_recommendations(train), test, label="baseline")]
    if not args.dry_run:
        recs = generate(summarize(train), model=args.model, max_recs=args.max_recs)
        results.append(ev.score(recs, test, label=args.model))
    print(ev.report(results))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="copilot", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--instagram", help="Instagram insights CSV export")
        p.add_argument("--youtube", help="YouTube Studio analytics CSV export")

    p = sub.add_parser("summarize", help="Print the engagement summary as JSON")
    add_common(p)
    p.set_defaults(func=cmd_summarize)

    for name, func, helptext in [
        ("recommend", cmd_recommend, "Get posting recommendations from Claude"),
        ("evaluate", cmd_evaluate, "Score recommendations on a held-out time window"),
    ]:
        p = sub.add_parser(name, help=helptext)
        add_common(p)
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--max-recs", type=int, default=5)
        p.add_argument("--dry-run", action="store_true", help="Skip the API call")
        if name == "evaluate":
            p.add_argument("--test-fraction", type=float, default=0.3)
        p.set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not (args.instagram or args.youtube):
        print("Pass --instagram and/or --youtube.", file=sys.stderr)
        return 2
    return args.func(args)
