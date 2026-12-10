"""Command line: `ss report <topic>` rebuilds that topic's charts and docs/data JSON."""

import argparse
from pathlib import Path

from ss import report

TOPICS = {str(n): getattr(report, f"topic{n}") for n in range(1, 7) if hasattr(report, f"topic{n}")}


def main() -> None:
    parser = argparse.ArgumentParser(prog="ss")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="rebuild one topic's charts and numbers")
    rep.add_argument("topic", choices=sorted(TOPICS))
    rep.add_argument("--out", type=Path, default=Path("docs"))
    rep.add_argument("--no-gif", action="store_true", help="PNG only (faster)")
    args = parser.parse_args()
    TOPICS[args.topic](args.out, animate=not args.no_gif)
    print(f"wrote {args.out}/img and {args.out}/data for topic {args.topic}")
