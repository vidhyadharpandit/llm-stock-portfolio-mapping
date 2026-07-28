"""
CLI entry point.

    python main.py                                    # uses sample_data/sample_investor_profile.json
    python main.py --profile my_profile.json
    python main.py --profile my_profile.json --out result.json

Prints the final portfolio narrative to stdout and writes the full
decision trail (themes, shortlisted companies, every quant/sentiment/
critic decision, and the narrative) to a JSON file.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from coordinator import Coordinator

logger = logging.getLogger("main")


def load_profile(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Run the multi-agent Indian stock advisory pipeline.")
    parser.add_argument("--profile", default="sample_data/sample_investor_profile.json",
                         help="Path to an investor profile JSON file.")
    parser.add_argument("--out", default="pipeline_result.json",
                         help="Where to write the full decision trail + narrative.")
    args = parser.parse_args()

    try:
        investor_profile = load_profile(args.profile)
    except FileNotFoundError:
        logger.error("Profile file not found: %s", args.profile)
        sys.exit(1)

    coordinator = Coordinator()
    result = coordinator.run_pipeline(investor_profile)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    print("\n=== PORTFOLIO NARRATIVE ===\n")
    print(result["narrative"]["summary"])
    print()
    for bucket in result["narrative"]["allocation_buckets"]:
        print(f"- {bucket['label']} ({bucket['weight_pct']}%): {', '.join(bucket['tickers'])}")
        print(f"  {bucket['reasoning']}")
    print(f"\nFull run detail written to {args.out} (run_id: {result['run_id']})")


if __name__ == "__main__":
    main()
