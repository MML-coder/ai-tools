#!/usr/bin/env python3
"""
Preprocess SPEED-Bench dataset for GuideLLM.

Flattens the `turns` column (list[string]) into a single `prompt` string,
filters out placeholder entries, and splits into per-category JSONL files.

Usage:
  python3 preprocess_speedbench.py --config qualitative --output-dir /tmp/speed-bench-processed
  python3 preprocess_speedbench.py --config throughput_1k --output-dir /tmp/speed-bench-processed
  python3 preprocess_speedbench.py --config all --output-dir /tmp/speed-bench-processed
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

PLACEHOLDER_MARKER = "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE"

ALL_CONFIGS = [
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
]


def flatten_turns(turns: list) -> str:
    """Concatenate list of turn strings into a single prompt."""
    return "\n".join(turns)


def is_placeholder(turns: list) -> bool:
    """Check if any turn contains the placeholder marker."""
    return any(PLACEHOLDER_MARKER in t for t in turns)


def process_config(config: str, output_dir: str) -> dict:
    """Process a single SPEED-Bench config and write per-category JSONL files."""
    from datasets import load_dataset

    print(f"\n{'=' * 60}")
    print(f"Processing config: {config}")
    print(f"{'=' * 60}")

    ds = load_dataset("nvidia/SPEED-Bench", config, split="test")
    print(f"Total samples: {len(ds)}")

    config_dir = os.path.join(output_dir, config)
    os.makedirs(config_dir, exist_ok=True)

    categories = Counter(s["category"] for s in ds)
    stats = {"config": config, "total": len(ds), "categories": {}}

    all_valid = []
    category_samples = {}

    for sample in ds:
        turns = sample.get("turns", [])
        if not turns or is_placeholder(turns):
            continue

        prompt = flatten_turns(turns)
        cat = sample["category"]

        row = {
            "prompt": prompt,
            "category": cat,
        }

        all_valid.append(row)
        category_samples.setdefault(cat, []).append(row)

    # Write combined file (all categories)
    all_path = os.path.join(config_dir, "all.jsonl")
    with open(all_path, "w") as f:
        for row in all_valid:
            f.write(json.dumps(row) + "\n")
    print(f"\n  all.jsonl: {len(all_valid)} samples")

    # Write per-category files
    for cat in sorted(category_samples.keys()):
        samples = category_samples[cat]
        cat_path = os.path.join(config_dir, f"{cat}.jsonl")
        with open(cat_path, "w") as f:
            for row in samples:
                f.write(json.dumps(row) + "\n")

        total_in_cat = categories[cat]
        valid_in_cat = len(samples)
        placeholder_count = total_in_cat - valid_in_cat
        print(f"  {cat}.jsonl: {valid_in_cat}/{total_in_cat} valid ({placeholder_count} placeholders)")
        stats["categories"][cat] = {
            "total": total_in_cat,
            "valid": valid_in_cat,
            "placeholders": placeholder_count,
        }

    stats["total_valid"] = len(all_valid)
    stats["total_placeholders"] = len(ds) - len(all_valid)

    # Write stats
    stats_path = os.path.join(config_dir, "stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n  Total valid: {len(all_valid)}/{len(ds)}")
    print(f"  Output dir: {config_dir}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SPEED-Bench for GuideLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --config qualitative --output-dir /tmp/speed-bench-processed
  %(prog)s --config throughput_1k --output-dir /tmp/speed-bench-processed
  %(prog)s --config all --output-dir /tmp/speed-bench-processed
        """,
    )

    parser.add_argument(
        "--config",
        default="qualitative",
        help="SPEED-Bench config to process (qualitative, throughput_1k, ..., or 'all')",
    )

    parser.add_argument(
        "--output-dir",
        default="/tmp/speed-bench-processed",
        help="Output directory for processed JSONL files (default: /tmp/speed-bench-processed)",
    )

    args = parser.parse_args()

    configs = ALL_CONFIGS if args.config == "all" else [args.config]

    all_stats = []
    for cfg in configs:
        stats = process_config(cfg, args.output_dir)
        all_stats.append(stats)

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for s in all_stats:
        print(f"  {s['config']}: {s['total_valid']}/{s['total']} valid")

    print(f"\nOutput directory: {args.output_dir}")
    print("Files are ready for GuideLLM: --data <path>/<category>.jsonl")


if __name__ == "__main__":
    main()
