#!/usr/bin/env python3
"""
Analyze parquet dataset distribution and ordering.
"""

import argparse
import json
import pandas as pd
import numpy as np
from pathlib import Path

def analyze_parquet_distribution(parquet_path: str):
    """Analyze the distribution and ordering of samples in parquet file."""

    print("=" * 80)
    print(f"Analyzing: {parquet_path}")
    print("=" * 80)

    # Load the parquet file
    df = pd.read_parquet(parquet_path)

    print(f"\n📊 BASIC INFO")
    print(f"{'Total samples:':<30} {len(df):,}")
    print(f"{'Columns:':<30} {list(df.columns)}")
    print(f"{'Datasets:':<30} {df['dataset'].unique().tolist()}")

    # Analyze token distribution
    print(f"\n📈 TOKEN LENGTH DISTRIBUTION")
    print(f"\n{df['num_tokens'].describe()}")

    # Distribution by ranges
    print(f"\n📊 DISTRIBUTION BY RANGES")
    ranges = [
        (0, 1000, "0-1K"),
        (1000, 2000, "1K-2K"),
        (2000, 4000, "2K-4K"),
        (4000, 6000, "4K-6K"),
        (6000, 8000, "6K-8K"),
        (8000, 10000, "8K-10K"),
        (10000, float('inf'), "10K+")
    ]

    total = len(df)
    for min_tok, max_tok, label in ranges:
        count = len(df[(df['num_tokens'] >= min_tok) & (df['num_tokens'] < max_tok)])
        pct = (count / total) * 100
        print(f"  {label:<10} {count:>6,} samples ({pct:>5.1f}%)")

    # Check if samples are ordered
    print(f"\n🔍 ORDERING ANALYSIS")

    # Check if sorted by num_tokens
    is_sorted_asc = df['num_tokens'].is_monotonic_increasing
    is_sorted_desc = df['num_tokens'].is_monotonic_decreasing

    print(f"{'Sorted ascending (by num_tokens):':<35} {is_sorted_asc}")
    print(f"{'Sorted descending (by num_tokens):':<35} {is_sorted_desc}")

    # Show first 10 and last 10 token counts
    print(f"\n📋 FIRST 10 SAMPLES (token counts):")
    print(df['num_tokens'].head(10).tolist())

    print(f"\n📋 LAST 10 SAMPLES (token counts):")
    print(df['num_tokens'].tail(10).tolist())

    # Calculate differences to see if there's a pattern
    token_diffs = df['num_tokens'].diff().dropna()

    print(f"\n📊 TOKEN LENGTH CHANGES")
    print(f"{'Always increasing:':<35} {(token_diffs > 0).all()}")
    print(f"{'Always decreasing:':<35} {(token_diffs < 0).all()}")
    print(f"{'Mixed (random-ish):':<35} {not ((token_diffs > 0).all() or (token_diffs < 0).all())}")

    # Show some statistics about the differences
    if not is_sorted_asc and not is_sorted_desc:
        print(f"\n{'Mean absolute difference:':<35} {token_diffs.abs().mean():.2f}")
        print(f"{'Std of differences:':<35} {token_diffs.std():.2f}")

    # Show a sample of data
    print(f"\n📄 SAMPLE RECORDS (first 3):")
    print("=" * 80)
    for idx in range(min(3, len(df))):
        row = df.iloc[idx]
        print(f"\nSample {idx + 1}:")
        print(f"  Dataset:      {row['dataset']}")
        print(f"  Input tokens: {row['num_tokens']}")
        print(f"  Prompt:       {row['prompt'][:100]}...")
        print(f"  Text input:   {row['text_input'][:150]}...")

    # Show distribution visualization (text-based)
    print(f"\n📊 VISUAL DISTRIBUTION (histogram)")
    print("=" * 80)

    # Create histogram bins
    bins = [0, 1000, 2000, 4000, 6000, 8000, 10000, 16000]
    hist, bin_edges = np.histogram(df['num_tokens'], bins=bins)

    max_count = hist.max()
    bar_width = 50

    for i, count in enumerate(hist):
        label = f"{int(bin_edges[i])}-{int(bin_edges[i+1])}"
        bar_len = int((count / max_count) * bar_width) if max_count > 0 else 0
        bar = "█" * bar_len
        print(f"{label:<12} {bar} {count:>6,}")

    print("=" * 80)

    # Check for specific token length patterns
    print(f"\n🎯 SPECIFIC TOKEN LENGTH TARGETS")
    targets = [512, 1000, 2048, 4096, 8192]
    for target in targets:
        exact = len(df[df['num_tokens'] == target])
        within_50 = len(df[(df['num_tokens'] >= target - 50) & (df['num_tokens'] <= target + 50)])
        print(f"  ~{target} tokens: {exact:>4} exact, {within_50:>4} within ±50 tokens")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze parquet dataset distribution and ordering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a parquet file
  %(prog)s dataset.parquet

  # Analyze and save to JSON
  %(prog)s /path/to/perf_eval_ref.parquet --output-json output.json

  # With full paths
  %(prog)s /Users/user/rhoai-install-stuff/real_datasets/gpt-oss/perf/perf_eval_ref.parquet --output-json /tmp/dataset.json
        """
    )

    parser.add_argument(
        "parquet_path",
        help="Path to the parquet file to analyze"
    )

    parser.add_argument(
        "--output-json",
        metavar="FILE",
        help="Save the dataset to JSON format at the specified path"
    )

    args = parser.parse_args()
    parquet_path = args.parquet_path

    if not Path(parquet_path).exists():
        print(f"❌ File not found: {parquet_path}")
        exit(1)

    df = analyze_parquet_distribution(parquet_path)

    print(f"\n✅ Analysis complete!")
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

    # Save to JSON if requested
    if args.output_json:
        output_path = Path(args.output_json)
        print(f"\n💾 Saving dataset to JSON: {output_path}")

        # Use pandas to_json which handles numpy types properly
        df.to_json(output_path, orient='records', indent=2)

        file_size_mb = output_path.stat().st_size / 1024**2
        print(f"✅ Saved {len(df):,} records to {output_path}")
        print(f"   File size: {file_size_mb:.2f} MB")
