#!/usr/bin/env python3
"""
Download CodeAlpaca dataset and convert to the format expected by finetune_code.py.

Output schema (per row):
    {
        "instruction": str,   # the coding instruction
        "input": str,         # optional context/input (may be empty)
        "output": str,        # the reference solution / response
    }

Default source: sahil2801/CodeAlpaca-20k (the original release).
Alternative:    HuggingFaceH4/CodeAlpaca_20K  (cleaned-up variant)

Usage:
    # Default: download full 20k dataset to ./data/code_alpaca_20k.json
    python download_codealpaca.py

    # Pre-subsample to 10k at download time (deterministic by seed)
    python download_codealpaca.py --max_samples 10000 --seed 42

    # Custom output path
    python download_codealpaca.py --output_path ./data/code_alpaca_10k.json --max_samples 10000

    # Use the cleaned variant
    python download_codealpaca.py --hf_dataset HuggingFaceH4/CodeAlpaca_20K
"""

import os
import json
import argparse
from typing import Optional

# HF cache redirection — must run before `datasets` is imported
_cli_cache_dir = None
import sys as _sys
for i, a in enumerate(_sys.argv):
    if a == "--cache_dir" and i + 1 < len(_sys.argv):
        _cli_cache_dir = _sys.argv[i + 1]
        break
    if a.startswith("--cache_dir="):
        _cli_cache_dir = a.split("=", 1)[1]
        break

if _cli_cache_dir:
    os.makedirs(_cli_cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = _cli_cache_dir
    os.environ["HF_DATASETS_CACHE"] = os.path.join(_cli_cache_dir, "datasets")
    os.environ["HF_HUB_CACHE"] = os.path.join(_cli_cache_dir, "hub")
    os.environ["TRANSFORMERS_CACHE"] = os.path.join(_cli_cache_dir, "transformers")
    for _p in (os.environ["HF_DATASETS_CACHE"],
               os.environ["HF_HUB_CACHE"],
               os.environ["TRANSFORMERS_CACHE"]):
        os.makedirs(_p, exist_ok=True)
    print(f"HF cache redirected to: {_cli_cache_dir}")

import pandas as pd
from datasets import load_dataset


# Common alias mapping — different CodeAlpaca mirrors use slightly different keys
COLUMN_ALIASES = {
    "instruction": ["instruction", "prompt", "question"],
    "input":       ["input", "context", "input_text"],
    "output":      ["output", "response", "completion", "answer", "solution"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to the canonical {instruction, input, output} schema."""
    cols_lower = {c.lower(): c for c in df.columns}
    rename_map = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for a in aliases:
            if a in cols_lower and cols_lower[a] != canonical:
                rename_map[cols_lower[a]] = canonical
                break
    if rename_map:
        df = df.rename(columns=rename_map)
        print(f"Renamed columns: {rename_map}")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download CodeAlpaca and save in {instruction, input, output} format"
    )
    parser.add_argument("--hf_dataset", type=str, default="sahil2801/CodeAlpaca-20k",
                        help="HuggingFace dataset id "
                             "(try 'HuggingFaceH4/CodeAlpaca_20K' for a cleaner version)")
    parser.add_argument("--split", type=str, default="train",
                        help="Dataset split to download (default: train)")
    parser.add_argument("--output_path", type=str, default="./data/code_alpaca_20k.json",
                        help="Output JSON file path")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="If set, randomly subsample to this many rows")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for subsampling (for reproducibility)")
    parser.add_argument("--format", type=str, default="json",
                        choices=["json", "jsonl", "csv", "parquet"],
                        help="Output file format (default: json)")
    parser.add_argument("--save_preview", action="store_true",
                        help="Also save a 5-row preview file for quick inspection")
                    
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Override the HuggingFace cache directory")
    args = parser.parse_args()

    print("=" * 60)
    print("CodeAlpaca Dataset Downloader")
    print("=" * 60)
    print(f"  Source:      {args.hf_dataset} (split={args.split})")
    print(f"  Output:      {args.output_path}")
    print(f"  Format:      {args.format}")
    print(f"  Max samples: {args.max_samples if args.max_samples else 'all'}")
    print(f"  Seed:        {args.seed}")
    print("=" * 60)

    # Download from the Hub
    print(f"\nDownloading {args.hf_dataset}...")
    ds = load_dataset(args.hf_dataset, split=args.split)
    df = ds.to_pandas()
    print(f"Downloaded {len(df)} rows.")
    print(f"Original columns: {df.columns.tolist()}")

    # Normalize column names
    df = normalize_columns(df)

    # Verify required columns exist
    if "instruction" not in df.columns or "output" not in df.columns:
        raise ValueError(
            f"Dataset is missing required columns. After normalization, got: "
            f"{df.columns.tolist()}. Expected at least 'instruction' and 'output'."
        )
    if "input" not in df.columns:
        df["input"] = ""
        print("Note: dataset has no 'input' column — added empty column.")

    # Keep only the canonical columns (drop anything extra)
    df = df[["instruction", "input", "output"]].copy()

    # Replace NaN with empty string (especially in `input`)
    df = df.fillna("")

    # Drop rows with empty instruction or output
    before = len(df)
    df = df[df["instruction"].astype(str).str.strip() != ""]
    df = df[df["output"].astype(str).str.strip() != ""]
    dropped = before - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} rows with empty instruction or output.")

    # Subsample (deterministic via seed)
    if args.max_samples is not None and args.max_samples > 0 and len(df) > args.max_samples:
        df = df.sample(n=args.max_samples, random_state=args.seed).reset_index(drop=True)
        print(f"Subsampled to {len(df)} rows (seed={args.seed}).")

    # Stats
    print(f"\nFinal dataset: {len(df)} rows")
    print(f"  instruction length (chars): "
          f"mean={df['instruction'].str.len().mean():.0f}, "
          f"max={df['instruction'].str.len().max()}")
    print(f"  input length (chars):       "
          f"mean={df['input'].str.len().mean():.0f}, "
          f"max={df['input'].str.len().max()}")
    print(f"  output length (chars):      "
          f"mean={df['output'].str.len().mean():.0f}, "
          f"max={df['output'].str.len().max()}")
    has_input = (df["input"].astype(str).str.strip() != "").sum()
    print(f"  rows with non-empty input:  {has_input} ({100*has_input/len(df):.1f}%)")

    # Save in requested format
    out_dir = os.path.dirname(os.path.abspath(args.output_path))
    os.makedirs(out_dir, exist_ok=True)

    if args.format == "json":
        records = df.to_dict(orient="records")
        with open(args.output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    elif args.format == "jsonl":
        with open(args.output_path, "w", encoding="utf-8") as f:
            for rec in df.to_dict(orient="records"):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elif args.format == "csv":
        df.to_csv(args.output_path, index=False)
    elif args.format == "parquet":
        df.to_parquet(args.output_path, index=False)

    file_size_mb = os.path.getsize(args.output_path) / (1024 * 1024)
    print(f"\nSaved to {args.output_path} ({file_size_mb:.2f} MB)")

    # Optional preview
    if args.save_preview:
        preview_path = os.path.splitext(args.output_path)[0] + "_preview.json"
        preview = df.head(5).to_dict(orient="records")
        with open(preview_path, "w", encoding="utf-8") as f:
            json.dump(preview, f, ensure_ascii=False, indent=2)
        print(f"Preview (5 rows) saved to {preview_path}")

    # Show a sample
    print("\n" + "=" * 60)
    print("Sample row:")
    print("=" * 60)
    sample = df.iloc[0].to_dict()
    for k, v in sample.items():
        v_str = str(v)
        if len(v_str) > 300:
            v_str = v_str[:300] + "..."
        print(f"  {k}: {v_str}")
    print("=" * 60)
    print("\nDone.")


if __name__ == "__main__":
    main()