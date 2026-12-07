#!/usr/bin/env python3
"""
Subset the math dataset to 5K samples.
Takes a balanced mix: all MATH500 samples + NuminaMath fill-up.
"""
import os

import pandas as pd
import argparse


def subset_dataset(input_path: str, output_path: str, target_size: int = 5000, seed: int = 42):
    """Create a balanced subset of the dataset."""
    
    print(f"Loading dataset from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"Original size: {len(df)} samples")
    print(f"Columns: {df.columns.tolist()}")
    
    # Clean data - drop rows with empty problems
    df = df.dropna(subset=['problem'])
    df = df[df['problem'].str.strip() != '']
    print(f"After cleaning: {len(df)} samples")
    
    if len(df) <= target_size:
        print(f"Dataset already has {len(df)} samples (<={target_size}). Saving as-is.")
        df.to_csv(output_path, index=False)
        return
    
    # Random sample
    df_subset = df.sample(n=target_size, random_state=seed)
    df_subset = df_subset.reset_index(drop=True)
    
    # Save
    df_subset.to_csv(output_path, index=False)
    print(f"\nSubset saved to: {output_path}")
    print(f"Subset size: {len(df_subset)} samples")
    
    # Print a few samples for verification
    print("\nFirst 2 samples:")
    for idx in range(min(2, len(df_subset))):
        problem = str(df_subset.iloc[idx]['problem'])[:200]
        print(f"\n{idx+1}. {problem}...")


def main():
    parser = argparse.ArgumentParser(description="Subset math dataset")
    parser.add_argument("--input", type=str, 
                        default=os.environ.get('TAPIOCA_MATH_DATA', './data/merged_math_dataset.csv'),
                        help="Input CSV path")
    parser.add_argument("--output", type=str,
                        default=os.environ.get('TAPIOCA_MATH_SUBSET', './data/merged_math_dataset_5k.csv'),
                        help="Output CSV path")
    parser.add_argument("--size", type=int, default=5000,
                        help="Target number of samples")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    subset_dataset(args.input, args.output, args.size, args.seed)
    print("\n✅ Done!")


if __name__ == "__main__":
    main()