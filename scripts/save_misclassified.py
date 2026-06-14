# scripts/save_misclassified.py
import os
import shutil
import pandas as pd
import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_csv", default="evaluation/test_predictions.csv")
    p.add_argument("--out_dir", default="evaluation/misclassified")
    p.add_argument("--max_per_class", type=int, default=20)
    args = p.parse_args()

    df = pd.read_csv(args.pred_csv)
    # mark misclassified rows
    mis = df[df['label'] != df['pred_label']].copy()
    if mis.empty:
        print("No misclassifications found.")
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts = {}
    for _, row in mis.iterrows():
        true = row['label']
        pred = row['pred_label']
        src = Path(row['filepath'])
        key = f"{true}_as_{pred}"
        counts.setdefault(key, 0)
        if counts[key] >= args.max_per_class:
            continue
        counts[key] += 1
        dest_dir = out / key
        dest_dir.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy(src, dest_dir / src.name)
        except Exception as e:
            print(f"failed to copy {src}: {e}")

    print(f"Saved misclassified examples into {out.resolve()}")
    print("Counts per error type:", counts)

if __name__ == "__main__":
    main()
