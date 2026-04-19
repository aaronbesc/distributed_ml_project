"""Aggregate per-seed summary CSVs into mean/std/CI tables."""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
import numpy as np
import pandas as pd
from federated import config


def ci95(x: pd.Series) -> float:
    if len(x) < 2:
        return float("nan")
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def aggregate_summary(model_name: str):
    proc_dir = Path("results/processed")
    src = proc_dir / f"summary_{model_name}.csv"
    if not src.exists():
        print(f"[WARN] {src} not found — run run_experiments.py first")
        return

    df = pd.read_csv(src)
    numeric_cols = [
        "final_accuracy", "accuracy_variance", "convergence_round",
        "auc_accuracy", "stability_index", "mean_loss_final",
        "mean_pairwise_jsd", "mean_effective_classes",
    ]

    rows = []
    for alpha, grp in df.groupby("alpha"):
        row = {"alpha": alpha, "n_seeds": len(grp)}
        for col in numeric_cols:
            if col in grp.columns:
                row[f"{col}_mean"] = grp[col].mean()
                row[f"{col}_std"] = grp[col].std(ddof=1)
                row[f"{col}_ci95"] = ci95(grp[col])
        rows.append(row)

    agg = pd.DataFrame(rows).sort_values("alpha")
    out_path = proc_dir / f"summary_{model_name}_aggregated.csv"
    agg.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, choices=["logreg", "cnn"])
    args = parser.parse_args()
    models = [args.model] if args.model else config.MODELS
    for m in models:
        print(f"\n--- {m} ---")
        aggregate_summary(m)


if __name__ == "__main__":
    main()
