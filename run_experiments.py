"""Run the full (model, alpha, seed) sweep. Saves per-round CSVs and per-model summaries."""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
import pandas as pd
from federated import config
from federated.experiment import run_experiment


def alpha_tag(alpha: float) -> str:
    return f"{alpha:.4f}".rstrip("0").rstrip(".")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, choices=["logreg", "cnn"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = [args.model] if args.model else config.MODELS
    alphas = config.ALPHA_VALUES
    seeds = config.SEEDS
    total = len(models) * len(alphas) * len(seeds)

    print(f"Sweep plan: {len(models)} model(s) x {len(alphas)} alpha(s) x {len(seeds)} seed(s) = {total} runs")
    print(f"Rounds per run: {config.HYPERPARAMS['num_rounds']}")
    if args.dry_run:
        for m in models:
            for a in alphas:
                for s in seeds:
                    print(f"  {m}  alpha={a}  seed={s}")
        return

    run_idx = 0
    for model_name in models:
        all_summaries = []
        for alpha in alphas:
            for seed in seeds:
                run_idx += 1
                print(f"\n[{run_idx}/{total}] model={model_name}  alpha={alpha}  seed={seed}")
                rounds_df, summary_df, _ = run_experiment(
                    model_name=model_name, alpha=alpha, seed=seed,
                    data_dir="./data", verbose=True,
                )
                raw_dir = Path(f"results/raw/{model_name}/alpha_{alpha_tag(alpha)}")
                raw_dir.mkdir(parents=True, exist_ok=True)
                rounds_df.to_csv(raw_dir / f"seed_{seed}.csv", index=False)
                all_summaries.append(summary_df)

        proc_dir = Path("results/processed")
        proc_dir.mkdir(parents=True, exist_ok=True)
        combined = pd.concat(all_summaries, ignore_index=True)
        combined.to_csv(proc_dir / f"summary_{model_name}.csv", index=False)
        print(f"\nSaved summary: results/processed/summary_{model_name}.csv  ({len(combined)} rows)")

    print("\nDone.")


if __name__ == "__main__":
    main()
