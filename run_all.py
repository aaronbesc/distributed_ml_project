"""Run the full sweep, aggregate summaries, and generate all figures."""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
import pandas as pd
from federated import config
from federated.experiment import run_experiment

import summarize as S
import figures as F


def alpha_tag(a):
    return f"{a:.4f}".rstrip("0").rstrip(".")


def main():
    t_start = time.time()
    total = len(config.MODELS) * len(config.ALPHA_VALUES) * len(config.SEEDS)
    run_idx = 0

    for model_name in config.MODELS:
        all_summaries = []
        for alpha in config.ALPHA_VALUES:
            for seed in config.SEEDS:
                run_idx += 1
                elapsed = time.time() - t_start
                print(f"\n[{run_idx}/{total}] {model_name}  alpha={alpha}  seed={seed}  "
                      f"(elapsed {elapsed/60:.1f}min)")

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
        print(f"\nSaved: results/processed/summary_{model_name}.csv  ({len(combined)} rows)")

        S.aggregate_summary(model_name)
        F.generate_all_figures(model_name)

    print(f"\nAll done in {(time.time() - t_start) / 60:.1f} min.")


if __name__ == "__main__":
    main()
