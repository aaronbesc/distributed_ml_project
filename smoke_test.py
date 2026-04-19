"""Quick end-to-end check: 5 rounds of LogReg on MNIST with alpha=1.0."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
from federated import config
from federated.experiment import run_experiment

ROUNDS = 5
ALPHA = 1.0
SEED = 42
MODEL = "logreg"

config.HYPERPARAMS["num_rounds"] = ROUNDS

print("=" * 60)
print("Smoke test - FedAvg / LogReg / MNIST")
print(f"  alpha={ALPHA}  seed={SEED}  rounds={ROUNDS}")
print("=" * 60)

rounds_df, summary_df, part_info = run_experiment(
    model_name=MODEL, alpha=ALPHA, seed=SEED, data_dir="./data", verbose=True,
)

print("\n--- Per-round results ---")
print(rounds_df.to_string(index=False))
print("\n--- Summary ---")
print(summary_df.to_string(index=False))
print("\n--- Partition stats ---")
for k, v in part_info.items():
    print(f"  {k}: {v}")

out = Path("smoke_test_output")
out.mkdir(exist_ok=True)
rounds_df.to_csv(out / "rounds.csv", index=False)
summary_df.to_csv(out / "summary.csv", index=False)
print("\nSmoke test passed. Outputs in smoke_test_output/")
