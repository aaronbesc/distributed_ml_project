# Federated Learning under Non-IID Heterogeneity

Course project: measuring how FedAvg convergence degrades under controlled
non-IID client heterogeneity on MNIST.

- **Dataset:** MNIST
- **Models:** Logistic Regression, Small CNN
- **Algorithm:** FedAvg (10 clients, full participation)
- **Heterogeneity control:** Dirichlet concentration parameter α
- **Seeds:** 3 per configuration

## Repository layout

```
federated/          FedAvg simulator (data, client, server, models, metrics)
figures.py          Plot generation
summarize.py        Aggregate per-seed CSVs into mean/std/CI summaries
run_experiments.py  Run the full (model, alpha, seed) sweep
run_all.py          Sweep + summarize + plot in one command
smoke_test.py       Quick end-to-end sanity check
fill_table.py       Inject numeric results into report.tex
requirements.txt    Python dependencies
project_proposal.tex, report.tex   Written deliverables
results/            Output CSVs and figures
```

## How to run

```bash
pip install -r requirements.txt

# Quick sanity check (5 rounds, 1 config):
python smoke_test.py

# Full pipeline (runs the whole sweep, summarizes, generates figures):
python run_all.py
```

Outputs are written to `results/raw/`, `results/processed/`,
and `results/figures/`.

## Configuration

All hyperparameters and the α sweep are defined in `federated/config.py`.
Only α varies across runs; everything else is held constant.
