"""Generate the figures used in the report."""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from federated import config

plt.rcParams.update({
    "font.family":     "serif",
    "font.size":       11,
    "axes.titlesize":  12,
    "axes.labelsize":  11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi":      150,
    "lines.linewidth": 1.6,
    "axes.grid":       True,
    "grid.alpha":      0.3,
})

ALPHA_CMAP = cm.get_cmap("plasma", len(config.ALPHA_VALUES))


def alpha_color(alpha):
    idx = config.ALPHA_VALUES.index(alpha) if alpha in config.ALPHA_VALUES else 0
    return ALPHA_CMAP(idx / max(len(config.ALPHA_VALUES) - 1, 1))


def alpha_tag(alpha: float) -> str:
    return f"{alpha:.4f}".rstrip("0").rstrip(".")


def load_raw_rounds(model_name: str) -> pd.DataFrame:
    parts = []
    raw_base = Path(f"results/raw/{model_name}")
    if not raw_base.exists():
        return pd.DataFrame()
    for alpha in config.ALPHA_VALUES:
        adir = raw_base / f"alpha_{alpha_tag(alpha)}"
        if not adir.exists():
            continue
        for csv_path in sorted(adir.glob("seed_*.csv")):
            parts.append(pd.read_csv(csv_path))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def mean_over_seeds(rounds_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    sub = rounds_df[rounds_df["alpha"] == alpha]
    return sub.groupby("round").mean(numeric_only=True).reset_index()


def fig_accuracy_vs_rounds(model_name, rounds_df, fig_dir):
    if rounds_df.empty:
        print(f"[SKIP] no round data for {model_name}")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for alpha in config.ALPHA_VALUES:
        grp = mean_over_seeds(rounds_df, alpha)
        if grp.empty:
            continue
        ax.plot(grp["round"], grp["global_test_acc"],
                color=alpha_color(alpha), label=f"α={alpha}")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Global Test Accuracy")
    ax.set_title(f"Accuracy vs. Rounds — {model_name.upper()}")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", ncol=2, framealpha=0.8)
    fig.tight_layout()
    out = fig_dir / f"accuracy_vs_rounds_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_final_accuracy_vs_alpha(model_name, agg_df, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(agg_df["alpha"], agg_df["final_accuracy_mean"],
                yerr=agg_df["final_accuracy_ci95"],
                fmt="o-", capsize=4, color="#2c7bb6", label="Mean ± 95% CI")
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet α  (log scale)")
    ax.set_ylabel("Final Test Accuracy")
    ax.set_title(f"Final Accuracy vs. α — {model_name.upper()}")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    out = fig_dir / f"final_accuracy_vs_alpha_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_convergence_round_vs_alpha(model_name, agg_df, fig_dir):
    df = agg_df.dropna(subset=["convergence_round_mean"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(df["alpha"], df["convergence_round_mean"],
                yerr=df["convergence_round_ci95"],
                fmt="s-", capsize=4, color="#d7191c", label="Mean ± 95% CI")
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet α  (log scale)")
    ax.set_ylabel("Convergence Round")
    ax.set_title(f"Convergence Speed vs. α — {model_name.upper()}")
    ax.legend()
    fig.tight_layout()
    out = fig_dir / f"convergence_round_vs_alpha_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_variance_vs_alpha(model_name, agg_df, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(agg_df["alpha"], agg_df["accuracy_variance_mean"],
                yerr=agg_df["accuracy_variance_ci95"],
                fmt="^-", capsize=4, color="#1a9641", label="Mean ± 95% CI")
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet α  (log scale)")
    ax.set_ylabel("Accuracy Variance (across rounds)")
    ax.set_title(f"Round-Level Variance vs. α — {model_name.upper()}")
    ax.legend()
    fig.tight_layout()
    out = fig_dir / f"variance_vs_alpha_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_jsd_vs_alpha(model_name, agg_df, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(agg_df["alpha"], agg_df["mean_pairwise_jsd_mean"],
            "D-", color="#984ea3", label="Mean Pairwise JSD")
    ax.fill_between(
        agg_df["alpha"],
        agg_df["mean_pairwise_jsd_mean"] - agg_df["mean_pairwise_jsd_ci95"],
        agg_df["mean_pairwise_jsd_mean"] + agg_df["mean_pairwise_jsd_ci95"],
        alpha=0.25, color="#984ea3",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet α  (log scale)")
    ax.set_ylabel("Mean Pairwise JSD")
    ax.set_title(f"Distribution Heterogeneity vs. α — {model_name.upper()}")
    ax.legend()
    fig.tight_layout()
    out = fig_dir / f"jsd_vs_alpha_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_stability_vs_alpha(model_name, agg_df, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(agg_df["alpha"], agg_df["stability_index_mean"],
            "o-", color="#ff7f00", label="Stability Index")
    ax.fill_between(
        agg_df["alpha"],
        agg_df["stability_index_mean"] - agg_df["stability_index_ci95"],
        agg_df["stability_index_mean"] + agg_df["stability_index_ci95"],
        alpha=0.25, color="#ff7f00",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Dirichlet α  (log scale)")
    ax.set_ylabel("Stability Index  [0, 1]")
    ax.set_title(f"Composite Stability vs. α — {model_name.upper()}")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    out = fig_dir / f"stability_vs_alpha_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def fig_drift_vs_rounds(model_name, rounds_df, fig_dir):
    if rounds_df.empty or "mean_drift_norm" not in rounds_df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for alpha in config.ALPHA_VALUES:
        grp = mean_over_seeds(rounds_df, alpha)
        if grp.empty:
            continue
        ax.plot(grp["round"], grp["mean_drift_norm"],
                color=alpha_color(alpha), label=f"α={alpha}")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Mean Client Drift (L₂)")
    ax.set_title(f"Client Drift vs. Rounds — {model_name.upper()}")
    ax.legend(loc="upper right", ncol=2, framealpha=0.8)
    fig.tight_layout()
    out = fig_dir / f"drift_vs_rounds_{model_name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def generate_all_figures(model_name: str):
    fig_dir = Path("results/figures")
    proc_dir = Path("results/processed")
    fig_dir.mkdir(parents=True, exist_ok=True)

    agg_path = proc_dir / f"summary_{model_name}_aggregated.csv"
    if not agg_path.exists():
        print(f"[WARN] {agg_path} missing — run summarize.py first")
        return

    agg_df = pd.read_csv(agg_path).sort_values("alpha")
    rounds_df = load_raw_rounds(model_name)

    print(f"\n-- Generating figures for {model_name} --")
    fig_accuracy_vs_rounds(model_name, rounds_df, fig_dir)
    fig_final_accuracy_vs_alpha(model_name, agg_df, fig_dir)
    fig_convergence_round_vs_alpha(model_name, agg_df, fig_dir)
    fig_variance_vs_alpha(model_name, agg_df, fig_dir)
    fig_jsd_vs_alpha(model_name, agg_df, fig_dir)
    fig_stability_vs_alpha(model_name, agg_df, fig_dir)
    fig_drift_vs_rounds(model_name, rounds_df, fig_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, choices=["logreg", "cnn"])
    args = parser.parse_args()
    models = [args.model] if args.model else config.MODELS
    for m in models:
        generate_all_figures(m)
    print("\nDone.")


if __name__ == "__main__":
    main()
