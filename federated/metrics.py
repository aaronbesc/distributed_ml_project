"""Metrics computed from the per-round accuracy/loss traces."""

import numpy as np


def convergence_round(accuracies, target):
    """First 1-indexed round where accuracy >= target, else None."""
    for i, acc in enumerate(accuracies):
        if acc >= target:
            return i + 1
    return None


def compute_metrics(accuracies, losses, target_accuracy, seed, alpha, model_name):
    accs = np.array(accuracies, dtype=float)
    conv_round = convergence_round(accuracies, target_accuracy)
    num_rounds = len(accs)

    auc = float(np.trapz(accs, dx=1) / num_rounds)
    final_acc = float(accs[-1])
    variance = float(np.var(accs))

    # Composite stability score: higher final accuracy, faster convergence, lower variance.
    speed = 1.0 - (conv_round - 1) / num_rounds if conv_round is not None else 0.0
    norm_var = max(0.0, 1.0 - variance / 0.083)
    stability = float((final_acc * speed * norm_var) ** (1 / 3))

    return {
        "seed": seed,
        "alpha": alpha,
        "model": model_name,
        "final_accuracy": round(final_acc, 6),
        "accuracy_variance": round(variance, 8),
        "convergence_round": conv_round,
        "auc_accuracy": round(auc, 6),
        "stability_index": round(stability, 6),
        "mean_loss_final": round(float(losses[-1]), 6),
        "num_rounds": num_rounds,
    }


def build_round_records(round_accs, round_losses, mean_client_losses, mean_drifts,
                        seed, alpha, model_name):
    records = []
    for r, (acc, loss, cl, drift) in enumerate(
        zip(round_accs, round_losses, mean_client_losses, mean_drifts), start=1
    ):
        records.append({
            "round": r,
            "global_test_acc": round(acc, 6),
            "global_test_loss": round(loss, 6),
            "mean_client_loss": round(cl, 6),
            "mean_drift_norm": round(drift, 6),
            "seed": seed,
            "alpha": alpha,
            "model": model_name,
        })
    return records
