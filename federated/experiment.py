"""One FedAvg run for a given (model, alpha, seed)."""

import random
import torch
import numpy as np
import pandas as pd

from federated import config
from federated.data import (
    load_mnist, get_test_loader, dirichlet_partition,
    make_client_loaders, partition_stats,
)
from federated.models import build_model
from federated.client import local_train
from federated.server import fedavg_aggregate, evaluate
from federated.metrics import compute_metrics, build_round_records


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_experiment(model_name, alpha, seed, data_dir="./data", verbose=True):
    """Run one full FedAvg experiment. Returns (rounds_df, summary_df, part_info)."""
    set_seed(seed)
    hp = config.HYPERPARAMS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds = load_mnist(data_dir)
    client_indices = dirichlet_partition(
        train_ds, hp["num_clients"], alpha, seed, config.NUM_CLASSES
    )
    client_loaders = make_client_loaders(train_ds, client_indices, hp["batch_size"])
    test_loader = get_test_loader(test_ds)
    part_info = partition_stats(train_ds, client_indices, config.NUM_CLASSES)

    global_model = build_model(model_name).to(device)
    target_acc = config.TARGET_ACCURACY[model_name]

    round_accs, round_losses = [], []
    client_losses_per_round, drift_norms_per_round = [], []

    for rnd in range(1, hp["num_rounds"] + 1):
        selected = list(range(hp["num_clients"]))  # full participation

        updated_states, sizes, c_losses, drifts = [], [], [], []
        for k in selected:
            sd, c_loss, drift = local_train(
                global_model,
                client_loaders[k],
                lr=hp["lr"],
                momentum=hp["momentum"],
                local_epochs=hp["local_epochs"],
                weight_decay=hp["weight_decay"],
                device=device,
            )
            updated_states.append(sd)
            sizes.append(len(client_indices[k]))
            c_losses.append(c_loss)
            drifts.append(drift)

        fedavg_aggregate(global_model, updated_states, sizes)
        acc, loss = evaluate(global_model, test_loader, device)
        round_accs.append(acc)
        round_losses.append(loss)
        client_losses_per_round.append(float(np.mean(c_losses)))
        drift_norms_per_round.append(float(np.mean(drifts)))

        if verbose and (rnd % 20 == 0 or rnd == 1):
            print(f"  [{model_name}] alpha={alpha:.3f}  seed={seed}  "
                  f"round={rnd:3d}  acc={acc:.4f}  loss={loss:.4f}")

    rounds_df = pd.DataFrame(build_round_records(
        round_accs, round_losses, client_losses_per_round, drift_norms_per_round,
        seed, alpha, model_name,
    ))

    summary_dict = compute_metrics(
        round_accs, round_losses, target_acc, seed, alpha, model_name
    )
    summary_dict.update({
        "mean_pairwise_jsd": round(part_info["mean_pairwise_jsd"], 6),
        "mean_effective_classes": round(part_info["mean_effective_classes"], 4),
        "min_client_size": part_info["min_client_size"],
        "max_client_size": part_info["max_client_size"],
    })
    summary_df = pd.DataFrame([summary_dict])
    return rounds_df, summary_df, part_info
