"""Server-side FedAvg aggregation and evaluation."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def fedavg_aggregate(
    global_model: nn.Module,
    client_state_dicts: list[dict],
    client_sizes: list[int],
) -> nn.Module:
    """Weighted average of client updates. Updates global_model in place."""
    total = sum(client_sizes)
    avg_state = {}
    for key in global_model.state_dict():
        avg_state[key] = sum(
            sd[key].float() * (n / total)
            for sd, n in zip(client_state_dicts, client_sizes)
        )
    device = next(global_model.parameters()).device
    global_model.load_state_dict({k: v.to(device) for k, v in avg_state.items()})
    return global_model


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (accuracy, mean_loss) on the given loader."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += len(y)
    return correct / total, total_loss / total
