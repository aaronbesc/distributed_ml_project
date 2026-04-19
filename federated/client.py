"""Client-side local training step for FedAvg."""

import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def local_train(
    model: nn.Module,
    loader: DataLoader,
    lr: float,
    momentum: float,
    local_epochs: int,
    weight_decay: float,
    device: torch.device,
) -> tuple[dict, float, float]:
    """Train a local copy of the model and return
    (updated_state_dict, mean_train_loss, drift_norm)."""
    model = copy.deepcopy(model).to(device)
    global_state = {k: v.clone() for k, v in model.state_dict().items()}

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    model.train()

    accumulated_loss = torch.zeros(1, device=device)
    total_samples = 0
    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            accumulated_loss += loss.detach() * len(y)
            total_samples += len(y)

    mean_loss = (accumulated_loss / max(total_samples, 1)).item()
    drift_norm = _l2_distance(global_state, model.state_dict())
    return model.state_dict(), mean_loss, drift_norm


def _l2_distance(sd1: dict, sd2: dict) -> float:
    total = 0.0
    for key in sd1:
        diff = (sd1[key].float() - sd2[key].float()).norm().item()
        total += diff ** 2
    return total ** 0.5
