"""MNIST loading, Dirichlet non-IID partitioning, and simple heterogeneity stats."""

import numpy as np
import torch
from torch.utils.data import TensorDataset
from torchvision import datasets
from pathlib import Path
from scipy.stats import entropy as scipy_entropy


class _LabeledTensorDataset(TensorDataset):
    def __init__(self, data: torch.Tensor, targets: torch.Tensor):
        super().__init__(data, targets)
        self.targets = targets


def load_mnist(data_dir: str = "./data"):
    """Load MNIST as normalized tensors, moved to GPU if available."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_train = datasets.MNIST(data_dir, train=True, download=True)
    raw_test = datasets.MNIST(data_dir, train=False, download=True)

    def preprocess(raw):
        x = raw.data.float().unsqueeze(1) / 255.0
        x = (x - 0.1307) / 0.3081
        y = raw.targets.long()
        return x.to(device), y.to(device)

    train_x, train_y = preprocess(raw_train)
    test_x, test_y = preprocess(raw_test)
    return (
        _LabeledTensorDataset(train_x, train_y),
        _LabeledTensorDataset(test_x, test_y),
    )


def get_test_loader(test_ds, batch_size: int = 512):
    x, y = test_ds.tensors
    return _GPUBatchLoader(x, y, batch_size, shuffle=False)


def dirichlet_partition(dataset, num_clients, alpha, seed, num_classes=10):
    """Partition indices among clients using a Dirichlet(alpha) draw per class."""
    rng = np.random.default_rng(seed)
    labels = np.array(dataset.targets.cpu())

    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    for c in range(num_classes):
        rng.shuffle(class_indices[c])

    client_indices = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        props = rng.dirichlet(np.repeat(alpha, num_clients))
        props = (props / props.sum() * len(class_indices[c])).astype(int)
        deficit = len(class_indices[c]) - props.sum()
        for i in range(deficit):
            props[i % num_clients] += 1
        start = 0
        for k, count in enumerate(props):
            client_indices[k].extend(class_indices[c][start:start + count].tolist())
            start += count

    for k in range(num_clients):
        rng.shuffle(client_indices[k])

    # Make sure every client has at least a couple of samples.
    min_per_client = 2
    for k in range(num_clients):
        while len(client_indices[k]) < min_per_client:
            donor = max(range(num_clients), key=lambda j: len(client_indices[j]))
            client_indices[k].append(client_indices[donor].pop())

    return client_indices


class _GPUBatchLoader:
    """Small loader over GPU-resident tensors."""
    def __init__(self, x, y, batch_size, shuffle=True):
        self.x, self.y, self.bs, self.shuffle = x, y, batch_size, shuffle

    def __iter__(self):
        n = len(self.x)
        perm = torch.randperm(n, device=self.x.device) if self.shuffle else torch.arange(n, device=self.x.device)
        for start in range(0, n, self.bs):
            idx = perm[start:start + self.bs]
            yield self.x[idx], self.y[idx]

    def __len__(self):
        return (len(self.x) + self.bs - 1) // self.bs


def make_client_loaders(train_ds, client_indices, batch_size):
    x_all, y_all = train_ds.tensors
    loaders = []
    for idx in client_indices:
        t = torch.tensor(idx, device=x_all.device)
        loaders.append(_GPUBatchLoader(x_all[t], y_all[t], batch_size))
    return loaders


def client_label_distributions(dataset, client_indices, num_classes=10) -> np.ndarray:
    """Normalized label frequencies per client, shape (num_clients, num_classes)."""
    labels = np.array(dataset.targets.cpu())
    dists = []
    for idx in client_indices:
        counts = np.bincount(labels[idx], minlength=num_classes).astype(float)
        counts += 1e-9
        dists.append(counts / counts.sum())
    return np.array(dists)


def mean_pairwise_jsd(distributions: np.ndarray) -> float:
    """Average pairwise Jensen-Shannon divergence (base 2)."""
    K = len(distributions)
    total, n_pairs = 0.0, 0
    for i in range(K):
        for j in range(i + 1, K):
            m = 0.5 * (distributions[i] + distributions[j])
            jsd = 0.5 * scipy_entropy(distributions[i], m, base=2) \
                + 0.5 * scipy_entropy(distributions[j], m, base=2)
            total += jsd
            n_pairs += 1
    return total / n_pairs if n_pairs > 0 else 0.0


def mean_effective_classes(distributions: np.ndarray) -> float:
    """Average effective number of classes per client."""
    return float(np.mean([np.exp(scipy_entropy(d, base=np.e)) for d in distributions]))


def partition_stats(dataset, client_indices, num_classes=10) -> dict:
    dists = client_label_distributions(dataset, client_indices, num_classes)
    return {
        "mean_pairwise_jsd": mean_pairwise_jsd(dists),
        "mean_effective_classes": mean_effective_classes(dists),
        "min_client_size": min(len(idx) for idx in client_indices),
        "max_client_size": max(len(idx) for idx in client_indices),
    }
