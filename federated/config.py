"""Hyperparameters and sweep settings. Only alpha varies across runs."""

HYPERPARAMS = {
    "lr": 0.01,
    "momentum": 0.9,
    "batch_size": 256,
    "local_epochs": 5,
    "num_rounds": 50,
    "num_clients": 10,
    "participation_rate": 1.0,
    "weight_decay": 1e-4,
}

ALPHA_VALUES = [0.01, 0.05, 0.1, 0.5, 1.0, 100.0]
SEEDS = [42, 123, 456]
MODELS = ["logreg", "cnn"]

# First round global accuracy passes this threshold = convergence round.
TARGET_ACCURACY = {
    "logreg": 0.85,
    "cnn":    0.98,
}

NUM_CLASSES = 10
INPUT_DIM = 784
