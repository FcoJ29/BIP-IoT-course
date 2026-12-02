"""The two kinds of network compared in this project (Step 4).

Both take a window of shape [batch, WS, 4] (X, Y, Z, dt) and return 5 scores (one per class).
"""
import torch
import torch.nn as nn

import config as C


class MLP(nn.Module):
    """Flattens the window into WS*4 numbers (X, Y, Z, dt per sample) -> hidden layer (ReLU) -> 5 outputs."""

    def __init__(self, ws: int, hidden: int, n_classes: int = len(C.LABELS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ws * C.N_FEATURES, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class GRUNet(nn.Module):
    """Reads the window one sample at a time; its final memory -> 5 outputs."""

    def __init__(self, hidden: int, n_classes: int = len(C.LABELS)):
        super().__init__()
        self.gru = nn.GRU(input_size=C.N_FEATURES, hidden_size=hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_classes)

    def forward(self, x):
        _, h = self.gru(x)          # h: [1, batch, hidden] = state after the last sample
        return self.out(h[0])


def build_model(arch: str, hidden: int, ws: int) -> nn.Module:
    if arch == "mlp":
        return MLP(ws, hidden)
    if arch == "gru":
        return GRUNet(hidden)
    raise ValueError(f"unknown architecture: {arch}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_device() -> torch.device:
    """GPU if there is one, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
