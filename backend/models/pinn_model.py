from collections.abc import Sequence

import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    def __init__(self, layers: Sequence[int] = (4, 64, 64, 64, 1)) -> None:
        super().__init__()
        if len(layers) < 2 or any(size <= 0 for size in layers):
            raise ValueError("layers must contain at least two positive dimensions")

        self.input_dim = layers[0]
        self.activation = nn.Tanh()
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected input with shape (batch, {self.input_dim}), "
                f"got {tuple(x.shape)}"
            )

        for i in range(len(self.linears) - 1):
            x = self.activation(self.linears[i](x))
        return self.linears[-1](x)