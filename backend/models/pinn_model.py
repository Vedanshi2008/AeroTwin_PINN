
import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    """
    Physics-Informed Neural Network for 2D transient heat transfer.

    Inputs:
        x: X coordinate (m)
        y: Y coordinate (m)
        t: Time (s)

    Output:
        Temperature (K)
    """

    def __init__(self, layers=None):
        super().__init__()

        if layers is None:
            layers = [3, 64, 64, 64, 1]

        if layers[0] != 3 or layers[-1] != 1:
            raise ValueError(
                "ThermalPINN requires 3 inputs [x, y, t] and 1 output."
            )

        self.activation = nn.Tanh()

        self.linears = nn.ModuleList(
            [
                nn.Linear(layers[i], layers[i + 1])
                for i in range(len(layers) - 1)
            ]
        )

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("Input must have shape [N, 3]: [x, y, t].")

        for i in range(len(self.linears) - 1):
            x = self.activation(self.linears[i](x))

        return self.linears[-1](x)
