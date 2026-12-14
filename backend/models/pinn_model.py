
import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    """
    2D transient heat-transfer PINN.

    Physical inputs: x (m), y (m), t (s)
    Physical output: Temperature (K)
    """

    def __init__(self, layers=None):
        super().__init__()

        if layers is None:
            layers = [3, 64, 64, 64, 1]

        if len(layers) < 3 or layers[0] != 3 or layers[-1] != 1:
            raise ValueError("Expected 3 inputs and 1 output.")

        self.register_buffer(
            "input_scale",
            torch.tensor([0.1, 0.06, 10.0])
        )

        self.register_buffer(
            "temperature_center",
            torch.tensor(550.0)
        )

        self.register_buffer(
            "temperature_scale",
            torch.tensor(250.0)
        )

        self.activation = nn.Tanh()

        self.linears = nn.ModuleList([
            nn.Linear(layers[i], layers[i + 1])
            for i in range(len(layers) - 1)
        ])

        self._initialize_weights()

    def _initialize_weights(self):
        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, points):
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Input must have shape [N, 3].")

        normalized_points = points / self.input_scale

        x = normalized_points

        for layer in self.linears[:-1]:
            x = self.activation(layer(x))

        normalized_temperature = self.linears[-1](x)

        return (
            self.temperature_center
            + self.temperature_scale * normalized_temperature
        )
