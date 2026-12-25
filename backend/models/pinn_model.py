import torch
import torch.nn as nn


class ThermalPINN(nn.Module):
    """
    2D transient heat-transfer Physics-Informed Neural Network.

    Physical inputs:
        x: Spatial coordinate in meters
        y: Spatial coordinate in meters
        t: Time in seconds

    Physical output:
        Temperature in Kelvin
    """

    def __init__(self, layers=None):
        super().__init__()

        if layers is None:
            layers = [3, 64, 64, 64, 1]

        if (
            len(layers) < 3
            or any(size <= 0 for size in layers)
            or layers[0] != 3
            or layers[-1] != 1
        ):
            raise ValueError(
                "Expected a network with 3 inputs and 1 output "
                "and positive hidden layer dimensions."
            )

        # Physical input scaling:
        # x domain = 0.1 m
        # y domain = 0.06 m
        # t domain = 10 seconds

        self.register_buffer(
            "input_scale",
            torch.tensor([0.1, 0.06, 10.0])
        )

        # Temperature scaling

        self.register_buffer(
            "temperature_center",
            torch.tensor(550.0)
        )

        self.register_buffer(
            "temperature_scale",
            torch.tensor(250.0)
        )

        self.activation = nn.Tanh()

        # Fully connected neural network

        self.linears = nn.ModuleList(
            [
                nn.Linear(layers[i], layers[i + 1])
                for i in range(len(layers) - 1)
            ]
        )

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""

        for layer in self.linears:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, points):
        """
        Predict temperature from physical coordinates.

        Args:
            points: Tensor with shape [N, 3] containing x, y, t.

        Returns:
            Predicted temperature tensor in Kelvin.
        """

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                "Input must have shape [N, 3]."
            )

        # Normalize physical coordinates

        normalized_points = points / self.input_scale

        x = normalized_points

        # Hidden layers

        for layer in self.linears[:-1]:
            x = self.activation(layer(x))

        # Final output layer

        normalized_temperature = self.linears[-1](x)

        # Convert normalized output into Kelvin

        temperature = (
            self.temperature_center
            + self.temperature_scale * normalized_temperature
        )

        return temperature