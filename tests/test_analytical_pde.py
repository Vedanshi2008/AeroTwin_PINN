import math

import torch

from backend.physics.pde_residual import heat_equation_residual


class AnalyticalHeatModel(torch.nn.Module):
    """
    Analytical solution:
    T(x,y,t) = exp(-alpha * 2*pi^2*t)
               * sin(pi*x) * sin(pi*y)

    This satisfies:
    T_t = alpha * (T_xx + T_yy)
    """

    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        decay = torch.exp(
            -self.alpha * 2.0 * math.pi**2 * t
        )

        return decay * torch.sin(math.pi * x) * torch.sin(math.pi * y)


def test_analytical_heat_equation_residual():
    alpha = 5e-6

    model = AnalyticalHeatModel(alpha)

    points = torch.rand(100, 3, dtype=torch.float32)
    points[:, 0] *= 0.1
    points[:, 1] *= 0.06
    points[:, 2] *= 10.0

    residual = heat_equation_residual(
        model,
        points,
        alpha
    )

    assert torch.isfinite(residual).all()
    assert residual.abs().max().item() < 1e-8