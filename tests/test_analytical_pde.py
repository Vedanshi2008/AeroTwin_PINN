
import math

import torch

from backend.physics.pde_residual import heat_equation_residual


class AnalyticalHeatModel(torch.nn.Module):
    """
    Exact analytical solution of the 2D heat equation
    on a rectangular physical domain.

    T(x,y,t) = exp(-alpha * (kx^2 + ky^2) * t)
               * sin(kx*x) * sin(ky*y)

    where:
        kx = pi / Lx
        ky = pi / Ly
    """

    def __init__(self, alpha, lx=0.1, ly=0.06):
        super().__init__()
        self.alpha = alpha
        self.lx = lx
        self.ly = ly

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        kx = math.pi / self.lx
        ky = math.pi / self.ly

        decay = torch.exp(
            -self.alpha * (kx**2 + ky**2) * t
        )

        return (
            decay
            * torch.sin(kx * x)
            * torch.sin(ky * y)
        )


def test_analytical_heat_equation_residual():
    alpha = 5e-6
    lx = 0.1
    ly = 0.06

    model = AnalyticalHeatModel(alpha, lx, ly)

    points = torch.rand(100, 3, dtype=torch.float32)

    points[:, 0] *= lx
    points[:, 1] *= ly
    points[:, 2] *= 10.0

    residual = heat_equation_residual(
        model,
        points,
        alpha
    )

    assert torch.isfinite(residual).all()
    assert residual.abs().max().item() < 1e-8
