
import unittest

import torch
import torch.nn as nn

from backend.physics.pde_residual import (
    heat_equation_residual,
    heat_equation_loss,
)


class AnalyticalHeatModel(nn.Module):
    """
    T(x, y, t) = x² + y² + 4*alpha*t

    T_t = 4*alpha
    T_xx = 2
    T_yy = 2

    Expected residual = 0.
    """

    def __init__(self, time_coefficient):
        super().__init__()
        self.time_coefficient = time_coefficient

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        return x**2 + y**2 + self.time_coefficient * t


class TestHeatEquationResidual(unittest.TestCase):

    def setUp(self):
        self.alpha = 5e-6

        self.points = torch.tensor(
            [
                [0.02, 0.01, 1.0],
                [0.05, 0.03, 2.0],
                [0.07, 0.04, 3.0],
            ],
            dtype=torch.float32,
        )

    def test_zero_pde_residual(self):
        model = AnalyticalHeatModel(4 * self.alpha)

        residual = heat_equation_residual(
            model, self.points, self.alpha
        )

        self.assertTrue(
            torch.allclose(
                residual,
                torch.zeros_like(residual),
                atol=1e-10,
            )
        )

    def test_nonzero_pde_residual(self):
        model = AnalyticalHeatModel(time_coefficient=1e-4)

        residual = heat_equation_residual(
            model, self.points, self.alpha
        )

        expected = torch.full_like(residual, 8e-5)

        self.assertTrue(
            torch.allclose(residual, expected, atol=1e-8)
        )

    def test_pde_loss(self):
        model = AnalyticalHeatModel(4 * self.alpha)

        loss = heat_equation_loss(
            model, self.points, self.alpha
        )

        self.assertLess(loss.item(), 1e-15)

    def test_invalid_input_shape(self):
        model = AnalyticalHeatModel(4 * self.alpha)

        invalid_points = torch.rand(5, 4)

        with self.assertRaises(ValueError):
            heat_equation_residual(
                model, invalid_points, self.alpha
            )


if __name__ == "__main__":
    unittest.main()
