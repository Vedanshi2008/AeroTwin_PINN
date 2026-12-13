
import unittest

import torch
import torch.nn as nn

from backend.physics.pde_residual import (
    heat_equation_residual,
    heat_equation_loss,
)


class AnalyticalHeatModel(nn.Module):
    """
    Analytical temperature function:

    T(x,y,z,t) = x² + y² + z² + 6*alpha*t

    Therefore:
        dT/dt = 6*alpha
        Laplacian(T) = 6

    Expected PDE residual = 0.
    """

    def __init__(self, time_coefficient):
        super().__init__()
        self.time_coefficient = time_coefficient

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        z = points[:, 2:3]
        t = points[:, 3:4]

        return (
            x**2 + y**2 + z**2
            + self.time_coefficient * t
        )


class TestHeatEquationResidual(unittest.TestCase):

    def setUp(self):
        self.alpha = 0.5

        self.points = torch.tensor(
            [
                [0.2, 0.3, 0.4, 0.1],
                [0.5, 0.1, 0.2, 0.2],
                [0.7, 0.6, 0.3, 0.3],
            ],
            dtype=torch.float32,
        )

    def test_zero_pde_residual(self):
        model = AnalyticalHeatModel(
            time_coefficient=6 * self.alpha
        )

        residual = heat_equation_residual(
            model,
            self.points,
            self.alpha,
        )

        expected = torch.zeros_like(residual)

        self.assertTrue(
            torch.allclose(residual, expected, atol=1e-6)
        )

    def test_nonzero_pde_residual(self):
        model = AnalyticalHeatModel(time_coefficient=4.0)

        residual = heat_equation_residual(
            model,
            self.points,
            self.alpha,
        )

        expected = torch.ones_like(residual)

        self.assertTrue(
            torch.allclose(residual, expected, atol=1e-6)
        )

    def test_pde_loss(self):
        model = AnalyticalHeatModel(
            time_coefficient=6 * self.alpha
        )

        loss = heat_equation_loss(
            model,
            self.points,
            self.alpha,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_invalid_input_shape(self):
        model = AnalyticalHeatModel(
            time_coefficient=6 * self.alpha
        )

        invalid_points = torch.rand(5, 3)

        with self.assertRaises(ValueError):
            heat_equation_residual(
                model,
                invalid_points,
                self.alpha,
            )


if __name__ == "__main__":
    unittest.main()
