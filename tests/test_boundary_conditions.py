
import unittest

import torch
import torch.nn as nn

from backend.physics.boundary_conditions import (
    dirichlet_boundary_loss,
    initial_condition_loss,
    neumann_boundary_loss,
)


class AnalyticalTemperatureModel(nn.Module):
    """
    Analytical temperature function:

    T(x, y, z, t) = 2x + 3y - 4z + 5t

    Its spatial gradient is:
    dT/dx = 2
    dT/dy = 3
    dT/dz = -4
    """

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        z = points[:, 2:3]
        t = points[:, 3:4]

        return 2 * x + 3 * y - 4 * z + 5 * t


class TestBoundaryConditions(unittest.TestCase):

    def setUp(self):
        self.model = AnalyticalTemperatureModel()

        self.points = torch.tensor(
            [
                [0.2, 0.3, 0.4, 0.0],
                [0.5, 0.1, 0.2, 0.0],
                [0.7, 0.6, 0.3, 0.0],
            ],
            dtype=torch.float32,
        )

        self.expected_temperature = self.model(self.points).squeeze(1)

    def test_dirichlet_boundary_loss(self):
        loss = dirichlet_boundary_loss(
            self.model,
            self.points,
            self.expected_temperature,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_initial_condition_loss(self):
        loss = initial_condition_loss(
            self.model,
            self.points,
            self.expected_temperature,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_neumann_boundary_loss(self):
        normals = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        # Fourier's law: q = -k * (grad(T) dot normal)
        # k = 2, gradient = [2, 3, -4]
        expected_flux = torch.tensor(
            [-4.0, -6.0, 8.0],
            dtype=torch.float32,
        )

        loss = neumann_boundary_loss(
            self.model,
            self.points,
            normals,
            expected_flux,
            thermal_conductivity=2.0,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
