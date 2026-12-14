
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

    T(x, y, t) = 2x + 3y + 5t

    Its spatial gradient is:
    dT/dx = 2
    dT/dy = 3
    """

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        return 2 * x + 3 * y + 5 * t


class TestBoundaryConditions(unittest.TestCase):

    def setUp(self):
        self.model = AnalyticalTemperatureModel()

        self.points = torch.tensor(
            [
                [0.02, 0.01, 0.0],
                [0.05, 0.03, 0.0],
                [0.07, 0.04, 0.0],
            ],
            dtype=torch.float32,
        )

        self.expected_temperature = self.model(
            self.points
        ).squeeze(1)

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
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        expected_flux = torch.tensor(
            [-4.0, -6.0],
            dtype=torch.float32,
        )

        loss = neumann_boundary_loss(
            self.model,
            self.points[:2],
            normals,
            expected_flux,
            thermal_conductivity=2.0,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()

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

    T(x, y, t) = 2x + 3y + 5t

    Its spatial gradient is:
    dT/dx = 2
    dT/dy = 3
    """

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        return 2 * x + 3 * y + 5 * t


class TestBoundaryConditions(unittest.TestCase):

    def setUp(self):
        self.model = AnalyticalTemperatureModel()

        self.points = torch.tensor(
            [
                [0.02, 0.01, 0.0],
                [0.05, 0.03, 0.0],
                [0.07, 0.04, 0.0],
            ],
            dtype=torch.float32,
        )

        self.expected_temperature = self.model(
            self.points
        ).squeeze(1)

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
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=torch.float32,
        )

        expected_flux = torch.tensor(
            [-4.0, -6.0],
            dtype=torch.float32,
        )

        loss = neumann_boundary_loss(
            self.model,
            self.points[:2],
            normals,
            expected_flux,
            thermal_conductivity=2.0,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
