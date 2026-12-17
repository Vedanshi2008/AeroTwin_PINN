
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

    Spatial derivatives:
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

        # Physical domain:
        # x: 0 to 0.1 m
        # y: 0 to 0.06 m
        self.boundary_points = {
            "bottom": torch.tensor(
                [[0.02, 0.0, 1.0], [0.05, 0.0, 2.0]]
            ),
            "top": torch.tensor(
                [[0.02, 0.06, 1.0], [0.05, 0.06, 2.0]]
            ),
            "left": torch.tensor(
                [[0.0, 0.01, 1.0], [0.0, 0.04, 2.0]]
            ),
            "right": torch.tensor(
                [[0.1, 0.01, 1.0], [0.1, 0.04, 2.0]]
            ),
        }

    def test_dirichlet_all_four_edges(self):
        for edge, points in self.boundary_points.items():
            with self.subTest(edge=edge):
                target = self.model(points).squeeze(1)

                loss = dirichlet_boundary_loss(
                    self.model,
                    points,
                    target,
                )

                self.assertAlmostEqual(
                    loss.item(), 0.0, places=6
                )

    def test_initial_condition_at_t_zero(self):
        points = torch.tensor(
            [
                [0.02, 0.01, 0.0],
                [0.05, 0.03, 0.0],
                [0.08, 0.05, 0.0],
            ],
            dtype=torch.float32,
        )

        expected = self.model(points).squeeze(1)

        loss = initial_condition_loss(
            self.model,
            points,
            expected,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_neumann_flux_on_all_four_edges(self):
        points = torch.tensor(
            [
                [0.0, 0.02, 1.0],
                [0.1, 0.02, 1.0],
                [0.05, 0.0, 1.0],
                [0.05, 0.06, 1.0],
            ],
            dtype=torch.float32,
        )

        normals = torch.tensor(
            [
                [-1.0, 0.0],  # Left
                [1.0, 0.0],   # Right
                [0.0, -1.0],  # Bottom
                [0.0, 1.0],   # Top
            ],
            dtype=torch.float32,
        )

        # q = -k * (grad(T) dot normal)
        # k = 2, grad(T) = [2, 3]
        expected_flux = torch.tensor(
            [4.0, -4.0, 6.0, -6.0]
        )

        loss = neumann_boundary_loss(
            self.model,
            points,
            normals,
            expected_flux,
            thermal_conductivity=2.0,
        )

        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_zero_normal_is_rejected(self):
        points = torch.tensor(
            [[0.0, 0.02, 1.0]]
        )

        normals = torch.tensor([[0.0, 0.0]])

        with self.assertRaises(ValueError):
            neumann_boundary_loss(
                self.model,
                points,
                normals,
                heat_flux=0.0,
                thermal_conductivity=2.0,
            )

    def test_invalid_thermal_conductivity_is_rejected(self):
        points = torch.tensor(
            [[0.0, 0.02, 1.0]]
        )

        normals = torch.tensor([[-1.0, 0.0]])

        with self.assertRaises(ValueError):
            neumann_boundary_loss(
                self.model,
                points,
                normals,
                heat_flux=0.0,
                thermal_conductivity=0.0,
            )


if __name__ == "__main__":
    unittest.main()
