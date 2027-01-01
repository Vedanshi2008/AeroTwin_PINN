 
import unittest

import torch
import torch.nn as nn

from backend.physics.hotspot_diagnostics import (
    calculate_temperature_gradient,
    detect_hotspots,
)


class AnalyticalTemperatureModel(nn.Module):
    """
    T(x, y, t) = 340 + 100*x + 200*y + 5*t

    Expected:
        dT/dx = 100 K/m
        dT/dy = 200 K/m
        Gradient magnitude = sqrt(50000) K/m
    """

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        return 340 + 100*x + 200*y + 5*t


class TestHotspotDiagnostics(unittest.TestCase):

    def setUp(self):
        self.model = AnalyticalTemperatureModel()

        self.points = torch.tensor(
            [
                [0.02, 0.01, 1.0],
                [0.05, 0.03, 2.0],
            ],
            dtype=torch.float32,
        )

    def test_gradient_components(self):
        result = calculate_temperature_gradient(
            self.model, self.points
        )

        self.assertTrue(
            torch.allclose(
                result["gradient_x_K_per_m"],
                torch.full((2,), 100.0),
            )
        )

        self.assertTrue(
            torch.allclose(
                result["gradient_y_K_per_m"],
                torch.full((2,), 200.0),
            )
        )

    def test_gradient_magnitude(self):
        result = calculate_temperature_gradient(
            self.model, self.points
        )

        expected = torch.sqrt(torch.tensor(50000.0))

        self.assertTrue(
            torch.allclose(
                result["gradient_magnitude_K_per_m"],
                torch.full((2,), expected.item()),
            )
        )

    def test_hotspot_is_detected(self):
        result = detect_hotspots(
            self.model,
            self.points,
            safe_gradient_threshold_K_per_m=200.0,
        )

        self.assertEqual(result["status"], "hotspot_detected")
        self.assertEqual(result["hotspot_count"], 2)

    def test_hotspot_not_detected_below_gradient_threshold(self):
        result = detect_hotspots(
            self.model,
            self.points,
            safe_gradient_threshold_K_per_m=300.0,
        )

        self.assertEqual(result["status"], "normal")
        self.assertEqual(result["hotspot_count"], 0)

    def test_hotspot_requires_temperature_and_gradient(self):
        class LowTemperatureModel(nn.Module):
            def forward(self, points):
                x = points[:, 0:1]
                y = points[:, 1:2]
                return 300 + 100*x + 200*y

        result = detect_hotspots(
            LowTemperatureModel(),
            self.points,
            safe_gradient_threshold_K_per_m=100.0,
        )

        self.assertEqual(result["status"], "normal")
        self.assertEqual(result["hotspot_count"], 0)

    def test_invalid_point_shape(self):
        invalid_points = torch.rand(5, 2)

        with self.assertRaises(ValueError):
            calculate_temperature_gradient(
                self.model, invalid_points
            )

    def test_invalid_gradient_threshold(self):
        with self.assertRaises(ValueError):
            detect_hotspots(
                self.model,
                self.points,
                safe_gradient_threshold_K_per_m=0.0,
            )


if __name__ == "__main__":
    unittest.main()
