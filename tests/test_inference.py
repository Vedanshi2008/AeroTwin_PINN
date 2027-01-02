import unittest

import torch

from backend.inference import predict_point


class CoordinateSumModel(torch.nn.Module):
    def forward(self, points):
        return points.sum(dim=1, keepdim=True)


class PointInferenceTests(unittest.TestCase):
    def test_predicts_single_coordinate_with_one_temperature(self):
        temperature = predict_point(
            CoordinateSumModel(),
            x_m=0.05,
            y_m=0.03,
            time_s=5.0,
        )

        self.assertAlmostEqual(temperature, 5.08, places=5)

    def test_rejects_nonfinite_or_out_of_domain_coordinates(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            predict_point(CoordinateSumModel(), float("nan"), 0.03, 5.0)
        with self.assertRaisesRegex(ValueError, "x_m"):
            predict_point(CoordinateSumModel(), 0.11, 0.03, 5.0)


if __name__ == "__main__":
    unittest.main()
