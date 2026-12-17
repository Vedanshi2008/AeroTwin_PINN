import unittest

import torch

from backend.models.pinn_model import ThermalPINN


class ThermalPINNForwardTests(unittest.TestCase):
    def test_combined_input_returns_one_value_per_sample(self):
        model = ThermalPINN()
        inputs = torch.randn(100, 4)

        outputs = model(inputs)

        self.assertEqual(tuple(outputs.shape), (100, 1))


if __name__ == "__main__":
    unittest.main()
