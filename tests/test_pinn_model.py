import unittest
from unittest.mock import patch

import torch

from backend.models.pinn_model import ThermalPINN


class ThermalPINNForwardTests(unittest.TestCase):
    def test_uses_tanh_activation_and_xavier_uniform_weights(self):
        with patch.object(
            torch.nn.init,
            "xavier_uniform_",
            wraps=torch.nn.init.xavier_uniform_,
        ) as xavier_uniform:
            model = ThermalPINN(layers=(3, 8, 1))

        self.assertIsInstance(model.activation, torch.nn.Tanh)
        self.assertEqual(xavier_uniform.call_count, len(model.linears))
        for linear in model.linears:
            self.assertTrue(torch.equal(linear.bias, torch.zeros_like(linear.bias)))

    def test_combined_input_returns_one_value_per_sample(self):
        model = ThermalPINN()
        inputs = torch.randn(100, 3)

        outputs = model(inputs)

        self.assertEqual(tuple(outputs.shape), (100, 1))

    def test_supports_finite_second_order_derivatives(self):
        model = ThermalPINN(layers=(3, 8, 1))
        inputs = torch.linspace(-0.5, 0.5, steps=15).reshape(5, 3)
        inputs.requires_grad_()

        first_derivative = torch.autograd.grad(
            model(inputs).sum(), inputs, create_graph=True
        )[0]
        second_derivative = torch.autograd.grad(first_derivative.sum(), inputs)[0]

        self.assertTrue(torch.isfinite(second_derivative).all())


if __name__ == "__main__":
    unittest.main()
