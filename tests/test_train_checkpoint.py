import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from backend.models.pinn_model import ThermalPINN
from backend.train import (
    calculate_adaptive_loss_weights,
    load_checkpoint,
    save_checkpoint,
    set_reproducible_seed,
    validate_training_shapes,
)
from backend.data.dataset_loader import load_dataset


class TrainingCheckpointTests(unittest.TestCase):
    def test_seed_reproduces_python_numpy_and_torch_random_streams(self):
        set_reproducible_seed(123)
        expected = (random.random(), np.random.random(), torch.rand(1))

        set_reproducible_seed(123)
        actual = (random.random(), np.random.random(), torch.rand(1))

        self.assertEqual(expected[0], actual[0])
        self.assertEqual(expected[1], actual[1])
        torch.testing.assert_close(expected[2], actual[2])

    def test_adaptive_weights_keep_losses_finite_and_balance_pde_weight(self):
        low_pde = calculate_adaptive_loss_weights(
            sensor_loss=1.0,
            pde_loss=0.01,
            lambda_pde=1.0,
        )
        high_pde = calculate_adaptive_loss_weights(
            sensor_loss=0.01,
            pde_loss=1.0,
            lambda_pde=1.0,
        )

        self.assertGreater(low_pde["lambda_pde"], high_pde["lambda_pde"])
        self.assertTrue(
            0.0 < low_pde["lambda_pde"] < float("inf")
        )

    def test_validates_end_to_end_dataset_shapes(self):
        data = load_dataset()
        validate_training_shapes(data)

        mismatched = dict(data)
        mismatched["boundary_temperature"] = mismatched[
            "boundary_temperature"
        ][:-1]
        with self.assertRaisesRegex(ValueError, "same row count"):
            validate_training_shapes(mismatched)

    def test_saves_and_restores_model_optimizer_and_epoch(self):
        model = ThermalPINN(layers=(3, 8, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        inputs = torch.randn(4, 3)
        model(inputs).square().mean().backward()
        optimizer.step()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model_w1.pt"
            save_checkpoint(
                path,
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": 5,
                },
            )

            restored_model = ThermalPINN(layers=(3, 8, 1))
            restored_optimizer = torch.optim.Adam(
                restored_model.parameters(),
                lr=0.001,
            )
            checkpoint = load_checkpoint(
                path,
                restored_model,
                restored_optimizer,
            )

        for expected, actual in zip(model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(expected, actual)
        self.assertEqual(checkpoint["epoch"], 5)
        self.assertTrue(restored_optimizer.state)

    def test_loads_model_only_checkpoint(self):
        model = ThermalPINN(layers=(3, 8, 1))
        expected_state = model.state_dict()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model_w1.pt"
            torch.save({"model_state_dict": expected_state}, path)

            restored_model = ThermalPINN(layers=(3, 8, 1))
            checkpoint = load_checkpoint(path, restored_model)

        for expected, actual in zip(model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(expected, actual)
        self.assertNotIn("optimizer_state_dict", checkpoint)


if __name__ == "__main__":
    unittest.main()
