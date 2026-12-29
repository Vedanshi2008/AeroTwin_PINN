
import unittest

import torch

from backend.physics.noise_robustness import add_sensor_noise


class TestSensorNoise(unittest.TestCase):

    def setUp(self):
        self.sensor_temperature = torch.tensor(
            [[300.0], [350.0], [400.0], [450.0], [500.0]],
            dtype=torch.float32,
        )

    def test_zero_noise_leaves_temperatures_unchanged(self):
        generator = torch.Generator(device="cpu").manual_seed(42)

        noisy, noise_std = add_sensor_noise(
            self.sensor_temperature,
            0.0,
            generator,
        )

        self.assertEqual(noise_std, 0.0)
        self.assertTrue(
            torch.equal(noisy, self.sensor_temperature)
        )

    def test_noise_is_reproducible_with_same_seed(self):
        generator1 = torch.Generator(device="cpu").manual_seed(42)
        generator2 = torch.Generator(device="cpu").manual_seed(42)

        noisy1, _ = add_sensor_noise(
            self.sensor_temperature,
            5.0,
            generator1,
        )

        noisy2, _ = add_sensor_noise(
            self.sensor_temperature,
            5.0,
            generator2,
        )

        self.assertTrue(torch.equal(noisy1, noisy2))

    def test_higher_noise_percentage_has_higher_std(self):
        generator1 = torch.Generator(device="cpu").manual_seed(42)
        generator2 = torch.Generator(device="cpu").manual_seed(42)

        _, std_2 = add_sensor_noise(
            self.sensor_temperature,
            2.0,
            generator1,
        )

        _, std_5 = add_sensor_noise(
            self.sensor_temperature,
            5.0,
            generator2,
        )

        self.assertGreater(std_5, std_2)

    def test_negative_noise_percentage_is_rejected(self):
        generator = torch.Generator(device="cpu").manual_seed(42)

        with self.assertRaises(ValueError):
            add_sensor_noise(
                self.sensor_temperature,
                -2.0,
                generator,
            )


if __name__ == "__main__":
    unittest.main()
