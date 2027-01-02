import csv
import tempfile
import unittest
from pathlib import Path

from backend.ablation import run_ablation


class AblationTests(unittest.TestCase):
    def test_exports_side_by_side_data_and_pinn_accuracy_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            report = run_ablation(
                epochs=1,
                batch_size=4,
                seed=17,
                output_dir=directory,
            )
            csv_path = Path(directory) / "ablation_comparison.csv"
            json_path = Path(directory) / "ablation_comparison.json"

            self.assertEqual(report["seed"], 17)
            self.assertEqual(report["epochs"], 1)
            self.assertGreater(report["test_samples"], 0)
            self.assertIn("data_nn", report["models"])
            self.assertIn("pinn_with_physics", report["models"])
            for metrics in report["models"].values():
                self.assertGreaterEqual(metrics["mae_K"], 0.0)
                self.assertGreaterEqual(metrics["rmse_K"], 0.0)
            self.assertTrue(json_path.is_file())

            with csv_path.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                {row["metric"] for row in rows},
                {"mse_K2", "mae_K", "rmse_K"},
            )
            self.assertTrue(all(row["data_nn"] for row in rows))
            self.assertTrue(all(row["pinn_with_physics"] for row in rows))


if __name__ == "__main__":
    unittest.main()
