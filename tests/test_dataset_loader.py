import csv
import io
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import torch

from backend.data.dataset_loader import (
    DatasetWarning,
    SYNTHETIC_UNITS,
    load_dataset,
    load_raw_dataset,
    normalize_ir_temperature,
    normalize_ir_temperature_for_pinn,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"


class DatasetLoaderTests(unittest.TestCase):
    def test_normalizes_ir_temperatures_to_kelvin_and_pinn_scale(self):
        kelvin = normalize_ir_temperature([72.0, 100.0])
        torch.testing.assert_close(
            kelvin,
            torch.tensor([345.15, 373.15]),
            rtol=1e-6,
            atol=1e-5,
        )

        pinn_input = normalize_ir_temperature_for_pinn([72.0], temperature_scale=250.0)
        torch.testing.assert_close(
            pinn_input,
            torch.tensor([345.15 / 250.0]),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_normalizes_kelvin_input_and_rejects_invalid_values(self):
        kelvin = normalize_ir_temperature(
            torch.tensor([300.0, 350.0]),
            input_unit="K",
        )
        torch.testing.assert_close(kelvin, torch.tensor([300.0, 350.0]))

        with self.assertRaisesRegex(ValueError, "absolute zero"):
            normalize_ir_temperature([-274.0])

    def test_loads_synthetic_dataset_with_expected_shapes_and_units(self):
        data = load_dataset()

        expected_shapes = {
            "sensor_points": (600, 3),
            "sensor_temperature": (600, 1),
            "sensor_std": (600, 1),
            "boundary_points": (1500, 3),
            "boundary_temperature": (1500, 1),
            "collocation_points": (20000, 3),
            "initial_points": (1500, 3),
            "initial_temperature": (1500, 1),
            "reference_train_points": (13959, 3),
            "reference_train_temperature": (13959, 1),
            "reference_test_points": (3432, 3),
            "reference_test_temperature": (3432, 1),
        }

        for key, shape in expected_shapes.items():
            with self.subTest(key=key):
                self.assertEqual(tuple(data[key].shape), shape)
                self.assertEqual(data[key].dtype, torch.float32)
                self.assertTrue(torch.isfinite(data[key]).all())

        self.assertEqual(data["units"], SYNTHETIC_UNITS)
        self.assertEqual(SYNTHETIC_UNITS["x_m"], "m")
        self.assertEqual(SYNTHETIC_UNITS["t_s"], "s")
        self.assertEqual(SYNTHETIC_UNITS["temperature_K"], "K")

    def test_loads_native_tecplot_files_from_all_experimental_archives(self):
        archives = (
            ("Anemometry_data.zip", 4),
            ("IR_data.zip", 2),
            ("PIV_data.zip", 2),
        )
        loaded_archives = {}

        for archive_name, expected_file_count in archives:
            with self.subTest(archive=archive_name):
                files = load_raw_dataset(DATA_DIR / archive_name)
                loaded_archives[archive_name] = files
                self.assertEqual(len(files), expected_file_count)

                for raw_file in files.values():
                    self.assertGreater(raw_file.rows_loaded, 0)
                    self.assertEqual(
                        raw_file.values.shape[1],
                        len(raw_file.variables),
                    )
                    self.assertEqual(
                        raw_file.rows_loaded + raw_file.rows_skipped,
                        raw_file.expected_rows,
                    )
                    self.assertEqual(raw_file.invalid_rows, 0)
                    self.assertEqual(raw_file.missing_rows, 0)
                    self.assertEqual(raw_file.values.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(raw_file.values).all())

        ir_sample = next(iter(loaded_archives["IR_data.zip"].values()))
        self.assertIn("T_IR", ir_sample.variables)
        self.assertIsNone(ir_sample.units["T_IR"])

        piv_sample = next(iter(loaded_archives["PIV_data.zip"].values()))
        self.assertIn("X/D", piv_sample.variables)
        self.assertEqual(piv_sample.units["X/D"], "dimensionless")

    def test_skips_corrupted_synthetic_rows_without_misaligning_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "synthetic.zip"
            self._write_synthetic_archive(
                archive_path,
                sensor_rows=[
                    ["S1", "0.02", "0.03", "1.0", "400.0", "2.0"],
                    ["S2", "0.02", "0.03", "1.0", "", "2.0"],
                ],
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DatasetWarning)
                data = load_dataset(archive_path)

        self.assertEqual(tuple(data["sensor_points"].shape), (1, 3))
        self.assertEqual(tuple(data["sensor_temperature"].shape), (1, 1))
        self.assertEqual(tuple(data["sensor_std"].shape), (1, 1))
        self.assertTrue(any("sensor_data.csv" in str(item.message) for item in caught))

    def test_skips_corrupted_tecplot_rows_and_reports_row_counts(self):
        tecplot = (
            'VARIABLES = "x/D", "T_K"\n'
            'ZONE T="sample", Nodes=4, Elements=1, ZONETYPE=FETriangle\n'
            "DATAPACKING=POINT\n"
            "1.0 300.0\n"
            "invalid 301.0\n"
            "3.0 302.0\n"
        )

        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "raw.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("sample.dat", tecplot)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DatasetWarning)
                files = load_raw_dataset(archive_path)

        sample = files["sample.dat"]
        self.assertEqual(tuple(sample.values.shape), (2, 2))
        self.assertEqual(sample.expected_rows, 4)
        self.assertEqual(sample.invalid_rows, 1)
        self.assertEqual(sample.missing_rows, 1)
        self.assertEqual(sample.rows_skipped, 2)
        self.assertEqual(sample.units["x/D"], "dimensionless")
        self.assertEqual(sample.units["T_K"], "K")
        self.assertTrue(any("invalid row" in str(item.message) for item in caught))

    def test_rejects_csv_missing_required_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "missing-column.zip"
            self._write_synthetic_archive(
                archive_path,
                sensor_rows=[["S1", "0.02", "0.03", "1.0", "400.0", "2.0"]],
                sensor_header=[
                    "sensor_id",
                    "x_m",
                    "y_m",
                    "t_s",
                    "temperature_K",
                ],
            )

            with self.assertRaisesRegex(ValueError, "measurement_std_K"):
                load_dataset(archive_path)

    @staticmethod
    def _write_synthetic_archive(archive_path, sensor_rows, sensor_header=None):
        tables = {
            "sensor_data.csv": (
                sensor_header
                or [
                    "sensor_id",
                    "x_m",
                    "y_m",
                    "t_s",
                    "temperature_K",
                    "measurement_std_K",
                ],
                sensor_rows,
            ),
            "boundary_conditions.csv": (
                ["x_m", "y_m", "t_s", "temperature_K"],
                [["0.0", "0.03", "1.0", "300.0"]],
            ),
            "reference_temperature_field.csv": (
                ["x_m", "y_m", "t_s", "temperature_K", "split"],
                [
                    ["0.02", "0.03", "1.0", "400.0", "train"],
                    ["0.03", "0.03", "2.0", "390.0", "test"],
                ],
            ),
            "collocation_points.csv": (
                ["x_m", "y_m", "t_s"],
                [["0.02", "0.03", "1.0"]],
            ),
            "initial_conditions.csv": (
                ["x_m", "y_m", "t_s", "temperature_K"],
                [["0.02", "0.03", "0.0", "400.0"]],
            ),
        }

        with zipfile.ZipFile(archive_path, "w") as archive:
            for filename, (headers, rows) in tables.items():
                text = io.StringIO()
                writer = csv.writer(text)
                writer.writerow(headers)
                writer.writerows(rows)
                archive.writestr(filename, text.getvalue())


if __name__ == "__main__":
    unittest.main()
