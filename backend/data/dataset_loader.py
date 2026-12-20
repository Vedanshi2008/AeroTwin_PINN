
import csv
import zipfile
from pathlib import Path

import torch


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "AeroTwin_Synthetic_PINN_Dataset.zip"
)


def _read_csv_from_zip(zip_file, filename):
    """Read a CSV file from the dataset ZIP archive."""
    with zip_file.open(filename) as file:
        import io

        text_file = io.TextIOWrapper(file, encoding="utf-8")
        return list(csv.DictReader(text_file))


def _to_tensor(rows, columns, device):
    """Convert selected CSV columns into a float32 tensor."""
    if not rows:
        return torch.empty((0, len(columns)), dtype=torch.float32, device=device)

    values = [
        [float(row[column]) for column in columns]
        for row in rows
    ]

    return torch.tensor(
        values,
        dtype=torch.float32,
        device=device,
    )


def load_dataset(zip_path=None, device: str | torch.device = "cpu"):
    """
    Load the AeroTwin synthetic 2D transient heat dataset.

    Model inputs: x, y, t
    Model output: temperature
    """

    if zip_path is None:
        zip_path = DEFAULT_DATASET_PATH

    zip_path = Path(zip_path)

    if not zip_path.exists():
        raise FileNotFoundError(
            f"Dataset ZIP file not found: {zip_path}"
        )

    required_files = [
        "sensor_data.csv",
        "boundary_conditions.csv",
        "reference_temperature_field.csv",
        "collocation_points.csv",
        "initial_conditions.csv",
    ]

    with zipfile.ZipFile(zip_path, "r") as zip_file:

        available_files = zip_file.namelist()

        for filename in required_files:
            if filename not in available_files:
                raise FileNotFoundError(
                    f"Missing {filename} inside dataset ZIP."
                )

        # 1. Sensor observations
        sensor_rows = _read_csv_from_zip(
            zip_file, "sensor_data.csv"
        )

        # 2. Boundary conditions
        boundary_rows = _read_csv_from_zip(
            zip_file, "boundary_conditions.csv"
        )

        # 3. Reference temperature field
        reference_rows = _read_csv_from_zip(
            zip_file, "reference_temperature_field.csv"
        )

        # 4. PDE collocation points
        collocation_rows = _read_csv_from_zip(
            zip_file, "collocation_points.csv"
        )

        # 5. Initial conditions
        initial_rows = _read_csv_from_zip(
            zip_file, "initial_conditions.csv"
        )

    # Sensor data
    sensor_points = _to_tensor(
        sensor_rows, ["x_m", "y_m", "t_s"], device
    )
    sensor_temperature = _to_tensor(
        sensor_rows, ["temperature_K"], device
    )
    sensor_std = _to_tensor(
        sensor_rows, ["measurement_std_K"], device
    )

    # Boundary conditions
    boundary_points = _to_tensor(
        boundary_rows, ["x_m", "y_m", "t_s"], device
    )
    boundary_temperature = _to_tensor(
        boundary_rows, ["temperature_K"], device
    )

    # Collocation points
    collocation_points = _to_tensor(
        collocation_rows, ["x_m", "y_m", "t_s"], device
    )

    # Initial conditions
    initial_points = _to_tensor(
        initial_rows, ["x_m", "y_m", "t_s"], device
    )
    initial_temperature = _to_tensor(
        initial_rows, ["temperature_K"], device
    )

    # Separate reference data into training and testing splits
    reference_train_rows = [
        row for row in reference_rows
        if row["split"].strip().lower() == "train"
    ]

    reference_test_rows = [
        row for row in reference_rows
        if row["split"].strip().lower() == "test"
    ]

    reference_train_points = _to_tensor(
        reference_train_rows, ["x_m", "y_m", "t_s"], device
    )
    reference_train_temperature = _to_tensor(
        reference_train_rows, ["temperature_K"], device
    )

    reference_test_points = _to_tensor(
        reference_test_rows, ["x_m", "y_m", "t_s"], device
    )
    reference_test_temperature = _to_tensor(
        reference_test_rows, ["temperature_K"], device
    )

    return {
        "sensor_points": sensor_points,
        "sensor_temperature": sensor_temperature,
        "sensor_std": sensor_std,

        "boundary_points": boundary_points,
        "boundary_temperature": boundary_temperature,

        "collocation_points": collocation_points,

        "initial_points": initial_points,
        "initial_temperature": initial_temperature,

        "reference_train_points": reference_train_points,
        "reference_train_temperature": reference_train_temperature,

        "reference_test_points": reference_test_points,
        "reference_test_temperature": reference_test_temperature,
    }
