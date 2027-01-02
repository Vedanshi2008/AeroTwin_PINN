import json
from pathlib import Path

import numpy as np
import torch

from backend.models.pinn_model import ThermalPINN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BEST_CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "thermal_pinn_best.pth"
CHECKPOINT_PATH = (
    BEST_CHECKPOINT_PATH
    if BEST_CHECKPOINT_PATH.is_file()
    else PROJECT_ROOT / "saved_models" / "thermal_pinn_day2.pth"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "temperature_grid"

X_MIN, X_MAX, X_POINTS = 0.0, 0.1, 51
Y_MIN, Y_MAX, Y_POINTS = 0.0, 0.06, 31
TIME_VALUES = np.linspace(0.0, 10.0, 21, dtype=np.float32)

BATCH_SIZE = 4096


def load_model(device):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True,
    )

    model = ThermalPINN(
        layers=checkpoint.get("layers", [3, 64, 64, 64, 1])
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def generate_temperature_grid(model, device, x_values, y_values):
    predictions = []

    # Array order: time, y, x
    time_grid, y_grid, x_grid = np.meshgrid(
        TIME_VALUES,
        y_values,
        x_values,
        indexing="ij",
    )

    points = np.column_stack(
        (
            x_grid.ravel(),
            y_grid.ravel(),
            time_grid.ravel(),
        )
    ).astype(np.float32)

    points_tensor = torch.from_numpy(points).to(device)

    with torch.no_grad():
        for start in range(0, len(points_tensor), BATCH_SIZE):
            batch = points_tensor[start:start + BATCH_SIZE]
            batch_predictions = model(batch)
            predictions.append(batch_predictions.cpu().numpy())

    temperature = np.concatenate(predictions).reshape(
        len(TIME_VALUES),
        len(y_values),
        len(x_values),
    )

    return temperature


def main():
    device = torch.device("cpu")

    print("AeroTwin PINN Temperature Grid Export")
    print("-------------------------------------")
    print("Loading checkpoint:", CHECKPOINT_PATH.name)

    model, checkpoint = load_model(device)

    x_values = np.linspace(
        X_MIN, X_MAX, X_POINTS, dtype=np.float32
    )
    y_values = np.linspace(
        Y_MIN, Y_MAX, Y_POINTS, dtype=np.float32
    )

    print("Generating temperature predictions...")

    temperature = generate_temperature_grid(
        model, device, x_values, y_values
    )

    if not np.isfinite(temperature).all():
        raise ValueError(
            "Temperature grid contains NaN or infinite values."
        )

    expected_shape = (
        len(TIME_VALUES),
        len(y_values),
        len(x_values),
    )

    if temperature.shape != expected_shape:
        raise ValueError(
            f"Unexpected grid shape: {temperature.shape}; "
            f"expected {expected_shape}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    grid_path = OUTPUT_DIR / "temperature_grid.npy"
    metadata_path = OUTPUT_DIR / "temperature_grid_metadata.json"

    np.save(grid_path, temperature)

    metadata = {
        "project": "AeroTwin_PINN",
        "description": (
            "PINN-predicted temperature field for the synthetic "
            "2D transient heat-transfer benchmark."
        ),
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "training_epochs": int(checkpoint["epochs"]),
        "grid_shape": list(temperature.shape),
        "array_dimension_order": ["time", "y", "x"],
        "coordinate_units": {
            "x": "meters",
            "y": "meters",
            "time": "seconds",
        },
        "temperature_unit": "Kelvin",
        "x_coordinates_m": x_values.tolist(),
        "y_coordinates_m": y_values.tolist(),
        "time_coordinates_s": TIME_VALUES.tolist(),
        "grid_spacing_m": {
            "x": float(x_values[1] - x_values[0]),
            "y": float(y_values[1] - y_values[0]),
        },
        "temperature_statistics_K": {
            "minimum": float(temperature.min()),
            "maximum": float(temperature.max()),
            "mean": float(temperature.mean()),
        },
        "prediction_count": int(temperature.size),
        "finite_values": bool(np.isfinite(temperature).all()),
        "data_file": grid_path.name,
    }

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nEXPORT SUCCESSFUL")
    print("-----------------")
    print("Grid shape:", temperature.shape)
    print("Prediction count:", temperature.size)
    print(f"Minimum temperature: {temperature.min():.4f} K")
    print(f"Maximum temperature: {temperature.max():.4f} K")
    print(f"Mean temperature: {temperature.mean():.4f} K")
    print("Grid file:", grid_path)
    print("Metadata file:", metadata_path)


if __name__ == "__main__":
    main()
