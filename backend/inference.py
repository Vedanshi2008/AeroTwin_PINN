import json
from pathlib import Path

import numpy as np
import torch

from backend.models.pinn_model import ThermalPINN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "thermal_pinn_best.pth"
FALLBACK_CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "thermal_pinn_day2.pth"
OUTPUT_DIR = PROJECT_ROOT / "results" / "temperature_grid"

X_MIN, X_MAX, X_POINTS = 0.0, 0.1, 51
Y_MIN, Y_MAX, Y_POINTS = 0.0, 0.06, 31
TIME_VALUES = np.linspace(0.0, 10.0, 21, dtype=np.float32)
BATCH_SIZE = 4096


def load_model(device="cpu", checkpoint_path=None):
    device = torch.device(device)
    path = Path(checkpoint_path) if checkpoint_path is not None else (
        CHECKPOINT_PATH
        if CHECKPOINT_PATH.is_file()
        else FALLBACK_CHECKPOINT_PATH
    )
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ThermalPINN(
        layers=checkpoint.get("layers", [3, 64, 64, 64, 1])
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, path


def predict_batch(model, points, device="cpu", batch_size=BATCH_SIZE):
    """Run batched temperature predictions and return a NumPy array."""
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")

    device = torch.device(device)
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(points_array), batch_size):
            batch = torch.from_numpy(
                points_array[start:start + batch_size]
            ).to(device)
            predictions.append(model(batch).cpu().numpy())

    if not predictions:
        return np.empty((0, 1), dtype=np.float32)
    return np.concatenate(predictions, axis=0)


def generate_blade_thermal_grid(
    model,
    device="cpu",
    x_values=None,
    y_values=None,
    time_values=None,
    batch_size=BATCH_SIZE,
):
    """Generate a batched [time, y, x] thermal grid."""
    x_values = np.asarray(
        x_values if x_values is not None
        else np.linspace(X_MIN, X_MAX, X_POINTS, dtype=np.float32),
        dtype=np.float32,
    )
    y_values = np.asarray(
        y_values if y_values is not None
        else np.linspace(Y_MIN, Y_MAX, Y_POINTS, dtype=np.float32),
        dtype=np.float32,
    )
    time_values = np.asarray(
        time_values if time_values is not None else TIME_VALUES,
        dtype=np.float32,
    )

    time_grid, y_grid, x_grid = np.meshgrid(
        time_values,
        y_values,
        x_values,
        indexing="ij",
    )
    points = np.column_stack((
        x_grid.ravel(),
        y_grid.ravel(),
        time_grid.ravel(),
    ))
    predictions = predict_batch(
        model,
        points,
        device=device,
        batch_size=batch_size,
    )
    temperature = predictions.reshape(
        len(time_values),
        len(y_values),
        len(x_values),
    )
    return temperature


def generate_temperature_grid(
    model,
    device="cpu",
    x_values=None,
    y_values=None,
):
    """Backward-compatible name for the 21-step inference grid."""
    return generate_blade_thermal_grid(
        model,
        device=device,
        x_values=x_values,
        y_values=y_values,
        time_values=TIME_VALUES,
    )


def export_temperature_grid(
    output_dir=OUTPUT_DIR,
    checkpoint_path=None,
    batch_size=BATCH_SIZE,
):
    output_dir = Path(output_dir)
    device = torch.device("cpu")
    model, checkpoint, resolved_checkpoint = load_model(
        device,
        checkpoint_path,
    )
    x_values = np.linspace(X_MIN, X_MAX, X_POINTS, dtype=np.float32)
    y_values = np.linspace(Y_MIN, Y_MAX, Y_POINTS, dtype=np.float32)
    temperature = generate_blade_thermal_grid(
        model,
        device=device,
        x_values=x_values,
        y_values=y_values,
        time_values=TIME_VALUES,
        batch_size=batch_size,
    )

    if not np.isfinite(temperature).all():
        raise ValueError("Temperature grid contains NaN or infinite values.")

    expected_shape = (len(TIME_VALUES), len(y_values), len(x_values))
    if temperature.shape != expected_shape:
        raise ValueError(
            f"Unexpected grid shape: {temperature.shape}; "
            f"expected {expected_shape}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    grid_path = output_dir / "temperature_grid.npy"
    metadata_path = output_dir / "temperature_grid_metadata.json"
    np.save(grid_path, temperature.astype(np.float32))

    metadata = {
        "project": "AeroTwin_PINN",
        "description": "Batched PINN-predicted 2D blade thermal field.",
        "checkpoint": str(resolved_checkpoint.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "training_epochs": int(checkpoint.get("epochs", 0)),
        "best_epoch": checkpoint.get("best_epoch"),
        "adaptive_loss_weights": {
            "lambda_sensor": checkpoint.get("lambda_sensor"),
            "lambda_pde": checkpoint.get("lambda_pde"),
            "lambda_boundary": checkpoint.get("lambda_boundary"),
            "lambda_initial": checkpoint.get("lambda_initial"),
        },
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

    return temperature, metadata, grid_path, metadata_path


def main():
    temperature, _, grid_path, metadata_path = export_temperature_grid()
    print("AeroTwin batched PINN inference completed.")
    print("Grid shape:", temperature.shape)
    print("Prediction count:", temperature.size)
    print("Grid file:", grid_path)
    print("Metadata file:", metadata_path)


if __name__ == "__main__":
    main()
