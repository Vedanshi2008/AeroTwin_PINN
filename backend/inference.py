from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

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


def resolve_checkpoint_path(checkpoint_path: str | Path | None = None) -> Path:
    if checkpoint_path is not None:
        return Path(checkpoint_path)
    return (
        CHECKPOINT_PATH
        if CHECKPOINT_PATH.is_file()
        else FALLBACK_CHECKPOINT_PATH
    )


def load_model(
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
):
    device = torch.device(device)
    path = resolve_checkpoint_path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ThermalPINN(
        layers=checkpoint.get("layers", [3, 64, 64, 64, 1])
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint, path


def predict_batch(
    model: torch.nn.Module,
    points: Sequence[Sequence[float]] | np.ndarray,
    device: str | torch.device = "cpu",
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """Run batched temperature predictions and return a NumPy array."""
    points_array = np.asarray(points, dtype=np.float32)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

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


def predict_point(
    model: torch.nn.Module,
    x_m: float,
    y_m: float,
    time_s: float,
    device: str | torch.device = "cpu",
) -> float:
    """Predict one in-domain coordinate using an already-loaded model."""
    coordinates = np.asarray([x_m, y_m, time_s], dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError("Point coordinates must be finite.")
    if not (X_MIN <= x_m <= X_MAX):
        raise ValueError(f"x_m must be between {X_MIN} and {X_MAX}.")
    if not (Y_MIN <= y_m <= Y_MAX):
        raise ValueError(f"y_m must be between {Y_MIN} and {Y_MAX}.")
    if not (0.0 <= time_s <= 10.0):
        raise ValueError("time_s must be between 0.0 and 10.0.")

    prediction = predict_batch(
        model,
        [[x_m, y_m, time_s]],
        device=device,
        batch_size=1,
    )
    return float(prediction[0, 0])


@lru_cache(maxsize=2)
def _load_cached_model(checkpoint_path: str, modified_ns: int) -> ThermalPINN:
    checkpoint = Path(checkpoint_path)
    if checkpoint.stat().st_mtime_ns != modified_ns:
        raise RuntimeError(
            f"Checkpoint changed while loading: {checkpoint}"
        )
    model, _, _ = load_model("cpu", checkpoint_path)
    return model


def predict_checkpoint_point(x_m: float, y_m: float, time_s: float) -> float:
    """Predict one point using a cached best (or fallback) checkpoint."""
    checkpoint_path = resolve_checkpoint_path()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model = _load_cached_model(
        str(checkpoint_path.resolve()),
        checkpoint_path.stat().st_mtime_ns,
    )
    return predict_point(model, x_m, y_m, time_s)


def generate_blade_thermal_grid(
    model: torch.nn.Module,
    device: str | torch.device = "cpu",
    x_values: np.ndarray | None = None,
    y_values: np.ndarray | None = None,
    time_values: np.ndarray | None = None,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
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
    model: torch.nn.Module,
    device: str | torch.device = "cpu",
    x_values: np.ndarray | None = None,
    y_values: np.ndarray | None = None,
) -> np.ndarray:
    """Backward-compatible name for the 21-step inference grid."""
    return generate_blade_thermal_grid(
        model,
        device=device,
        x_values=x_values,
        y_values=y_values,
        time_values=TIME_VALUES,
    )


def export_temperature_grid(
    output_dir: str | Path = OUTPUT_DIR,
    checkpoint_path: str | Path | None = None,
    batch_size: int = BATCH_SIZE,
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
