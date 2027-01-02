import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from backend.inference import predict_checkpoint_point


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRID_DIR = PROJECT_ROOT / "results" / "temperature_grid"
GRID_PATH = GRID_DIR / "temperature_grid.npy"
METADATA_PATH = GRID_DIR / "temperature_grid_metadata.json"
VALIDATION_METRICS_PATH = PROJECT_ROOT / "results" / "day3_validation_metrics.csv"
VOLUME_DEPTH_LENGTH_M = 0.03
VOLUME_DEPTH_POINTS = 17
VOLUME_DEPTH_AMPLITUDE_K = 15.0
THERMAL_DIFFUSIVITY_M2_PER_S = 5e-6

router = APIRouter()


def load_grid_data() -> tuple[np.ndarray, dict[str, Any]]:
    if not GRID_PATH.is_file() or not METADATA_PATH.is_file():
        raise FileNotFoundError(
            "Temperature grid is missing. Run "
            "'python -m backend.export_temperature_grid' first."
        )

    try:
        with METADATA_PATH.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
        temperature_grid = np.load(GRID_PATH, allow_pickle=False)
    except (json.JSONDecodeError, OSError, ValueError, EOFError) as exc:
        raise ValueError("Temperature grid artifacts are invalid.") from exc

    if not isinstance(metadata, dict):
        raise ValueError("Temperature grid metadata must be a JSON object.")

    shape = metadata.get("grid_shape")
    axis_order = metadata.get("array_dimension_order")
    times = metadata.get("time_coordinates_s")
    x_coordinates = metadata.get("x_coordinates_m")
    y_coordinates = metadata.get("y_coordinates_m")

    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(not isinstance(size, int) or size <= 0 for size in shape)
        or axis_order != ["time", "y", "x"]
        or not isinstance(times, list)
        or not isinstance(y_coordinates, list)
        or not isinstance(x_coordinates, list)
        or shape != [len(times), len(y_coordinates), len(x_coordinates)]
        or temperature_grid.shape != tuple(shape)
    ):
        raise ValueError("Temperature grid shape does not match its metadata.")

    if not np.issubdtype(temperature_grid.dtype, np.number):
        raise ValueError("Temperature grid is not numeric.")
    if not np.isfinite(temperature_grid).all():
        raise ValueError("Temperature grid contains invalid values.")

    for key, axis_values in (
        ("time_coordinates_s", times),
        ("x_coordinates_m", x_coordinates),
        ("y_coordinates_m", y_coordinates),
    ):
        try:
            axis = np.asarray(axis_values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Grid coordinates must be numeric.") from exc
        if not np.isfinite(axis).all():
            raise ValueError("Grid coordinates must be finite.")
        if len(axis) > 1 and not np.all(np.diff(axis) > 0):
            raise ValueError("Grid coordinates must be strictly increasing.")
        metadata[key] = axis.tolist()

    if metadata.get("temperature_unit") != "Kelvin":
        raise ValueError("Temperature grid metadata must use Kelvin.")

    grid_version = hashlib.sha256(temperature_grid.tobytes()).hexdigest()[:16]
    return temperature_grid, {**metadata, "grid_version": grid_version}


def generate_synthetic_temperature_volume(
    temperature_grid: np.ndarray,
    metadata: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extend the saved 2D field through depth with a synthetic diffusion mode."""
    z_coordinates = np.linspace(
        0.0,
        VOLUME_DEPTH_LENGTH_M,
        VOLUME_DEPTH_POINTS,
        dtype=np.float32,
    )
    times = np.asarray(metadata["time_coordinates_s"], dtype=np.float32)
    z_mode = (
        VOLUME_DEPTH_AMPLITUDE_K
        * np.sin(np.pi * z_coordinates / VOLUME_DEPTH_LENGTH_M)
    )
    time_decay = np.exp(
        -THERMAL_DIFFUSIVITY_M2_PER_S
        * (np.pi / VOLUME_DEPTH_LENGTH_M) ** 2
        * times
    )
    volume = (
        temperature_grid[:, np.newaxis, :, :]
        + time_decay[:, np.newaxis, np.newaxis, np.newaxis]
        * z_mode[np.newaxis, :, np.newaxis, np.newaxis]
    ).astype(np.float32)
    return volume, z_coordinates


def grid_health() -> dict[str, Any]:
    try:
        _, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        return {
            "status": "degraded",
            "grid_available": False,
            "detail": str(exc),
        }

    return {
        "status": "ok",
        "grid_available": True,
        "grid_version": metadata["grid_version"],
    }


def _load_validation_metrics() -> Optional[dict[str, float]]:
    if not VALIDATION_METRICS_PATH.is_file():
        return None

    metrics: dict[str, float] = {}
    try:
        with VALIDATION_METRICS_PATH.open(
            "r",
            encoding="utf-8",
            newline="",
        ) as file:
            for row in csv.DictReader(file):
                metrics[row["metric"]] = float(row["value"])
    except (KeyError, OSError, ValueError) as exc:
        raise ValueError("Validation metrics file is invalid.") from exc
    return metrics


@router.get("/api/health")
def prediction_health() -> dict[str, Any]:
    return grid_health()


@router.get("/api/predict/point")
@router.get("/predict/point")
def predict_temperature_point(
    x_m: float = Query(..., ge=0.0, le=0.1),
    y_m: float = Query(..., ge=0.0, le=0.06),
    time_s: float = Query(..., ge=0.0, le=10.0),
) -> dict[str, Any]:
    try:
        temperature = predict_checkpoint_point(x_m, y_m, time_s)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "x_m": x_m,
        "y_m": y_m,
        "time_s": time_s,
        "temperature_unit": "Kelvin",
        "temperature_K": temperature,
    }


@router.get("/api/metadata")
def get_metadata() -> dict[str, Any]:
    try:
        _, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return metadata


@router.get("/api/temperature")
def get_temperature(time_s: float = Query(..., ge=0.0, le=10.0)) -> dict[str, Any]:
    try:
        temperature_grid, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    time_values = metadata["time_coordinates_s"]
    matching_indices = [
        index
        for index, value in enumerate(time_values)
        if np.isclose(value, time_s, atol=1e-6)
    ]
    if not matching_indices:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported time. Available values: {time_values}",
        )

    time_index = matching_indices[0]
    temperature_slice = temperature_grid[time_index]
    return {
        "time_s": float(time_values[time_index]),
        "temperature_unit": metadata["temperature_unit"],
        "x_coordinates_m": metadata["x_coordinates_m"],
        "y_coordinates_m": metadata["y_coordinates_m"],
        "temperature_K": temperature_slice.tolist(),
        "shape": list(temperature_slice.shape),
        "minimum_temperature_K": float(temperature_slice.min()),
        "maximum_temperature_K": float(temperature_slice.max()),
        "grid_version": metadata["grid_version"],
    }


@router.get("/api/temperature-grid")
def get_temperature_grid() -> dict[str, Any]:
    try:
        temperature_grid, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "time_coordinates_s": metadata["time_coordinates_s"],
        "x_coordinates_m": metadata["x_coordinates_m"],
        "y_coordinates_m": metadata["y_coordinates_m"],
        "temperature_unit": metadata["temperature_unit"],
        "temperature_grid_K": temperature_grid.tolist(),
        "grid_shape": list(temperature_grid.shape),
        "grid_version": metadata["grid_version"],
    }


@router.get("/api/temperature-volume-grid")
def get_temperature_volume_grid() -> dict[str, Any]:
    try:
        temperature_grid, metadata = load_grid_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    temperature_volume, z_coordinates = generate_synthetic_temperature_volume(
        temperature_grid,
        metadata,
    )
    volume_version = hashlib.sha256(temperature_volume.tobytes()).hexdigest()[:16]
    return {
        "time_coordinates_s": metadata["time_coordinates_s"],
        "x_coordinates_m": metadata["x_coordinates_m"],
        "y_coordinates_m": metadata["y_coordinates_m"],
        "z_coordinates_m": z_coordinates.tolist(),
        "temperature_unit": metadata["temperature_unit"],
        "temperature_volume_K": temperature_volume.tolist(),
        "grid_shape": list(temperature_volume.shape),
        "minimum_temperature_K_by_time": temperature_volume.min(
            axis=(1, 2, 3),
        ).tolist(),
        "maximum_temperature_K_by_time": temperature_volume.max(
            axis=(1, 2, 3),
        ).tolist(),
        "array_dimension_order": ["time", "z", "y", "x"],
        "grid_version": metadata["grid_version"],
        "volume_version": volume_version,
        "is_synthetic": True,
        "data_source": "synthetic 3D extension of the saved 2D PINN grid",
        "synthetic_parameters": {
            "depth_length_m": VOLUME_DEPTH_LENGTH_M,
            "depth_points": VOLUME_DEPTH_POINTS,
            "depth_mode_amplitude_K": VOLUME_DEPTH_AMPLITUDE_K,
            "thermal_diffusivity_m2_per_s": THERMAL_DIFFUSIVITY_M2_PER_S,
        },
        "generation_method": (
            "2D PINN temperatures plus a decaying sinusoidal depth mode; "
            "not a trained 3D PINN or engine measurement"
        ),
    }


@router.get("/api/model-info")
def get_model_info() -> dict[str, Any]:
    try:
        _, metadata = load_grid_data()
        validation_metrics = _load_validation_metrics()
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "model_type": "ThermalPINN",
        "model_dimension": 2,
        "inputs": ["x_m", "y_m", "time_s"],
        "output": "temperature_K",
        "physics": "T_t = alpha * (T_xx + T_yy)",
        "thermal_diffusivity_m2_per_s": 5e-6,
        "training_data": "synthetic benchmark",
        "checkpoint": metadata.get("checkpoint"),
        "training_epochs": metadata.get("training_epochs"),
        "grid_version": metadata["grid_version"],
        "validation_metrics": validation_metrics,
        "limitations": [
            "The model is a 2D thermal benchmark, not a 3D engine solver.",
            "The 3D volume view is a synthetic depth extension, not a trained 3D prediction.",
            "The engine visualization is illustrative and has no validated CAD mapping.",
            "Thermal stress is not calculated.",
        ],
    }
