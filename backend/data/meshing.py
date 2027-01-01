"""Turbine blade geometry loading, meshing, inspection, and export."""

from __future__ import annotations

import argparse
import json
import re
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REFERENCE_DURATION_SECONDS = 10.0
REFERENCE_FRAME_COUNT = 21


@dataclass(frozen=True)
class Geometry:
    vertices: np.ndarray
    faces: np.ndarray


def validate_coordinates(
    points: np.ndarray,
    bounds: Sequence[Sequence[float]] | None = None,
) -> np.ndarray:
    """Validate coordinate shape, finite values, and optional axis bounds."""
    points_array = np.asarray(points, dtype=np.float64)
    if points_array.ndim != 2 or points_array.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3)")
    if points_array.shape[0] == 0:
        raise ValueError("Points must contain at least one coordinate")
    if np.isnan(points_array).any():
        raise ValueError("Points must not contain NaN values")
    if not np.isfinite(points_array).all():
        raise ValueError("Points must contain only finite values")

    minimum = points_array.min(axis=0)
    maximum = points_array.max(axis=0)
    if np.any(minimum > maximum):
        raise ValueError("Coordinate minimum bounds cannot exceed maximum bounds")

    if bounds is not None:
        if len(bounds) != 3:
            raise ValueError("bounds must contain exactly three axis bounds")
        for axis, (axis_name, axis_bounds) in enumerate(
            zip(("x", "y", "z"), bounds)
        ):
            if len(axis_bounds) != 2:
                raise ValueError(f"{axis_name}_bounds must contain exactly two values")
            lower, upper = axis_bounds
            if not np.isfinite(lower) or not np.isfinite(upper):
                raise ValueError(f"{axis_name}_bounds must contain finite values")
            if lower > upper:
                raise ValueError(f"{axis_name}_bounds must be in ascending order")

            scale = max(1.0, abs(lower), abs(upper))
            tolerance = 16.0 * np.finfo(np.float64).eps * scale
            if minimum[axis] < lower - tolerance or maximum[axis] > upper + tolerance:
                raise ValueError(
                    f"{axis_name} coordinates {minimum[axis]:.17g} to "
                    f"{maximum[axis]:.17g} exceed bounds [{lower:.17g}, {upper:.17g}]"
                )
    return points_array


def generate_coordinate_grid(
    x_bounds: Sequence[float] = (0.0, 1.0),
    y_bounds: Sequence[float] = (0.0, 1.0),
    z_bounds: Sequence[float] = (0.0, 1.0),
    points_per_axis: Sequence[int] = (10, 10, 10),
) -> np.ndarray:
    """Return points for a rectangular 3D grid, shape ``(N, 3)``."""
    bounds = (x_bounds, y_bounds, z_bounds)
    for axis_name, axis_bounds in zip(("x", "y", "z"), bounds):
        if len(axis_bounds) != 2:
            raise ValueError(f"{axis_name}_bounds must contain exactly two values")
        lower, upper = axis_bounds
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError(f"{axis_name}_bounds must contain finite values")
        if lower > upper:
            raise ValueError(f"{axis_name}_bounds must be in ascending order")

    if len(points_per_axis) != 3:
        raise ValueError("points_per_axis must contain exactly three values")
    if any(
        not isinstance(count, (int, np.integer)) or count <= 0
        for count in points_per_axis
    ):
        raise ValueError("points_per_axis values must be positive integers")

    axes = [
        np.linspace(bounds[i][0], bounds[i][1], int(points_per_axis[i]))
        for i in range(3)
    ]
    x_grid, y_grid, z_grid = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack((x_grid.ravel(), y_grid.ravel(), z_grid.ravel()))
    return validate_coordinates(points, bounds)


def _obj_vertex_indices(values: list[str], vertex_count: int) -> list[int]:
    indices = []
    for value in values:
        index = int(value.split("/", 1)[0])
        if index < 0:
            index = vertex_count + index
        else:
            index -= 1
        if index < 0 or index >= vertex_count:
            raise ValueError(f"OBJ face references invalid vertex index {index + 1}")
        indices.append(index)
    return indices


def load_obj(path: Path) -> Geometry:
    if not path.is_file():
        raise FileNotFoundError(f"OBJ file not found: {path}")
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            try:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError as exc:
                raise ValueError(f"Invalid OBJ vertex on line {line_number}") from exc
        elif parts[0] == "f" and len(parts) >= 4:
            indices = _obj_vertex_indices(parts[1:], len(vertices))
            for i in range(1, len(indices) - 1):
                faces.append([indices[0], indices[i], indices[i + 1]])

    if not vertices:
        raise ValueError(f"No vertices found in OBJ file: {path}")
    face_array = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    return Geometry(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=face_array,
    )


def _load_binary_stl(path: Path) -> Geometry:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"Invalid binary STL file: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + triangle_count * 50
    if expected_size != len(data):
        raise ValueError(
            f"Invalid binary STL size: expected {expected_size} bytes, got {len(data)}"
        )

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    offset = 84
    for _ in range(triangle_count):
        offset += 12
        indices = []
        for _ in range(3):
            vertices.append(list(struct.unpack_from("<fff", data, offset)))
            indices.append(len(vertices) - 1)
            offset += 12
        faces.append(indices)
        offset += 2
    return Geometry(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def _load_ascii_stl(path: Path) -> Geometry:
    text = path.read_text(encoding="utf-8", errors="replace")
    vertex_pattern = re.compile(
        r"^\s*vertex\s+([^\s]+)\s+([^\s]+)\s+([^\s]+)", re.MULTILINE | re.IGNORECASE
    )
    values = vertex_pattern.findall(text)
    if not values:
        raise ValueError(f"No vertices found in STL file: {path}")

    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for i in range(0, len(values), 3):
        if i + 2 >= len(values):
            raise ValueError(f"Incomplete triangle in STL file: {path}")
        indices = []
        for value in values[i : i + 3]:
            try:
                vertex = [float(component) for component in value]
            except ValueError as exc:
                raise ValueError(f"Invalid vertex coordinates in STL file: {path}") from exc
            vertices.append(vertex)
            indices.append(len(vertices) - 1)
        faces.append(indices)
    return Geometry(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def load_stl(path: Path) -> Geometry:
    if not path.is_file():
        raise FileNotFoundError(f"STL file not found: {path}")
    data = path.read_bytes()
    if len(data) >= 84:
        triangle_count = struct.unpack_from("<I", data, 80)[0]
        if 84 + triangle_count * 50 == len(data):
            return _load_binary_stl(path)
    return _load_ascii_stl(path)


def load_geometry(path: str | Path) -> Geometry:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".obj":
        return load_obj(file_path)
    if suffix == ".stl":
        return load_stl(file_path)
    raise ValueError(f"Unsupported geometry format: {suffix or '(none)'}")


def inspect_geometry(geometry: Geometry) -> dict:
    vertices = np.asarray(geometry.vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("Geometry vertices must have shape (N, 3)")
    if not np.isfinite(vertices).all():
        raise ValueError("Geometry vertices must contain only finite values")
    faces = np.asarray(geometry.faces)
    if faces.size == 0:
        faces = faces.reshape(0, 3)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Geometry faces must have shape (N, 3)")
    summary = {
        "vertex_count": int(vertices.shape[0]),
        "face_count": int(faces.shape[0]),
        "bounds_min": vertices.min(axis=0).tolist(),
        "bounds_max": vertices.max(axis=0).tolist(),
        "centroid": vertices.mean(axis=0).tolist(),
    }
    print(
        f"Vertices: {summary['vertex_count']} | Faces: {summary['face_count']} "
        f"| Bounds: {summary['bounds_min']} to {summary['bounds_max']}"
    )
    print(f"Centroid: {summary['centroid']}")
    return summary


def generate_parametric_turbine_blade(
    span_segments: int = 40,
    chord_segments: int = 20,
    blade_dimensions: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a simple twisted turbine blade surface and triangle faces."""
    if span_segments < 2 or chord_segments < 2:
        raise ValueError("span_segments and chord_segments must be at least 2")

    s = np.linspace(0.0, 1.0, span_segments + 1)
    u = np.linspace(-1.0, 1.0, chord_segments + 1)
    chord = 0.55 * (1.0 - 0.45 * s)
    thickness = 0.10 * (1.0 - 0.65 * s)
    twist = np.deg2rad(35.0 - 25.0 * s)

    points = []
    faces = []
    side_offset = (span_segments + 1) * (chord_segments + 1)
    for side in (-1.0, 1.0):
        for i, span in enumerate(s):
            for j, chord_position in enumerate(u):
                camber = 0.08 * (1.0 - chord_position * chord_position)
                radial = chord[i] * chord_position
                x = radial * np.cos(twist[i]) - camber * np.sin(twist[i])
                z = radial * np.sin(twist[i]) + camber * np.cos(twist[i])
                y = span
                z += side * thickness[i] * (1.0 - chord_position * chord_position)
                points.append([x, y, z])

    width = chord_segments + 1
    for side_start in (0, side_offset):
        for i in range(span_segments):
            for j in range(chord_segments):
                a = side_start + i * width + j
                b = side_start + (i + 1) * width + j
                c = side_start + (i + 1) * width + j + 1
                d = side_start + i * width + j + 1
                faces.extend([[a, b, d], [b, c, d]])
    points_array = np.asarray(points, dtype=np.float64)
    if blade_dimensions is not None:
        if len(blade_dimensions) != 3:
            raise ValueError("blade_dimensions must contain exactly three values")
        dimensions = np.asarray(blade_dimensions, dtype=np.float64)
        if not np.isfinite(dimensions).all():
            raise ValueError("blade_dimensions must contain finite values")
        if np.any(dimensions <= 0):
            raise ValueError("blade_dimensions values must be positive")

        # Scale each coordinate axis independently so the generated blade has
        # the requested chord, span, and thickness dimensions from (0, 0, 0).
        minimum = points_array.min(axis=0)
        maximum = points_array.max(axis=0)
        spans = maximum - minimum
        if np.any(spans <= np.finfo(np.float64).eps):
            raise ValueError("Generated blade must have a non-zero extent on each axis")
        points_array = (points_array - minimum) / spans * dimensions

    return points_array, np.asarray(faces, dtype=np.int64)


def verify_blade_boundaries(
    points: np.ndarray,
    blade_dimensions: Sequence[float],
    tolerance: float = 1e-12,
) -> dict:
    """Verify that a 3D blade mesh aligns with dimensions measured from zero."""
    points_array = validate_coordinates(points)
    if len(blade_dimensions) != 3:
        raise ValueError("blade_dimensions must contain exactly three values")
    dimensions = np.asarray(blade_dimensions, dtype=np.float64)
    if not np.isfinite(dimensions).all():
        raise ValueError("blade_dimensions must contain finite values")
    if np.any(dimensions <= 0):
        raise ValueError("blade_dimensions values must be positive")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be a finite non-negative value")

    minimum = points_array.min(axis=0)
    maximum = points_array.max(axis=0)
    expected_minimum = np.zeros(3)
    expected_maximum = dimensions
    if (
        not np.allclose(minimum, expected_minimum, atol=tolerance, rtol=0)
        or not np.allclose(maximum, expected_maximum, atol=tolerance, rtol=0)
    ):
        raise ValueError(
            "Blade mesh bounds "
            f"{minimum.tolist()} to {maximum.tolist()} do not align with "
            f"[0, 0, 0] to {dimensions.tolist()} within tolerance {tolerance}"
        )

    return {
        "bounds_min": minimum.tolist(),
        "bounds_max": maximum.tolist(),
        "dimensions": (maximum - minimum).tolist(),
    }


def export_coordinate_grid(
    points: np.ndarray,
    output_dir: str | Path,
    json_name: str = "coordinate_grid.json",
    numpy_name: str = "coordinate_grid.npy",
    temperature_numpy_name: str = "temperature_grid.npy",
) -> tuple[Path, Path, Path]:
    """Export points and dummy temperature scalars as NPY and frontend JSON."""
    points_array = validate_coordinates(points)

    bounds_min = points_array.min(axis=0)
    bounds_max = points_array.max(axis=0)
    normalized = np.empty_like(points_array)
    for axis in range(3):
        span = bounds_max[axis] - bounds_min[axis]
        normalized[:, axis] = (
            0.5
            if span <= np.finfo(np.float64).eps
            else (points_array[:, axis] - bounds_min[axis]) / span
        )
    temperatures = 300.0 + 50.0 * normalized.mean(axis=1)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / json_name
    numpy_path = directory / numpy_name
    temperature_numpy_path = directory / temperature_numpy_name
    np.save(numpy_path, points_array)
    np.save(temperature_numpy_path, temperatures)
    payload = {
        "shape": list(points_array.shape),
        "columns": ["x", "y", "z"],
        "points": points_array.tolist(),
        "temperature": temperatures.tolist(),
        "scalar_columns": ["temperature"],
    }
    json_path.write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8",
    )
    return json_path, numpy_path, temperature_numpy_path


def generate_reference_time_steps(
    duration_seconds: float = REFERENCE_DURATION_SECONDS,
    frame_count: int = REFERENCE_FRAME_COUNT,
) -> np.ndarray:
    """Return evenly spaced reference time steps, including both endpoints."""
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration_seconds must be a finite positive value")
    if (
        not isinstance(frame_count, (int, np.integer))
        or isinstance(frame_count, bool)
        or frame_count < 2
    ):
        raise ValueError("frame_count must be an integer of at least 2")
    return np.linspace(0.0, float(duration_seconds), int(frame_count), dtype=np.float64)


def generate_reference_grid_dataset(
    points: np.ndarray,
    duration_seconds: float = REFERENCE_DURATION_SECONDS,
    frame_count: int = REFERENCE_FRAME_COUNT,
) -> dict[str, np.ndarray]:
    """Create pre-computed coordinates and temperatures for each reference frame."""
    points_array = validate_coordinates(points)
    time_steps = generate_reference_time_steps(duration_seconds, frame_count)

    bounds_min = points_array.min(axis=0)
    bounds_max = points_array.max(axis=0)
    spans = bounds_max - bounds_min
    normalized = np.empty_like(points_array)
    for axis in range(3):
        normalized[:, axis] = (
            0.5
            if spans[axis] <= np.finfo(np.float64).eps
            else (points_array[:, axis] - bounds_min[axis]) / spans[axis]
        )

    base_temperature = 300.0 + 50.0 * normalized.mean(axis=1)
    phase = 2.0 * np.pi * time_steps / float(duration_seconds)
    temperatures = (
        base_temperature[np.newaxis, :]
        + 12.0 * np.sin(phase)[:, np.newaxis] * normalized[:, 0][np.newaxis, :]
        + 7.0 * np.cos(phase)[:, np.newaxis] * normalized[:, 2][np.newaxis, :]
    )
    coordinates = np.broadcast_to(
        points_array,
        (time_steps.size, *points_array.shape),
    ).copy()

    return {
        "time_steps": time_steps,
        "coordinates": coordinates,
        "temperatures": temperatures,
    }


def export_reference_grid_dataset(
    points: np.ndarray,
    output_dir: str | Path,
    npz_name: str = "reference_grid_dataset.npz",
    json_name: str = "reference_grid_dataset.json",
    duration_seconds: float = REFERENCE_DURATION_SECONDS,
    frame_count: int = REFERENCE_FRAME_COUNT,
) -> tuple[Path, Path]:
    """Export a multi-frame reference dataset as compressed NPZ and JSON."""
    dataset = generate_reference_grid_dataset(
        points,
        duration_seconds=duration_seconds,
        frame_count=frame_count,
    )
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    npz_path = directory / npz_name
    json_path = directory / json_name
    np.savez_compressed(
        npz_path,
        time_steps=dataset["time_steps"],
        coordinates=dataset["coordinates"],
        temperatures=dataset["temperatures"],
    )
    payload = {
        "duration_seconds": float(duration_seconds),
        "frame_count": int(frame_count),
        "time_steps": dataset["time_steps"].tolist(),
        "coordinate_shape": list(dataset["coordinates"].shape),
        "temperature_shape": list(dataset["temperatures"].shape),
        "coordinates": dataset["coordinates"].tolist(),
        "temperatures": dataset["temperatures"].tolist(),
    }
    json_path.write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8",
    )
    return npz_path, json_path


def verify_reference_grid_dataset_files(
    output_dir: str | Path,
    npz_name: str = "reference_grid_dataset.npz",
    json_name: str = "reference_grid_dataset.json",
) -> dict:
    """Load and verify matching NPZ and JSON reference grid artifacts."""
    directory = Path(output_dir)
    npz_path = directory / npz_name
    json_path = directory / json_name
    if not npz_path.is_file():
        raise FileNotFoundError(f"Reference NPZ file not found: {npz_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Reference JSON file not found: {json_path}")

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(npz_path, allow_pickle=False) as archive:
            time_steps = np.asarray(archive["time_steps"], dtype=np.float64)
            coordinates = np.asarray(archive["coordinates"], dtype=np.float64)
            temperatures = np.asarray(archive["temperatures"], dtype=np.float64)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("Unable to load generated reference grid files") from exc

    if not isinstance(payload, dict):
        raise ValueError("Reference JSON must contain an object")
    try:
        json_time_steps = np.asarray(payload["time_steps"], dtype=np.float64)
        json_coordinates = np.asarray(payload["coordinates"], dtype=np.float64)
        json_temperatures = np.asarray(payload["temperatures"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Reference JSON contains invalid array data") from exc

    if time_steps.ndim != 1 or time_steps.size < 2:
        raise ValueError("Reference NPZ time_steps must have shape (F,)")
    if coordinates.ndim != 3 or coordinates.shape[2] != 3:
        raise ValueError("Reference NPZ coordinates must have shape (F, N, 3)")
    if temperatures.ndim != 2 or temperatures.shape != coordinates.shape[:2]:
        raise ValueError("Reference NPZ temperatures must have shape (F, N)")
    if coordinates.shape[0] != time_steps.size:
        raise ValueError("Reference NPZ frame count differs from time_steps")
    if not np.isfinite(time_steps).all():
        raise ValueError("Reference NPZ time_steps must contain finite values")
    if not np.isfinite(coordinates).all():
        raise ValueError("Reference NPZ coordinates must contain finite values")
    if not np.isfinite(temperatures).all():
        raise ValueError("Reference NPZ temperatures must contain finite values")
    if not np.array_equal(time_steps, json_time_steps):
        raise ValueError("Reference NPZ time_steps differ from JSON")
    if not np.array_equal(coordinates, json_coordinates):
        raise ValueError("Reference NPZ coordinates differ from JSON")
    if not np.array_equal(temperatures, json_temperatures):
        raise ValueError("Reference NPZ temperatures differ from JSON")
    if payload.get("frame_count") != int(time_steps.size):
        raise ValueError("Reference JSON frame_count differs from time_steps")
    if payload.get("coordinate_shape") != list(coordinates.shape):
        raise ValueError("Reference JSON coordinate_shape differs from coordinates")
    if payload.get("temperature_shape") != list(temperatures.shape):
        raise ValueError("Reference JSON temperature_shape differs from temperatures")

    return {
        "frame_count": int(time_steps.size),
        "point_count": int(coordinates.shape[1]),
        "duration_seconds": float(time_steps[-1]),
        "coordinate_shape": list(coordinates.shape),
        "temperature_shape": list(temperatures.shape),
    }


def compute_validation_metrics(
    predictions: np.ndarray,
    reference: np.ndarray,
) -> dict:
    """Compute global and per-frame error metrics for matched prediction arrays."""
    prediction_array = np.asarray(predictions, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if prediction_array.ndim != 2 or reference_array.ndim != 2:
        raise ValueError("Predictions and reference must have shape (F, N)")
    if prediction_array.shape != reference_array.shape:
        raise ValueError(
            "Predictions and reference must have identical shape (F, N)"
        )
    if prediction_array.shape[0] == 0 or prediction_array.shape[1] == 0:
        raise ValueError("Predictions and reference must not be empty")
    if not np.isfinite(prediction_array).all():
        raise ValueError("Predictions must contain only finite values")
    if not np.isfinite(reference_array).all():
        raise ValueError("Reference values must contain only finite values")

    error = prediction_array - reference_array
    absolute_error = np.abs(error)
    squared_error = error * error
    reference_norm = np.linalg.norm(reference_array, axis=1)
    error_norm = np.linalg.norm(error, axis=1)
    per_frame = []
    for frame_index in range(reference_array.shape[0]):
        relative_l2 = (
            0.0
            if reference_norm[frame_index] == 0.0
            and error_norm[frame_index] == 0.0
            else (
                float(error_norm[frame_index] / reference_norm[frame_index])
                if reference_norm[frame_index] != 0.0
                else None
            )
        )
        per_frame.append(
            {
                "frame_index": frame_index,
                "mae": float(np.mean(absolute_error[frame_index])),
                "rmse": float(np.sqrt(np.mean(squared_error[frame_index]))),
                "relative_l2": relative_l2,
                "max_absolute_error": float(np.max(absolute_error[frame_index])),
            }
        )

    global_reference_norm = np.linalg.norm(reference_array)
    global_error_norm = np.linalg.norm(error)
    global_relative_l2 = (
        0.0
        if global_reference_norm == 0.0 and global_error_norm == 0.0
        else (
            float(global_error_norm / global_reference_norm)
            if global_reference_norm != 0.0
            else None
        )
    )
    return {
        "global": {
            "mae": float(np.mean(absolute_error)),
            "rmse": float(np.sqrt(np.mean(squared_error))),
            "relative_l2": global_relative_l2,
            "max_absolute_error": float(np.max(absolute_error)),
        },
        "per_frame": per_frame,
    }


def export_validation_metrics_report(
    predictions: np.ndarray,
    reference: np.ndarray,
    output_path: str | Path,
    time_steps: np.ndarray | None = None,
    prediction_source: str = "prediction_array",
    reference_source: str = "reference_array",
) -> Path:
    """Compute metrics and export a validation JSON report."""
    metrics = compute_validation_metrics(predictions, reference)
    report = {
        "schema_version": 1,
        "prediction_source": prediction_source,
        "reference_source": reference_source,
        "shape": list(np.asarray(predictions).shape),
        "global": metrics["global"],
        "per_frame": metrics["per_frame"],
    }
    if time_steps is not None:
        time_steps_array = np.asarray(time_steps, dtype=np.float64)
        if time_steps_array.ndim != 1 or time_steps_array.size != len(
            metrics["per_frame"]
        ):
            raise ValueError("time_steps must have one value per frame")
        if not np.isfinite(time_steps_array).all():
            raise ValueError("time_steps must contain only finite values")
        for frame, time_step in zip(report["per_frame"], time_steps_array):
            frame["time_step"] = float(time_step)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, allow_nan=False, indent=2),
        encoding="utf-8",
    )
    return path


def verify_coordinate_grid_files(
    output_dir: str | Path,
    json_name: str = "coordinate_grid.json",
    numpy_name: str = "coordinate_grid.npy",
    temperature_numpy_name: str = "temperature_grid.npy",
) -> dict:
    """Load and verify generated coordinate and temperature grid artifacts."""
    directory = Path(output_dir)
    json_path = directory / json_name
    numpy_path = directory / numpy_name
    temperature_numpy_path = directory / temperature_numpy_name

    for path in (json_path, numpy_path, temperature_numpy_path):
        if not path.is_file():
            raise FileNotFoundError(f"Grid file not found: {path}")

    def reject_non_finite_json(value: str) -> None:
        raise ValueError(f"coordinate_grid JSON contains non-finite value {value}")

    try:
        payload = json.loads(
            json_path.read_text(encoding="utf-8"),
            parse_constant=reject_non_finite_json,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid coordinate_grid JSON: {json_path}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"coordinate_grid JSON must contain an object: {json_path}")

    def contains_boolean(value: object) -> bool:
        if isinstance(value, bool):
            return True
        if isinstance(value, list):
            return any(contains_boolean(item) for item in value)
        return False

    if contains_boolean(payload.get("points")) or contains_boolean(
        payload.get("temperature")
    ):
        raise ValueError(
            "coordinate_grid JSON points and temperatures must be numeric arrays"
        )

    try:
        json_points = np.asarray(payload["points"], dtype=np.float64)
        json_temperatures = np.asarray(payload["temperature"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "coordinate_grid JSON must contain numeric 'points' and 'temperature' arrays"
        ) from exc

    if json_points.ndim != 2 or json_points.shape[1] != 3:
        raise ValueError("coordinate_grid JSON points must have shape (N, 3)")
    if json_points.shape[0] == 0:
        raise ValueError("coordinate_grid JSON points must not be empty")
    if json_temperatures.ndim != 1 or json_temperatures.shape[0] != json_points.shape[0]:
        raise ValueError("coordinate_grid JSON temperatures must have shape (N,)")
    if payload.get("shape") != list(json_points.shape):
        raise ValueError("coordinate_grid JSON shape does not match its points")
    if not np.isfinite(json_points).all():
        raise ValueError("coordinate_grid JSON points must contain only finite values")
    if not np.isfinite(json_temperatures).all():
        raise ValueError("coordinate_grid JSON temperatures must contain only finite values")

    try:
        raw_numpy_points = np.load(numpy_path, allow_pickle=False)
        raw_numpy_temperatures = np.load(temperature_numpy_path, allow_pickle=False)
        if not isinstance(raw_numpy_points, np.ndarray) or raw_numpy_points.dtype.kind not in "iuf":
            raise ValueError("coordinate_grid.npy must contain a numeric array")
        if (
            not isinstance(raw_numpy_temperatures, np.ndarray)
            or raw_numpy_temperatures.dtype.kind not in "iuf"
        ):
            raise ValueError("temperature_grid.npy must contain a numeric array")
        numpy_points = np.asarray(raw_numpy_points, dtype=np.float64)
        numpy_temperatures = np.asarray(raw_numpy_temperatures, dtype=np.float64)
    except (OSError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError("Unable to load generated coordinate grid NPY files") from exc

    if numpy_points.ndim != 2 or numpy_points.shape[1] != 3:
        raise ValueError("coordinate_grid.npy must have shape (N, 3)")
    if numpy_points.shape[0] == 0:
        raise ValueError("coordinate_grid.npy must not be empty")
    if numpy_temperatures.ndim != 1 or numpy_temperatures.shape[0] != numpy_points.shape[0]:
        raise ValueError("temperature_grid.npy must have shape (N,)")
    if not np.isfinite(numpy_points).all():
        raise ValueError("coordinate_grid.npy must contain only finite values")
    if not np.isfinite(numpy_temperatures).all():
        raise ValueError("temperature_grid.npy must contain only finite values")

    if numpy_points.shape != json_points.shape:
        raise ValueError("coordinate_grid.npy shape differs from coordinate_grid JSON")
    if numpy_temperatures.shape != json_temperatures.shape:
        raise ValueError(
            "temperature_grid.npy shape differs from coordinate_grid JSON"
        )
    if not np.array_equal(numpy_points, json_points):
        raise ValueError("coordinate_grid.npy differs from coordinate_grid JSON")
    if not np.array_equal(numpy_temperatures, json_temperatures):
        raise ValueError("temperature_grid.npy differs from coordinate_grid JSON")

    return {
        "point_count": int(numpy_points.shape[0]),
        "coordinate_shape": list(numpy_points.shape),
        "temperature_shape": list(numpy_temperatures.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, help="Input OBJ or STL file")
    parser.add_argument("--parametric", action="store_true", help="Generate a parametric blade")
    parser.add_argument("--output-dir", type=Path, default=Path("backend/data/generated"))
    parser.add_argument("--points-per-axis", nargs=3, type=int, default=(10, 10, 10))
    parser.add_argument(
        "--blade-dimensions",
        nargs=3,
        type=float,
        metavar=("CHORD", "SPAN", "THICKNESS"),
        help="Scale the parametric blade to x/y/z dimensions",
    )
    parser.add_argument(
        "--reference-duration",
        type=float,
        default=REFERENCE_DURATION_SECONDS,
        help="Reference playback duration in seconds",
    )
    parser.add_argument(
        "--reference-frame-count",
        type=int,
        default=REFERENCE_FRAME_COUNT,
        help="Number of pre-computed reference frames",
    )
    parser.add_argument(
        "--prediction-file",
        type=Path,
        help="Prediction .npy or .npz file with shape (F, N)",
    )
    parser.add_argument(
        "--metrics-report",
        type=Path,
        default=Path("backend/data/generated/validation_metrics.json"),
        help="Validation metrics JSON report path",
    )
    args = parser.parse_args()

    if args.geometry:
        geometry = load_geometry(args.geometry)
        inspect_geometry(geometry)
        minimum = geometry.vertices.min(axis=0)
        maximum = geometry.vertices.max(axis=0)
        axis_bounds = [(minimum[i], maximum[i]) for i in range(3)]
        points = generate_coordinate_grid(
            *axis_bounds, points_per_axis=args.points_per_axis
        )
    else:
        vertices, faces = generate_parametric_turbine_blade(
            blade_dimensions=args.blade_dimensions
        )
        inspect_geometry(Geometry(vertices, faces))
        points = vertices

    if args.blade_dimensions:
        verify_blade_boundaries(points, args.blade_dimensions)
        print(f"Verified blade boundaries for dimensions {args.blade_dimensions}")

    expected_bounds = None
    if args.geometry:
        minimum = geometry.vertices.min(axis=0)
        maximum = geometry.vertices.max(axis=0)
        expected_bounds = [(minimum[i], maximum[i]) for i in range(3)]
    else:
        minimum = points.min(axis=0)
        maximum = points.max(axis=0)
        expected_bounds = [(minimum[i], maximum[i]) for i in range(3)]
    validate_coordinates(points, expected_bounds)

    json_path, numpy_path, temperature_numpy_path = export_coordinate_grid(
        points, args.output_dir
    )
    verified = verify_coordinate_grid_files(args.output_dir)
    print(
        "Verified finite grid files "
        f"({verified['point_count']} points)"
    )
    print(f"Exported {points.shape[0]} points:")
    print(f"  JSON: {json_path}")
    print(f"  NPY:  {numpy_path}")
    print(f"  Temperature NPY: {temperature_numpy_path}")
    reference_npz_path, reference_json_path = export_reference_grid_dataset(
        points,
        args.output_dir,
        duration_seconds=args.reference_duration,
        frame_count=args.reference_frame_count,
    )
    reference_verified = verify_reference_grid_dataset_files(args.output_dir)
    print(
        "Verified reference dataset "
        f"({reference_verified['frame_count']} frames, "
        f"{reference_verified['point_count']} points)"
    )
    print(f"  Reference NPZ: {reference_npz_path}")
    print(f"  Reference JSON: {reference_json_path}")
    if args.prediction_file:
        prediction_path = args.prediction_file
        if prediction_path.suffix.lower() == ".npz":
            with np.load(prediction_path, allow_pickle=False) as archive:
                key = "predictions" if "predictions" in archive.files else "temperatures"
                if key not in archive.files:
                    raise KeyError(
                        "Prediction NPZ must contain 'predictions' or 'temperatures'"
                    )
                predictions = np.asarray(archive[key], dtype=np.float64)
        elif prediction_path.suffix.lower() == ".npy":
            predictions = np.asarray(
                np.load(prediction_path, allow_pickle=False),
                dtype=np.float64,
            )
        else:
            raise ValueError("Prediction file must have .npy or .npz suffix")
        with np.load(
            args.output_dir / "reference_grid_dataset.npz",
            allow_pickle=False,
        ) as reference_archive:
            reference_temperatures = np.asarray(
                reference_archive["temperatures"],
                dtype=np.float64,
            )
        report_path = export_validation_metrics_report(
            predictions,
            reference_temperatures,
            args.metrics_report,
            time_steps=generate_reference_time_steps(
                args.reference_duration,
                args.reference_frame_count,
            ),
            prediction_source=str(prediction_path),
            reference_source=str(args.output_dir / "reference_grid_dataset.npz"),
        )
        print(f"  Validation metrics: {report_path}")


if __name__ == "__main__":
    main()
