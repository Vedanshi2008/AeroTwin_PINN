import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


MESHING_PATH = Path(__file__).parents[1] / "backend" / "data" / "meshing.py"
SPEC = importlib.util.spec_from_file_location("meshing", MESHING_PATH)
meshing = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = meshing
SPEC.loader.exec_module(meshing)


def test_parametric_blade_aligned_with_3d_dimensions():
    dimensions = (1.2, 2.4, 0.3)
    vertices, faces = meshing.generate_parametric_turbine_blade(
        span_segments=8,
        chord_segments=6,
        blade_dimensions=dimensions,
    )

    result = meshing.verify_blade_boundaries(vertices, dimensions)

    assert faces.shape[1] == 3
    assert np.allclose(result["bounds_min"], [0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(result["bounds_max"], dimensions, atol=1e-12)
    assert np.allclose(result["dimensions"], dimensions, atol=1e-12)


def test_boundary_verification_rejects_misaligned_mesh():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )

    with pytest.raises(ValueError, match="do not align"):
        meshing.verify_blade_boundaries(points, (1.0, 1.0, 0.5))


@pytest.mark.parametrize("dimensions", [(1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, -1.0)])
def test_blade_dimensions_must_be_positive_and_three_dimensional(dimensions):
    points = np.zeros((2, 3))

    with pytest.raises(ValueError):
        meshing.verify_blade_boundaries(points, dimensions)


def test_reference_grid_dataset_has_21_zero_lag_time_steps(tmp_path):
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    dataset = meshing.generate_reference_grid_dataset(points)

    assert dataset["time_steps"].shape == (21,)
    assert dataset["time_steps"][0] == 0.0
    assert dataset["time_steps"][-1] == 10.0
    assert dataset["coordinates"].shape == (21, 2, 3)
    assert dataset["temperatures"].shape == (21, 2)
    assert np.array_equal(dataset["coordinates"][0], points)
    assert np.array_equal(dataset["coordinates"][-1], points)


def test_reference_grid_dataset_exports_matching_npz_and_json(tmp_path):
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    npz_path, json_path = meshing.export_reference_grid_dataset(
        points,
        tmp_path,
    )
    verified = meshing.verify_reference_grid_dataset_files(tmp_path)

    assert npz_path.is_file()
    assert json_path.is_file()
    assert verified["frame_count"] == 21
    assert verified["point_count"] == 2
    assert verified["duration_seconds"] == 10.0


def test_validation_metrics_global_and_per_frame(tmp_path):
    predictions = np.array([[1.0, 3.0], [2.0, 4.0]])
    reference = np.array([[0.0, 2.0], [1.0, 2.0]])

    metrics = meshing.compute_validation_metrics(predictions, reference)

    assert metrics["global"]["mae"] == pytest.approx(1.25)
    assert metrics["global"]["rmse"] == pytest.approx(np.sqrt(1.75))
    assert metrics["global"]["relative_l2"] == pytest.approx(
        np.sqrt(7.0 / 9.0)
    )
    assert metrics["global"]["max_absolute_error"] == 2.0
    assert len(metrics["per_frame"]) == 2
    assert metrics["per_frame"][0]["max_absolute_error"] == 1.0
    assert metrics["per_frame"][1]["max_absolute_error"] == 2.0


def test_validation_metrics_report_has_time_steps(tmp_path):
    predictions = np.array([[1.0, 3.0], [2.0, 4.0]])
    reference = np.array([[0.0, 2.0], [1.0, 2.0]])
    report_path = tmp_path / "metrics.json"

    meshing.export_validation_metrics_report(
        predictions,
        reference,
        report_path,
        time_steps=np.array([0.0, 10.0]),
    )

    import json

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["shape"] == [2, 2]
    assert report["per_frame"][0]["time_step"] == 0.0
    assert report["per_frame"][1]["time_step"] == 10.0
    assert report["global"]["mae"] == pytest.approx(1.25)
