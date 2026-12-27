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
