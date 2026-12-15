"""Generate basic three-dimensional coordinate grid points."""

from collections.abc import Sequence

import numpy as np


def generate_coordinate_grid(
    x_bounds: Sequence[float] = (0.0, 1.0),
    y_bounds: Sequence[float] = (0.0, 1.0),
    z_bounds: Sequence[float] = (0.0, 1.0),
    points_per_axis: Sequence[int] = (10, 10, 10),
) -> np.ndarray:
    """Return coordinate points for a rectangular 3D grid.

    The result has shape ``(nx * ny * nz, 3)`` with columns ordered as
    ``(x, y, z)``.
    """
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

    x_axis = np.linspace(x_bounds[0], x_bounds[1], int(points_per_axis[0]))
    y_axis = np.linspace(y_bounds[0], y_bounds[1], int(points_per_axis[1]))
    z_axis = np.linspace(z_bounds[0], z_bounds[1], int(points_per_axis[2]))

    x_grid, y_grid, z_grid = np.meshgrid(x_axis, y_axis, z_axis, indexing="ij")
    return np.column_stack(
        (x_grid.ravel(), y_grid.ravel(), z_grid.ravel())
    )


def main() -> None:
    points = generate_coordinate_grid()
    print(f"Generated {points.shape[0]} coordinate points.")
    print(points[:5])


if __name__ == "__main__":
    main()