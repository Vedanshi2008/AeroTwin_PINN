
import json
from pathlib import Path

import numpy as np
import torch

from backend.models.pinn_model import ThermalPINN
from backend.physics.pde_residual import heat_equation_residual


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "saved_models"
    / "thermal_pinn_day2.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "physics_residual"
)

# Match Ayush's temperature-grid configuration.
X_MIN, X_MAX, X_POINTS = 0.0, 0.1, 51
Y_MIN, Y_MAX, Y_POINTS = 0.0, 0.06, 31

TIME_VALUES = np.arange(
    0.0, 11.0, 1.0, dtype=np.float32
)

BATCH_SIZE = 512


def load_model(device):
    """Load the same trained checkpoint used by the temperature exporter."""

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
        layers=checkpoint.get(
            "layers", [3, 64, 64, 64, 1]
        )
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    alpha = float(checkpoint["alpha"])

    if alpha <= 0:
        raise ValueError("Alpha must be positive.")

    return model, checkpoint, alpha


def generate_residual_field(
    model,
    device,
    alpha,
    x_values,
    y_values,
):
    """Calculate absolute PDE residuals over all spatial and time points."""

    residual_frames = []

    for frame_index, time_value in enumerate(TIME_VALUES):

        print(
            f"Calculating frame {frame_index + 1}/"
            f"{len(TIME_VALUES)} at t={time_value:.1f}s"
        )

        x_grid, y_grid = np.meshgrid(
            x_values,
            y_values,
            indexing="xy",
        )

        time_grid = np.full_like(
            x_grid,
            time_value,
            dtype=np.float32,
        )

        points = np.column_stack(
            (
                x_grid.ravel(),
                y_grid.ravel(),
                time_grid.ravel(),
            )
        ).astype(np.float32)

        points_tensor = torch.from_numpy(
            points
        ).to(device)

        frame_residuals = []

        for start in range(
            0, len(points_tensor), BATCH_SIZE
        ):
            batch = points_tensor[
                start:start + BATCH_SIZE
            ]

            # Autograd is required for first and second derivatives.
            residual = heat_equation_residual(
                model,
                batch,
                alpha,
            )

            absolute_residual = (
                residual.detach().abs().cpu().numpy()
            )

            frame_residuals.append(
                absolute_residual.reshape(-1)
            )

        frame = np.concatenate(frame_residuals).reshape(
            len(y_values),
            len(x_values),
        )

        residual_frames.append(frame)

    return np.stack(residual_frames, axis=0)


def main():
    device = torch.device("cpu")

    print("AeroTwin PINN PDE Residual Field Export")
    print("---------------------------------------")

    print("Loading checkpoint:", CHECKPOINT_PATH.name)

    model, checkpoint, alpha = load_model(device)

    x_values = np.linspace(
        X_MIN,
        X_MAX,
        X_POINTS,
        dtype=np.float32,
    )

    y_values = np.linspace(
        Y_MIN,
        Y_MAX,
        Y_POINTS,
        dtype=np.float32,
    )

    print("Thermal diffusivity:", alpha)
    print("Generating PDE residual field...")

    residual_field = generate_residual_field(
        model,
        device,
        alpha,
        x_values,
        y_values,
    )

    expected_shape = (
        len(TIME_VALUES),
        len(y_values),
        len(x_values),
    )

    if residual_field.shape != expected_shape:
        raise ValueError(
            f"Unexpected residual shape: "
            f"{residual_field.shape}; expected {expected_shape}"
        )

    if not np.isfinite(residual_field).all():
        raise ValueError(
            "Residual field contains NaN or infinite values."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    numpy_path = (
        OUTPUT_DIR / "physics_residual_field.npy"
    )

    json_path = (
        OUTPUT_DIR / "physics_residual_field.json"
    )

    np.save(numpy_path, residual_field)

    metadata = {
        "project": "AeroTwin_PINN",
        "description": (
            "Absolute PDE residual field from the original "
            "2D transient heat-transfer PINN."
        ),
        "checkpoint": (
            "saved_models/thermal_pinn_day2.pth"
        ),
        "training_epochs": int(checkpoint["epochs"]),
        "alpha_m2_per_s": alpha,
        "grid_shape": list(residual_field.shape),
        "array_dimension_order": [
            "time",
            "y",
            "x",
        ],
        "coordinate_units": {
            "x": "meters",
            "y": "meters",
            "time": "seconds",
        },
        "residual_unit": "K/s",
        "residual_definition": (
            "abs(dT/dt - alpha*(d2T/dx2 + d2T/dy2))"
        ),
        "x_coordinates_m": x_values.tolist(),
        "y_coordinates_m": y_values.tolist(),
        "time_coordinates_s": TIME_VALUES.tolist(),
        "residual_statistics": {
            "minimum": float(residual_field.min()),
            "maximum": float(residual_field.max()),
            "mean": float(residual_field.mean()),
            "mae": float(np.mean(residual_field)),
            "rmse": float(
                np.sqrt(np.mean(residual_field ** 2))
            ),
        },
        "prediction_count": int(residual_field.size),
        "finite_values": bool(
            np.isfinite(residual_field).all()
        ),
        "data_file": numpy_path.name,
        "model_dimension": "2D spatial + time",
        "visualization_note": (
            "This residual field belongs to the 2D PINN. "
            "It is separate from the AI-generated 3D "
            "visualization dataset."
        ),
    }

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nEXPORT SUCCESSFUL")
    print("-----------------")
    print("Residual shape:", residual_field.shape)
    print("Total residual values:", residual_field.size)
    print(
        f"Minimum residual: {residual_field.min():.8f} K/s"
    )
    print(
        f"Maximum residual: {residual_field.max():.8f} K/s"
    )
    print(
        f"Mean residual: {residual_field.mean():.8f} K/s"
    )
    print("NPY file:", numpy_path)
    print("JSON file:", json_path)


if __name__ == "__main__":
    main()
