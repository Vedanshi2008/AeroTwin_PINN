
import json
from pathlib import Path

import numpy as np
import torch

from backend.physics.export_residual_field import (
    CHECKPOINT_PATH,
    TIME_VALUES,
    X_MAX,
    X_MIN,
    X_POINTS,
    Y_MAX,
    Y_MIN,
    Y_POINTS,
    load_model,
)
from backend.physics.hotspot_diagnostics import detect_hotspots


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "results" / "hotspot_diagnostics"

# Experimental configuration only.
# Replace with a threshold validated by the project team.
SAFE_GRADIENT_THRESHOLD_K_PER_M = 1000.0

BATCH_SIZE = 512


def generate_hotspot_report(model, device, x_values, y_values):
    """Evaluate the PINN over the spatial grid and all time frames."""

    all_alerts = []
    frame_summaries = []

    for frame_index, time_value in enumerate(TIME_VALUES):

        print(
            f"Evaluating frame {frame_index + 1}/"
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

        points_tensor = torch.from_numpy(points).to(device)

        frame_alerts = []

        for start in range(0, len(points_tensor), BATCH_SIZE):
            batch = points_tensor[start:start + BATCH_SIZE]

            result = detect_hotspots(
                model=model,
                points=batch,
                safe_gradient_threshold_K_per_m=(
                    SAFE_GRADIENT_THRESHOLD_K_PER_M
                ),
            )

            frame_alerts.extend(result["alerts"])

        all_alerts.extend(frame_alerts)

        frame_summaries.append({
            "time_s": float(time_value),
            "hotspot_count": len(frame_alerts),
        })

    return {
        "project": "AeroTwin_PINN",
        "diagnostic_type": "PINN thermal hotspot diagnostics",
        "temperature_threshold_K": 335.0,
        "safe_gradient_threshold_K_per_m": (
            SAFE_GRADIENT_THRESHOLD_K_PER_M
        ),
        "gradient_threshold_status": (
            "Experimental configuration; not an approved engineering limit."
        ),
        "hotspot_rule": (
            "temperature_K > 335 AND "
            "gradient_magnitude_K_per_m > configured threshold"
        ),
        "coordinate_units": {
            "x": "meters",
            "y": "meters",
            "time": "seconds",
            "temperature": "Kelvin",
            "gradient": "Kelvin per meter",
        },
        "grid_shape": [
            len(TIME_VALUES),
            len(y_values),
            len(x_values),
        ],
        "array_dimension_order": ["time", "y", "x"],
        "total_hotspot_count": len(all_alerts),
        "frame_summaries": frame_summaries,
        "alerts": all_alerts,
    }


def main():
    device = torch.device("cpu")

    print("AeroTwin PINN Hotspot Diagnostics")
    print("--------------------------------")

    model, checkpoint, alpha = load_model(device)

    x_values = np.linspace(
        X_MIN, X_MAX, X_POINTS, dtype=np.float32
    )

    y_values = np.linspace(
        Y_MIN, Y_MAX, Y_POINTS, dtype=np.float32
    )

    report = generate_hotspot_report(
        model,
        device,
        x_values,
        y_values,
    )

    report["checkpoint"] = CHECKPOINT_PATH.name
    report["training_epochs"] = int(checkpoint["epochs"])
    report["alpha_m2_per_s"] = alpha

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "hotspot_diagnostics.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("--------------------------------")
    print("Total hotspots:", report["total_hotspot_count"])
    print("Saved report:", output_path)


if __name__ == "__main__":
    main()
