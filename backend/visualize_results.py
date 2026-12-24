from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from backend.data.dataset_loader import load_dataset
from backend.models.pinn_model import ThermalPINN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "thermal_pinn_day2.pth"
GRID_DIR = PROJECT_ROOT / "results" / "temperature_grid"
OUTPUT_DIR = PROJECT_ROOT / "results" / "visualizations"

SELECTED_TIMES = [0.0, 5.0, 10.0]


def load_model(device):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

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


def create_contour_plot(x, y, temperature, time_value, output_path):
    fig, ax = plt.subplots(figsize=(10, 6))

    contour = ax.contourf(
        x,
        y,
        temperature,
        levels=40,
        cmap="inferno",
    )

    colorbar = fig.colorbar(contour, ax=ax)
    colorbar.set_label("Temperature (K)")

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title(
        f"PINN Predicted Temperature Contour at t = {time_value:.1f} s"
    )

    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Created:", output_path.name)


def create_prediction_comparison(data, model, device):
    points = data["reference_test_points"].to(device)
    actual = data["reference_test_temperature"].cpu().numpy().flatten()

    with torch.no_grad():
        predicted = model(points).cpu().numpy().flatten()

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    mae = float(np.mean(absolute_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(actual, predicted, s=12, alpha=0.5)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--",
        label="Perfect prediction",
    )

    ax.set_xlabel("Reference Temperature (K)")
    ax.set_ylabel("Predicted Temperature (K)")
    ax.set_title("PINN Prediction vs Reference")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "04_prediction_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return mae, rmse, len(actual)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    grid_path = GRID_DIR / "temperature_grid.npy"
    metadata_path = GRID_DIR / "temperature_grid_metadata.json"

    if not grid_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Day 4 temperature grid files are missing. "
            "Run python -m backend.export_temperature_grid first."
        )

    print("Loading exported temperature grid...")

    temperature_grid = np.load(grid_path)
    import json

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    x = np.asarray(metadata["x_coordinates_m"])
    y = np.asarray(metadata["y_coordinates_m"])
    times = np.asarray(metadata["time_coordinates_s"])

    expected_shape = (len(times), len(y), len(x))

    if temperature_grid.shape != expected_shape:
        raise ValueError(
            f"Grid shape {temperature_grid.shape} does not match "
            f"coordinate dimensions {expected_shape}."
        )

    if not np.isfinite(temperature_grid).all():
        raise ValueError("Temperature grid contains non-finite values.")

    print("Grid shape:", temperature_grid.shape)
    print("Generating thermal contour plots...")

    for selected_time in SELECTED_TIMES:
        time_index = int(np.abs(times - selected_time).argmin())
        actual_time = float(times[time_index])

        output_path = OUTPUT_DIR / (
            f"contour_temperature_{actual_time:g}s.png"
        )

        create_contour_plot(
            x,
            y,
            temperature_grid[time_index],
            actual_time,
            output_path,
        )

    print("\nLoading validated PINN checkpoint...")
    model, checkpoint = load_model(device)

    print("Loading held-out reference data...")
    data = load_dataset(device=device)

    mae, rmse, sample_count = create_prediction_comparison(
        data, model, device
    )

    print("\nVALIDATION SUMMARY")
    print("------------------")
    print("Checkpoint:", CHECKPOINT_PATH.name)
    print("Training epochs:", checkpoint["epochs"])
    print("Held-out samples:", sample_count)
    print(f"MAE: {mae:.4f} K")
    print(f"RMSE: {rmse:.4f} K")

    print("\nDAY 5 VISUALIZATION COMPLETE")
    print("Output directory:", OUTPUT_DIR)

    for output_file in sorted(OUTPUT_DIR.glob("*.png")):
        print("Created:", output_file.name)


if __name__ == "__main__":
    main()
