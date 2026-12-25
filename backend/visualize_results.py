
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from backend.models.pinn_model import ThermalPINN
from backend.data.dataset_loader import load_dataset


CHECKPOINT = Path("saved_models/thermal_pinn.pth")
OUTPUT_DIR = Path("results/visualizations")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    print("Loading AeroTwin dataset...")
    data = load_dataset(device=device)

    print("Loading trained PINN checkpoint...")
    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True,
    )

    model = ThermalPINN(
        layers=checkpoint.get("layers", [3, 64, 64, 64, 1])
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Held-out test data
    points = data["reference_test_points"]

    actual = data["reference_test_temperature"]

    with torch.no_grad():
        predicted = model(points)

    points = points.numpy()
    actual = actual.numpy().flatten()
    predicted = predicted.numpy().flatten()

    errors = predicted - actual
    absolute_errors = np.abs(errors)

    rmse = np.sqrt(np.mean(errors ** 2))
    mae = np.mean(absolute_errors)

    print("\nTEST RESULTS")
    print("--------------------------")
    print("Test samples:", len(actual))
    print(f"RMSE: {rmse:.4f} K")
    print(f"MAE: {mae:.4f} K")

    # 1. Prediction comparison
    plt.figure(figsize=(8, 7))
    plt.scatter(actual, predicted, s=12, alpha=0.5)

    minimum = min(actual.min(), predicted.min())
    maximum = max(actual.max(), predicted.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--",
        label="Perfect prediction",
    )

    plt.xlabel("Reference Temperature (K)")
    plt.ylabel("Predicted Temperature (K)")
    plt.title("PINN: Predicted vs Reference")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_prediction_comparison.png", dpi=300)
    plt.close()

    # Select test samples nearest to t = 5 seconds
    times = points[:, 2]
    selected_time = np.unique(times)[
        np.abs(np.unique(times) - 5.0).argmin()
    ]

    mask = np.isclose(times, selected_time)

    x = points[mask, 0]
    y = points[mask, 1]

    actual_slice = actual[mask]
    predicted_slice = predicted[mask]
    error_slice = absolute_errors[mask]

    print(f"\nPlot time: {selected_time:.4f} seconds")
    print("Samples in time slice:", len(x))

    # 2. Reference temperature field
    plt.figure(figsize=(9, 6))
    plot = plt.scatter(
        x, y, c=actual_slice, cmap="inferno", s=30
    )
    plt.colorbar(plot, label="Temperature (K)")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("Reference Temperature Field")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_reference_temperature.png", dpi=300)
    plt.close()

    # 3. Predicted temperature field
    plt.figure(figsize=(9, 6))
    plot = plt.scatter(
        x, y, c=predicted_slice, cmap="inferno", s=30
    )
    plt.colorbar(plot, label="Temperature (K)")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("PINN Predicted Temperature Field")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_predicted_temperature.png", dpi=300)
    plt.close()

    # 4. Absolute error field
    plt.figure(figsize=(9, 6))
    plot = plt.scatter(
        x, y, c=error_slice, cmap="viridis", s=30
    )
    plt.colorbar(plot, label="Absolute Error (K)")
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("PINN Absolute Temperature Error")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_absolute_error.png", dpi=300)
    plt.close()

    # 5. Error distribution
    plt.figure(figsize=(8, 6))
    plt.hist(errors, bins=40, edgecolor="black")
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Prediction Error (K)")
    plt.ylabel("Frequency")
    plt.title("PINN Prediction Error Distribution")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_error_distribution.png", dpi=300)
    plt.close()

    print("\nAll five visualizations generated successfully!")
    print("Output folder:", OUTPUT_DIR.resolve())

    for file in sorted(OUTPUT_DIR.glob("*.png")):
        print("Created:", file.name)


if __name__ == "__main__":
    main()
