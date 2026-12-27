
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from backend.data.dataset_loader import load_dataset
from backend.models.pinn_model import ThermalPINN
from backend.physics.pde_residual import heat_equation_residual


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "thermal_pinn_day2.pth"
RESULTS_DIR = PROJECT_ROOT / "results"

ALPHA = 5e-6
PDE_SAMPLE_SIZE = 512


def analytical_temperature(points, alpha):
    """Evaluate the exact analytical 2D heat-equation solution."""
    x = points[:, 0:1]
    y = points[:, 1:2]
    t = points[:, 2:3]

    kx = math.pi / 0.1
    ky = math.pi / 0.06

    return (
        300.0
        + 500.0
        * torch.sin(kx * x)
        * torch.sin(ky * y)
        * torch.exp(-alpha * (kx**2 + ky**2) * t)
    )


def calculate_metrics(predicted, reference):
    error = predicted - reference

    return {
        "mae_K": error.abs().mean().item(),
        "rmse_K": torch.sqrt(torch.mean(error**2)).item(),
        "max_absolute_error_K": error.abs().max().item(),
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    alpha = float(checkpoint["alpha"])

    model = ThermalPINN(layers=checkpoint["layers"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = load_dataset()

    points = dataset["reference_test_points"].detach()
    reference = dataset["reference_test_temperature"].detach()

    # Independent check: dataset reference versus exact formula.
    analytical = analytical_temperature(points, alpha)
    reference_check = calculate_metrics(analytical, reference)

    # PINN predictions against analytical reference.
    with torch.no_grad():
        predicted = model(points)

    prediction_metrics = calculate_metrics(predicted, analytical)

    # PDE residual requires autograd; do not use torch.no_grad().
    pde_points = points[:min(PDE_SAMPLE_SIZE, len(points))]
    residual = heat_equation_residual(model, pde_points, alpha)

    residual_metrics = {
        "pde_residual_mae_K_per_s": residual.abs().mean().item(),
        "pde_residual_rmse_K_per_s": (
            torch.sqrt(torch.mean(residual**2)).item()
        ),
        "pde_residual_max_abs_K_per_s": residual.abs().max().item(),
    }

    metrics = {
        "checkpoint_epochs": checkpoint["epochs"],
        "alpha_m2_per_s": alpha,
        "test_sample_count": len(points),
        "pde_sample_count": len(pde_points),
        **{
            f"reference_formula_{key}": value
            for key, value in reference_check.items()
        },
        **prediction_metrics,
        **residual_metrics,
    }

    metrics_path = RESULTS_DIR / "day3_validation_metrics.csv"

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())

    # Prediction comparison and absolute-error distribution.
    prediction_values = predicted.squeeze().numpy()
    analytical_values = analytical.squeeze().numpy()
    absolute_errors = (predicted - analytical).abs().squeeze().numpy()

    figure, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(
        analytical_values,
        prediction_values,
        s=8,
        alpha=0.5,
    )
    minimum = min(analytical_values.min(), prediction_values.min())
    maximum = max(analytical_values.max(), prediction_values.max())

    axes[0].plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )
    axes[0].set_xlabel("Analytical temperature (K)")
    axes[0].set_ylabel("PINN predicted temperature (K)")
    axes[0].set_title("PINN vs analytical solution")
    axes[0].grid(True)

    axes[1].hist(absolute_errors, bins=40)
    axes[1].set_xlabel("Absolute prediction error (K)")
    axes[1].set_ylabel("Number of test points")
    axes[1].set_title("Prediction error distribution")
    axes[1].grid(True)

    figure.tight_layout()

    plot_path = RESULTS_DIR / "day3_prediction_comparison.png"
    figure.savefig(plot_path, dpi=200)
    plt.close(figure)

    print("\n--- DAY 3 ANALYTICAL VALIDATION ---")
    for name, value in metrics.items():
        print(f"{name}: {value}")

    print("\nGenerated files:")
    print(metrics_path)
    print(plot_path)


if __name__ == "__main__":
    main()
