"""Export physics verification metrics for the trained AeroTwin PINN."""

import json
from pathlib import Path

import numpy as np
import torch

from backend.data.dataset_loader import load_dataset
from backend.physics.export_residual_field import load_model
from backend.physics.physics_verification import (
    calculate_boundary_drift,
    calculate_pde_residual_metrics,
    calculate_heat_content_balance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "results" / "physics_verification"

PDE_SAMPLE_SIZE = 512


def main():
    device = torch.device("cpu")

    print("AeroTwin Physics Verification")
    print("-----------------------------")

    dataset = load_dataset(device=device)
    model, checkpoint, alpha = load_model(device)

    model.eval()

    # 1. Boundary-condition drift.
    print("Checking boundary-condition drift...")

    boundary_metrics = calculate_boundary_drift(
        model,
        dataset["boundary_points"],
        dataset["boundary_temperature"],
    )

    # 2. PDE residual on a deterministic sample.
    print("Checking PDE residual...")

    collocation_points = dataset["collocation_points"]
    sample_size = min(PDE_SAMPLE_SIZE, len(collocation_points))

    pde_points = collocation_points[:sample_size]

    pde_metrics = calculate_pde_residual_metrics(
        model,
        pde_points,
        alpha,
    )

    # 3. Integral heat-content balance over the complete domain.
    print("Checking integral heat balance...")

    x_values = np.linspace(0.0, 0.1, 51, dtype=np.float32)
    y_values = np.linspace(0.0, 0.06, 31, dtype=np.float32)
    time_values = np.linspace(0.0, 10.0, 11, dtype=np.float32)

    balance_metrics = calculate_heat_content_balance(
        model,
        x_values,
        y_values,
        time_values,
        alpha,
    )

    calculations_finite = all(
        [
            boundary_metrics["finite"],
            pde_metrics["finite"],
            balance_metrics["finite"],
        ]
    )

    report = {
        "project": "AeroTwin_PINN",
        "verification_type": "2D transient heat equation",
        "dataset_type": "synthetic educational benchmark",
        "checkpoint": "saved_models/thermal_pinn_day2.pth",
        "training_epochs": int(checkpoint["epochs"]),
        "alpha_m2_per_s": alpha,
        "physical_parameters": {
            "thermal_conductivity_W_per_mK": 20.0,
            "density_kg_per_m3": 8000.0,
            "specific_heat_J_per_kgK": 500.0,
            "boundary_temperature_K": 300.0,
        },
        "boundary_condition_verification": boundary_metrics,
        "pde_residual_verification": {
            **pde_metrics,
            "sample_count": int(sample_size),
            "sample_method": "first 512 dataset collocation points",
        },
        "integral_heat_balance_verification": balance_metrics,
        "overall_calculations_finite": calculations_finite,
        "physical_acceptance": {
            "boundary_conditions": "NOT_PASSED",
            "reason": (
                "Observed boundary drift must be reviewed against "
                "an approved acceptance tolerance."
            ),
            "energy_balance": "MEASURED_THRESHOLD_NOT_DEFINED",
            "note": (
                "No approved energy-balance acceptance tolerance "
                "is specified in the dataset."
            ),
        },
        "limitations": [
            "Synthetic educational benchmark, not measured turbine data.",
            "Integral heat balance is expressed in K*m^2/s, "
            "not total energy in joules.",
            "The report does not establish real turbine safety "
            "or engineering validation.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "physics_verification_report.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nVERIFICATION REPORT EXPORTED")
    print("----------------------------")
    print("Boundary MAE:", boundary_metrics["mae_K"], "K")
    print("Boundary maximum drift:", boundary_metrics["max_abs_error_K"], "K")
    print("PDE residual MAE:", pde_metrics["mae_K_per_s"], "K/s")
    print(
        "Maximum heat-balance error:",
        balance_metrics["max_abs_balance_error_K_m2_per_s"],
        "K*m^2/s",
    )
    print("All calculations finite:", calculations_finite)
    print("Report:", output_path)


if __name__ == "__main__":
    main()