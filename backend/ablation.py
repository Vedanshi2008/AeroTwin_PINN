from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch

from backend.data.dataset_loader import load_dataset
from backend.models.pinn_model import ThermalPINN
from backend.physics.boundary_conditions import (
    dirichlet_boundary_loss,
    initial_condition_loss,
)
from backend.physics.pde_residual import heat_equation_residual
from backend.train import (
    ADAPTIVE_WEIGHT_RATE,
    ALPHA,
    BATCH_SIZE,
    EPOCHS,
    LAMBDA_BOUNDARY,
    LAMBDA_INITIAL,
    LAMBDA_PDE,
    LAMBDA_SENSOR,
    TEMPERATURE_SCALE,
    TIME_SCALE,
    calculate_sensor_weights,
    set_reproducible_seed,
    update_adaptive_loss_weights,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
COMPARISON_JSON_PATH = RESULTS_DIR / "ablation_comparison.json"
COMPARISON_CSV_PATH = RESULTS_DIR / "ablation_comparison.csv"


def _sample_indices(
    sample_count: int,
    batch_size: int,
    generator: torch.Generator,
) -> torch.Tensor:
    return torch.randint(
        sample_count,
        (min(sample_count, batch_size),),
        generator=generator,
    )


def _train_variant(
    data: dict[str, Any],
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    use_physics: bool,
) -> ThermalPINN:
    set_reproducible_seed(seed)
    model = ThermalPINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    sensor_points = data["sensor_points"]
    sensor_temperature = data["sensor_temperature"]
    sensor_weights = calculate_sensor_weights(data["sensor_std"])

    sensor_generator = torch.Generator(device="cpu").manual_seed(seed)
    sensor_batches = [
        _sample_indices(
            len(sensor_points),
            batch_size,
            sensor_generator,
        ).to(device)
        for _ in range(epochs)
    ]
    physics_generator = torch.Generator(device=device).manual_seed(seed + 1)
    lambda_pde = LAMBDA_PDE
    data_ema = 0.0
    pde_ema = 0.0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        indices = sensor_batches[epoch]
        sensor_batch = sensor_points[indices]
        sensor_target = sensor_temperature[indices]
        sensor_batch_weights = sensor_weights[indices]
        sensor_loss = torch.mean(
            (
                (model(sensor_batch) - sensor_target)
                / TEMPERATURE_SCALE
            ) ** 2
            * sensor_batch_weights
        )

        total_loss = LAMBDA_SENSOR * sensor_loss
        if use_physics:
            collocation_indices = _sample_indices(
                len(data["collocation_points"]),
                batch_size,
                physics_generator,
            )
            pde_batch = data["collocation_points"][collocation_indices]
            pde_loss = torch.mean(
                (
                    heat_equation_residual(model, pde_batch, ALPHA)
                    / (TEMPERATURE_SCALE / TIME_SCALE)
                ) ** 2
            )

            boundary_indices = _sample_indices(
                len(data["boundary_points"]),
                batch_size,
                physics_generator,
            )
            boundary_loss = dirichlet_boundary_loss(
                model,
                data["boundary_points"][boundary_indices],
                data["boundary_temperature"][boundary_indices],
            ) / (TEMPERATURE_SCALE ** 2)

            initial_indices = _sample_indices(
                len(data["initial_points"]),
                batch_size,
                physics_generator,
            )
            initial_loss = initial_condition_loss(
                model,
                data["initial_points"][initial_indices],
                data["initial_temperature"][initial_indices],
            ) / (TEMPERATURE_SCALE ** 2)

            weights = update_adaptive_loss_weights(
                sensor_loss,
                pde_loss,
                lambda_pde=lambda_pde,
                data_ema=data_ema,
                pde_ema=pde_ema,
                adaptation_rate=ADAPTIVE_WEIGHT_RATE,
            )
            lambda_pde = weights["lambda_pde"]
            data_ema = weights["data_loss_ema"]
            pde_ema = weights["pde_loss_ema"]
            total_loss = (
                LAMBDA_SENSOR * sensor_loss
                + lambda_pde * pde_loss
                + LAMBDA_BOUNDARY * boundary_loss
                + LAMBDA_INITIAL * initial_loss
            )

        total_loss.backward()
        optimizer.step()

    return model


def _evaluate_model(
    model: torch.nn.Module,
    points: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        errors = model(points) - targets
        return {
            "mse_K2": float(torch.mean(errors ** 2).item()),
            "mae_K": float(torch.mean(torch.abs(errors)).item()),
            "rmse_K": float(torch.sqrt(torch.mean(errors ** 2)).item()),
        }


def _write_comparison(
    metrics: dict[str, dict[str, float]],
    epochs: int,
    seed: int,
    test_samples: int,
    output_dir: str | Path,
) -> tuple[Path, Path, dict[str, Any]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / COMPARISON_JSON_PATH.name
    csv_path = output_dir / COMPARISON_CSV_PATH.name

    improvements = {}
    for metric_name, data_value in metrics["data_nn"].items():
        pinn_value = metrics["pinn_with_physics"][metric_name]
        improvements[metric_name] = (
            (data_value - pinn_value) / data_value * 100.0
            if data_value > 0.0
            else 0.0
        )

    report = {
        "seed": seed,
        "epochs": epochs,
        "test_samples": test_samples,
        "models": metrics,
        "pinn_error_reduction_percent": improvements,
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "metric",
            "data_nn",
            "pinn_with_physics",
            "pinn_error_reduction_percent",
        ])
        for metric_name in metrics["data_nn"]:
            writer.writerow([
                metric_name,
                metrics["data_nn"][metric_name],
                metrics["pinn_with_physics"][metric_name],
                improvements[metric_name],
            ])
    return csv_path, json_path, report


def run_ablation(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    seed: int = 42,
    device: str | torch.device = "cpu",
    output_dir: str | Path = RESULTS_DIR,
) -> dict[str, Any]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    device = torch.device(device)
    data = load_dataset(device=device)
    reference_points = data["reference_test_points"]
    reference_targets = data["reference_test_temperature"]

    data_model = _train_variant(
        data,
        epochs,
        batch_size,
        seed,
        device,
        use_physics=False,
    )
    pinn_model = _train_variant(
        data,
        epochs,
        batch_size,
        seed,
        device,
        use_physics=True,
    )

    metrics = {
        "data_nn": _evaluate_model(
            data_model,
            reference_points,
            reference_targets,
        ),
        "pinn_with_physics": _evaluate_model(
            pinn_model,
            reference_points,
            reference_targets,
        ),
    }
    csv_path, json_path, report = _write_comparison(
        metrics,
        epochs,
        seed,
        len(reference_points),
        output_dir,
    )
    print("Ablation metrics saved:")
    print(csv_path)
    print(json_path)
    for model_name, model_metrics in metrics.items():
        print(
            f"{model_name}: "
            f"MAE={model_metrics['mae_K']:.6f} K, "
            f"RMSE={model_metrics['rmse_K']:.6f} K"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare data-only NN and physics-informed PINN."
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device used for training (default: cpu).",
    )
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    run_ablation(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
