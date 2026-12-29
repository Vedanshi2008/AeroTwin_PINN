
import argparse
import json
import random
from pathlib import Path

import torch

from backend.models.pinn_model import ThermalPINN
from backend.data.dataset_loader import load_dataset
from backend.physics.pde_residual import heat_equation_residual
from backend.physics.boundary_conditions import (
    dirichlet_boundary_loss,
    initial_condition_loss,
)


# Match the existing team training configuration.
ALPHA = 5e-6
LEARNING_RATE = 0.001
TEMPERATURE_SCALE = 250.0
TIME_SCALE = 10.0
BATCH_SIZE = 256

LAMBDA_SENSOR = 1.0
LAMBDA_PDE = 1.0
LAMBDA_BOUNDARY = 2.0
LAMBDA_INITIAL = 1.0

RANDOM_SEED = 42
NOISE_LEVELS = (0.0, 2.0, 5.0)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def calculate_sensor_weights(sensor_std):
    """Use the same uncertainty weighting as the original training script."""
    safe_std = sensor_std.clamp_min(1e-6)
    weights = (safe_std.mean() / safe_std) ** 2
    return weights / weights.mean()


def add_sensor_noise(sensor_temperature, noise_percent, generator):
    """
    Add zero-mean Gaussian noise.

    Noise standard deviation is defined as a percentage of
    the sample standard deviation of the original sensor temperatures.
    """
    if noise_percent < 0:
        raise ValueError("Noise percentage cannot be negative.")

    if sensor_temperature.numel() < 2:
        raise ValueError("At least two sensor readings are required.")

    temperature_std = torch.std(sensor_temperature, unbiased=True)
    noise_std = (noise_percent / 100.0) * temperature_std

    noise = torch.randn(
        sensor_temperature.shape,
        dtype=sensor_temperature.dtype,
        device=sensor_temperature.device,
        generator=generator,
    ) * noise_std

    return sensor_temperature + noise, noise_std.item()


def sample_batch(
    points,
    temperatures=None,
    weights=None,
    batch_size=BATCH_SIZE,
):
    count = min(batch_size, points.shape[0])

    indices = torch.randint(
        low=0,
        high=points.shape[0],
        size=(count,),
        device=points.device,
    )

    batch_points = points[indices]

    if temperatures is None:
        return batch_points

    batch_temperatures = temperatures[indices]

    if weights is None:
        return batch_points, batch_temperatures

    return (
        batch_points,
        batch_temperatures,
        weights[indices],
    )


def evaluate_temperature(model, points, targets):
    model.eval()

    with torch.no_grad():
        predictions = model(points)
        errors = predictions - targets

        return {
            "mae_K": torch.mean(torch.abs(errors)).item(),
            "rmse_K": torch.sqrt(torch.mean(errors ** 2)).item(),
        }


def evaluate_pde_residual(model, points, batch_size):
    """Evaluate physical PDE residuals in chunks."""
    model.eval()
    residuals = []

    for start in range(0, points.shape[0], batch_size):
        batch = points[start:start + batch_size]

        residual = heat_equation_residual(
            model,
            batch,
            ALPHA,
        )

        residuals.append(residual.detach())

    residuals = torch.cat(residuals, dim=0)
    absolute = torch.abs(residuals)

    return {
        "sample_count": int(residuals.numel()),
        "mean_absolute_residual": absolute.mean().item(),
        "rmse_residual": torch.sqrt(torch.mean(residuals ** 2)).item(),
        "max_absolute_residual": absolute.max().item(),
    }


def train_one_condition(
    data,
    noise_percent,
    epochs,
    batch_size,
    seed,
    residual_evaluation_points,
):
    set_seed(seed)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed + 100)

    sensor_temperature, noise_std = add_sensor_noise(
        data["sensor_temperature"],
        noise_percent,
        generator,
    )

    model = ThermalPINN()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    sensor_points = data["sensor_points"]
    sensor_std = data["sensor_std"]
    sensor_weights = calculate_sensor_weights(sensor_std)

    boundary_points = data["boundary_points"]
    boundary_temperature = data["boundary_temperature"]

    # All collocation points remain available for training.
    collocation_points = data["collocation_points"]

    initial_points = data["initial_points"]
    initial_temperature = data["initial_temperature"]

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # ==============================================
        # LOSS 1: SENSOR DATA LOSS
        # ==============================================

        (
            sensor_batch,
            sensor_target,
            sensor_batch_weights,
        ) = sample_batch(
            sensor_points,
            sensor_temperature,
            sensor_weights,
            batch_size,
        )

        sensor_prediction = model(sensor_batch)

        sensor_loss = torch.mean(
            (
                (sensor_prediction - sensor_target)
                / TEMPERATURE_SCALE
            ) ** 2
            * sensor_batch_weights
        )

        # ==============================================
        # LOSS 2: PDE RESIDUAL LOSS
        # ==============================================

        pde_batch = sample_batch(
            collocation_points,
            batch_size=batch_size,
        )

        residual = heat_equation_residual(
            model,
            pde_batch,
            ALPHA,
        )

        pde_loss = torch.mean(
            (
                residual
                / (TEMPERATURE_SCALE / TIME_SCALE)
            ) ** 2
        )

        # ==============================================
        # LOSS 3: BOUNDARY CONDITION LOSS
        # ==============================================

        boundary_batch, boundary_target = sample_batch(
            boundary_points,
            boundary_temperature,
            batch_size=batch_size,
        )

        boundary_loss = dirichlet_boundary_loss(
            model,
            boundary_batch,
            boundary_target,
        ) / (TEMPERATURE_SCALE ** 2)

        # ==============================================
        # LOSS 4: INITIAL CONDITION LOSS
        # ==============================================

        initial_batch, initial_target = sample_batch(
            initial_points,
            initial_temperature,
            batch_size=batch_size,
        )

        initial_loss = initial_condition_loss(
            model,
            initial_batch,
            initial_target,
        ) / (TEMPERATURE_SCALE ** 2)

        # ==============================================
        # TOTAL PINN LOSS
        # ==============================================

        total_loss = (
            LAMBDA_SENSOR * sensor_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_BOUNDARY * boundary_loss
            + LAMBDA_INITIAL * initial_loss
        )

        total_loss.backward()
        optimizer.step()

        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(
                f"Noise {noise_percent:.0f}% | "
                f"Epoch {epoch + 1}/{epochs} | "
                f"Total: {total_loss.item():.6f} | "
                f"Sensor: {sensor_loss.item():.6f} | "
                f"PDE: {pde_loss.item():.6f}"
            )

    # ==============================================
    # REFERENCE TEST EVALUATION
    # ==============================================

    test_metrics = evaluate_temperature(
        model,
        data["reference_test_points"],
        data["reference_test_temperature"],
    )

    # ==============================================
    # PDE RESIDUAL EVALUATION
    # ==============================================

    pde_metrics = evaluate_pde_residual(
        model,
        residual_evaluation_points,
        batch_size,
    )

    return {
        "noise_percent": noise_percent,
        "noise_std_K": noise_std,
        "training_epochs": epochs,
        "temperature_metrics": test_metrics,
        "pde_residual": pde_metrics,
    }


def run_experiment(epochs, batch_size, residual_samples, output_path):
    device = torch.device("cpu")

    print("Running sensor-noise experiment on:", device)

    if epochs < 1:
        raise ValueError("Epochs must be positive.")

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    if residual_samples < 0:
        raise ValueError("Residual samples cannot be negative.")

    data = load_dataset(device=device)

    # Preserve all collocation points for training.
    all_collocation_points = data["collocation_points"]

    # Limit only final residual evaluation if requested.
    if residual_samples > 0:
        count = min(
            residual_samples,
            all_collocation_points.shape[0],
        )
        residual_evaluation_points = all_collocation_points[:count]
    else:
        residual_evaluation_points = all_collocation_points

    print(
        "Training collocation points:",
        all_collocation_points.shape[0],
    )

    print(
        "Residual evaluation points:",
        residual_evaluation_points.shape[0],
    )

    results = []

    for noise_percent in NOISE_LEVELS:
        print(
            f"\nStarting {noise_percent:.0f}% noise experiment"
        )

        result = train_one_condition(
            data=data,
            noise_percent=noise_percent,
            epochs=epochs,
            batch_size=batch_size,
            seed=RANDOM_SEED,
            residual_evaluation_points=residual_evaluation_points,
        )

        results.append(result)

        print(json.dumps(result, indent=2))

    # ==============================================
    # SAVE EXPERIMENT SUMMARY
    # ==============================================

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = {
        "experiment": "Day 25 Sensor Noise Robustness",
        "noise_definition": (
            "Added zero-mean Gaussian noise with standard deviation "
            "equal to the noise percentage multiplied by the sample "
            "standard deviation of the original sensor temperatures."
        ),
        "random_seed": RANDOM_SEED,
        "alpha": ALPHA,
        "epochs_per_condition": epochs,
        "batch_size": batch_size,
        "training_collocation_count": int(
            all_collocation_points.shape[0]
        ),
        "residual_evaluation_count": int(
            residual_evaluation_points.shape[0]
        ),
        "sensor_uncertainty_weighting": True,
        "results": results,
    }

    output_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(
        "\nExperiment summary saved to:",
        output_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Day 25 PINN sensor-noise robustness experiment."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
    )

    parser.add_argument(
        "--residual-samples",
        type=int,
        default=0,
        help=(
            "Number of collocation points for residual evaluation. "
            "0 uses all points."
        ),
    )

    parser.add_argument(
        "--output",
        default="results/noise_robustness_summary.json",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    if args.residual_samples < 0:
        parser.error("Residual samples cannot be negative.")

    run_experiment(
        epochs=args.epochs,
        batch_size=args.batch_size,
        residual_samples=args.residual_samples,
        output_path=args.output,
    )
