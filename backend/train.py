from __future__ import annotations

import csv
import json
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import overload

from backend.models.pinn_model import ThermalPINN
from backend.data.dataset_loader import load_dataset
from backend.physics.pde_residual import heat_equation_residual
from backend.physics.boundary_conditions import (
    dirichlet_boundary_loss,
    initial_condition_loss,
)


# ==================================================
# 1. PHYSICS CONFIGURATION
# ==================================================

ALPHA = 5e-6  # Thermal diffusivity (m^2/s)


# ==================================================
# 2. TRAINING CONFIGURATION
# ==================================================

EPOCHS = 1000
LEARNING_RATE = 0.001
BATCH_SIZE = 256

TEMPERATURE_SCALE = 250.0
TIME_SCALE = 10.0

# Loss weights
LAMBDA_SENSOR = 1.0
LAMBDA_PDE = 1.0
LAMBDA_BOUNDARY = 2.0
LAMBDA_INITIAL = 1.0
ADAPTIVE_WEIGHT_RATE = 0.05
ADAPTIVE_WEIGHT_MIN = 0.1
ADAPTIVE_WEIGHT_MAX = 10.0
DATA_LOSS_EMA = 0.0
PDE_LOSS_EMA = 0.0

RANDOM_SEED = 42


# ==================================================
# 3. DAY 2 OUTPUT PATHS
# ==================================================

CHECKPOINT_DIR = Path("saved_models")
CHECKPOINT_PATH = CHECKPOINT_DIR / "thermal_pinn_boundary2.pth"
DAY2_CHECKPOINT_PATH = CHECKPOINT_DIR / "thermal_pinn_day2.pth"
MODEL_CHECKPOINT_PATH = CHECKPOINT_DIR / "model_w1.pt"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "thermal_pinn_best.pth"


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, device: str | torch.device = "cpu"):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint

RESULTS_DIR = Path("results")
HISTORY_PATH = RESULTS_DIR / "day2_training_history.csv"
HISTORY_JSON_PATH = RESULTS_DIR / "day2_training_history.json"
LOSS_PLOT_PATH = RESULTS_DIR / "day2_loss_convergence.png"


# ==================================================
# 4. MINI-BATCH SAMPLING
# ==================================================

@overload
def sample_batch(
    points: torch.Tensor,
    temperatures: None = None,
    weights: None = None,
    batch_size: int = BATCH_SIZE,
) -> torch.Tensor: ...


@overload
def sample_batch(
    points: torch.Tensor,
    temperatures: torch.Tensor,
    weights: None = None,
    batch_size: int = BATCH_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def sample_batch(
    points: torch.Tensor,
    temperatures: torch.Tensor,
    weights: torch.Tensor,
    batch_size: int = BATCH_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def sample_batch(
    points: torch.Tensor,
    temperatures: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    batch_size: int = BATCH_SIZE,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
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


# ==================================================
# 5. SENSOR UNCERTAINTY WEIGHTS
# ==================================================

def calculate_sensor_weights(sensor_std):

    safe_std = sensor_std.clamp_min(1e-6)

    weights = (safe_std.mean() / safe_std) ** 2

    return weights / weights.mean()


def update_adaptive_loss_weights(
    sensor_loss,
    pde_loss,
    lambda_pde=LAMBDA_PDE,
    lambda_sensor=LAMBDA_SENSOR,
    data_ema=DATA_LOSS_EMA,
    pde_ema=PDE_LOSS_EMA,
    adaptation_rate=ADAPTIVE_WEIGHT_RATE,
):
    """Balance data and PDE contributions by adapting their loss weights."""
    sensor_value = (
        float(sensor_loss.detach().item())
        if torch.is_tensor(sensor_loss)
        else float(sensor_loss)
    )
    pde_value = (
        float(pde_loss.detach().item())
        if torch.is_tensor(pde_loss)
        else float(pde_loss)
    )
    sensor_value = max(sensor_value, 1e-12)
    pde_value = max(pde_value, 1e-12)

    if data_ema <= 0.0:
        data_ema = sensor_value
    else:
        data_ema = (1.0 - adaptation_rate) * data_ema + adaptation_rate * sensor_value

    if pde_ema <= 0.0:
        pde_ema = pde_value
    else:
        pde_ema = (1.0 - adaptation_rate) * pde_ema + adaptation_rate * pde_value

    balance_ratio = data_ema / max(pde_ema, 1e-12)
    adjusted_pde = float(lambda_pde) * (balance_ratio ** adaptation_rate)
    adjusted_pde = min(
        ADAPTIVE_WEIGHT_MAX,
        max(ADAPTIVE_WEIGHT_MIN, adjusted_pde),
    )

    return {
        "lambda_sensor": float(lambda_sensor),
        "lambda_pde": adjusted_pde,
        "data_loss_ema": data_ema,
        "pde_loss_ema": pde_ema,
    }


def calculate_adaptive_loss_weights(
    sensor_loss,
    pde_loss,
    lambda_pde=LAMBDA_PDE,
):
    """Compatibility helper for adaptive data/PDE weight calculations."""
    return update_adaptive_loss_weights(
        sensor_loss,
        pde_loss,
        lambda_pde=lambda_pde,
    )


# ==================================================
# DATASET SHAPE VALIDATION
# ==================================================

def validate_training_shapes(data):
    """Verify that loaded tensors match the trainer's [N, C] contracts."""

    point_shapes = {
        "sensor_points": (3,),
        "boundary_points": (3,),
        "collocation_points": (3,),
        "initial_points": (3,),
        "reference_train_points": (3,),
        "reference_test_points": (3,),
    }
    temperature_shapes = {
        "sensor_temperature": (1,),
        "sensor_std": (1,),
        "boundary_temperature": (1,),
        "initial_temperature": (1,),
        "reference_train_temperature": (1,),
        "reference_test_temperature": (1,),
    }

    for key, (columns,) in point_shapes.items():
        tensor = data.get(key)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Dataset entry '{key}' must be a torch.Tensor.")
        if tensor.ndim != 2 or tensor.shape[1] != columns:
            raise ValueError(
                f"Dataset entry '{key}' must have shape [N, {columns}], "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.shape[0] == 0:
            raise ValueError(f"Dataset entry '{key}' must contain at least one row.")

    for key, (columns,) in temperature_shapes.items():
        tensor = data.get(key)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Dataset entry '{key}' must be a torch.Tensor.")
        if tensor.ndim != 2 or tensor.shape[1] != columns:
            raise ValueError(
                f"Dataset entry '{key}' must have shape [N, {columns}], "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.shape[0] == 0:
            raise ValueError(f"Dataset entry '{key}' must contain at least one row.")

    paired_shapes = (
        ("sensor_points", "sensor_temperature"),
        ("sensor_points", "sensor_std"),
        ("boundary_points", "boundary_temperature"),
        ("initial_points", "initial_temperature"),
        ("reference_train_points", "reference_train_temperature"),
        ("reference_test_points", "reference_test_temperature"),
    )
    for points_key, temperature_key in paired_shapes:
        point_count = data[points_key].shape[0]
        value_count = data[temperature_key].shape[0]
        if point_count != value_count:
            raise ValueError(
                f"Dataset entries '{points_key}' and '{temperature_key}' "
                f"must have the same row count, got {point_count} and {value_count}."
            )

    if not torch.isfinite(
        torch.cat(
            [
                data[key].reshape(-1)
                for key in (
                    *point_shapes,
                    *temperature_shapes,
                )
            ]
        )
    ).all():
        raise ValueError("Dataset tensors must contain only finite values.")


# ==================================================
# 6. MODEL EVALUATION
# ==================================================

def evaluate_model(model, points, actual_temperature):

    model.eval()

    with torch.no_grad():

        predictions = model(points)
        errors = predictions - actual_temperature

        mse = torch.mean(errors ** 2)
        mae = torch.mean(torch.abs(errors))
        rmse = torch.sqrt(mse)

    return {
        "mse": mse.item(),
        "mae": mae.item(),
        "rmse": rmse.item(),
    }


# ==================================================
# 7. BOUNDARY-WISE EVALUATION
# ==================================================

def evaluate_boundaries(model, boundary_points, boundary_target):

    model.eval()

    with torch.no_grad():

        predictions = model(boundary_points)
        errors = predictions - boundary_target

        x = boundary_points[:, 0]
        y = boundary_points[:, 1]

        edges = {
            "Left": torch.isclose(
                x, torch.tensor(0.0, device=x.device)
            ),
            "Right": torch.isclose(
                x, torch.tensor(0.1, device=x.device)
            ),
            "Bottom": torch.isclose(
                y, torch.tensor(0.0, device=y.device)
            ),
            "Top": torch.isclose(
                y, torch.tensor(0.06, device=y.device)
            ),
        }

        print("\nBoundary-wise Evaluation")
        print("------------------------")

        for name, mask in edges.items():

            if mask.sum() == 0:
                continue

            edge_errors = errors[mask]

            edge_mae = torch.mean(torch.abs(edge_errors))
            edge_rmse = torch.sqrt(torch.mean(edge_errors ** 2))
            edge_max = torch.max(torch.abs(edge_errors))

            print(
                f"{name}: "
                f"Samples: {mask.sum().item()} | "
                f"MAE: {edge_mae.item():.4f} K | "
                f"RMSE: {edge_rmse.item():.4f} K | "
                f"Max: {edge_max.item():.4f} K"
            )

        overall_mae = torch.mean(torch.abs(errors))
        overall_rmse = torch.sqrt(torch.mean(errors ** 2))

        print("\nOverall Boundary Results")
        print(f"MAE:  {overall_mae.item():.4f} K")
        print(f"RMSE: {overall_rmse.item():.4f} K")


# ==================================================
# 8. SAVE TRAINING HISTORY
# ==================================================

def save_training_history(history):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(HISTORY_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "epoch",
            "total_loss",
            "sensor_loss",
            "pde_loss",
            "boundary_loss",
            "initial_loss",
            "lambda_sensor",
            "lambda_pde",
            "lambda_boundary",
            "lambda_initial",
        ])

        for row in history:
            writer.writerow(row)

    print("\nTraining history saved to:", HISTORY_PATH)


def save_training_history_json(history, path=HISTORY_JSON_PATH):
    """Export loss history in the dashboard-friendly epoch record format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for row in history:
        if len(row) >= 10:
            records.append({
                "epoch": int(row[0]),
                "total_loss": float(row[1]),
                "data_loss": float(row[2]),
                "pde_loss": float(row[3]),
                "physics_loss": float(row[4] + row[5]),
                "sensor_loss": float(row[2]),
                "boundary_loss": float(row[4]),
                "initial_loss": float(row[5]),
                "lambda_sensor": float(row[6]),
                "lambda_pde": float(row[7]),
                "lambda_boundary": float(row[8]),
                "lambda_initial": float(row[9]),
            })
        else:
            records.append({
                "epoch": int(row[0]),
                "total_loss": float(row[1]),
                "data_loss": float(row[2]),
                "pde_loss": float(row[3]),
                "physics_loss": float(row[4] + row[5]),
            })

    with path.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2)

    print("Structured training history saved to:", path)
    return records


# ==================================================
# 9. GENERATE LOSS CONVERGENCE GRAPH
# ==================================================

def plot_loss_convergence(history):

    epochs = [row[0] for row in history]

    total_losses = [row[1] for row in history]
    sensor_losses = [row[2] for row in history]
    pde_losses = [row[3] for row in history]
    boundary_losses = [row[4] for row in history]
    initial_losses = [row[5] for row in history]

    plt.figure(figsize=(12, 7))

    plt.plot(
        epochs,
        total_losses,
        label="Total Loss",
        linewidth=2,
    )

    plt.plot(epochs, sensor_losses, label="Sensor Loss")
    plt.plot(epochs, pde_losses, label="PDE Loss")
    plt.plot(epochs, boundary_losses, label="Boundary Loss")
    plt.plot(epochs, initial_losses, label="Initial Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Day 2 PINN Training Loss Convergence")

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        LOSS_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("Loss convergence graph saved to:", LOSS_PLOT_PATH)


# ==================================================
# 10. TRAINING FUNCTION
# ==================================================

def train():

    set_reproducible_seed(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("Boundary loss weight:", LAMBDA_BOUNDARY)
    print("Checkpoint:", CHECKPOINT_PATH)

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    data = load_dataset(device=str(device))
    validate_training_shapes(data)

    print("Dataset loaded successfully.")

    # --------------------------------------------------
    # Model and optimizer
    # --------------------------------------------------

    model = ThermalPINN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    start_epoch = 1
    resume_path = next(
        (
            path
            for path in (
                BEST_CHECKPOINT_PATH,
                MODEL_CHECKPOINT_PATH,
                CHECKPOINT_PATH,
                DAY2_CHECKPOINT_PATH,
            )
            if path.is_file()
        ),
        CHECKPOINT_PATH,
    )
    if resume_path.is_file():
        checkpoint = load_checkpoint(
            resume_path,
            model,
            optimizer,
            device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(f"Resuming training from {resume_path} at epoch {start_epoch}.")

    # --------------------------------------------------
    # Dataset references
    # --------------------------------------------------

    sensor_points = data["sensor_points"]
    sensor_temperature = data["sensor_temperature"]
    sensor_std = data["sensor_std"]

    boundary_points = data["boundary_points"]
    boundary_temperature = data["boundary_temperature"]

    collocation_points = data["collocation_points"]

    initial_points = data["initial_points"]
    initial_temperature = data["initial_temperature"]

    sensor_weights = calculate_sensor_weights(sensor_std)

    # Store all epoch losses
    history = []
    lambda_sensor = LAMBDA_SENSOR
    lambda_pde = LAMBDA_PDE
    lambda_boundary = LAMBDA_BOUNDARY
    lambda_initial = LAMBDA_INITIAL
    data_loss_ema = DATA_LOSS_EMA
    pde_loss_ema = PDE_LOSS_EMA
    best_loss = float("inf")
    best_epoch = 0

    print("Sensor weights calculated.")
    print("Adaptive loss weighting enabled.")
    print("Starting Day 2 PINN training...\n")

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, EPOCHS + 1):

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
            BATCH_SIZE,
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
            batch_size=BATCH_SIZE,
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
            batch_size=BATCH_SIZE,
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
            batch_size=BATCH_SIZE,
        )

        initial_loss = initial_condition_loss(
            model,
            initial_batch,
            initial_target,
        ) / (TEMPERATURE_SCALE ** 2)

        # ==============================================
        # TOTAL PINN LOSS
        # ==============================================

        adaptive_weights = update_adaptive_loss_weights(
            sensor_loss,
            pde_loss,
            lambda_pde=lambda_pde,
            lambda_sensor=lambda_sensor,
            data_ema=data_loss_ema,
            pde_ema=pde_loss_ema,
            adaptation_rate=ADAPTIVE_WEIGHT_RATE,
        )
        lambda_sensor = adaptive_weights["lambda_sensor"]
        lambda_pde = adaptive_weights["lambda_pde"]
        data_loss_ema = adaptive_weights["data_loss_ema"]
        pde_loss_ema = adaptive_weights["pde_loss_ema"]

        total_loss = (
            lambda_sensor * sensor_loss
            + lambda_pde * pde_loss
            + lambda_boundary * boundary_loss
            + lambda_initial * initial_loss
        )

        total_loss.backward()
        optimizer.step()
        completed_epoch = epoch

        # ==============================================
        # RECORD TRAINING HISTORY
        # ==============================================

        history.append([
            epoch,
            total_loss.item(),
            sensor_loss.item(),
            pde_loss.item(),
            boundary_loss.item(),
            initial_loss.item(),
            lambda_sensor,
            lambda_pde,
            lambda_boundary,
            lambda_initial,
        ])

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            best_epoch = epoch
            best_checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "alpha": ALPHA,
                "epochs": EPOCHS,
                "layers": [3, 64, 64, 64, 1],
                "temperature_scale": TEMPERATURE_SCALE,
                "time_scale": TIME_SCALE,
                "learning_rate": LEARNING_RATE,
                "lambda_sensor": lambda_sensor,
                "lambda_pde": lambda_pde,
                "lambda_boundary": lambda_boundary,
                "lambda_initial": lambda_initial,
                "best_loss": best_loss,
            }
            save_checkpoint(BEST_CHECKPOINT_PATH, best_checkpoint)

        # ==============================================
        # TRAINING LOGS
        # ==============================================

        if (
            epoch == 1
            or epoch % 100 == 0
            or epoch == EPOCHS
        ):

            print(
                f"Epoch [{epoch}/{EPOCHS}] "
                f"Total: {total_loss.item():.6f} | "
                f"Sensor: {sensor_loss.item():.6f} | "
                f"PDE: {pde_loss.item():.6f} | "
                f"Boundary: {boundary_loss.item():.6f} | "
                f"Initial: {initial_loss.item():.6f}"
            )

    # ==================================================
    # 11. SAVE DAY 2 MODEL CHECKPOINT
    # ==================================================

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": completed_epoch,
        "alpha": ALPHA,
        "epochs": EPOCHS,
        "layers": [3, 64, 64, 64, 1],
        "temperature_scale": TEMPERATURE_SCALE,
        "time_scale": TIME_SCALE,
        "learning_rate": LEARNING_RATE,
        "lambda_sensor": lambda_sensor,
        "lambda_pde": lambda_pde,
        "lambda_boundary": lambda_boundary,
        "lambda_initial": lambda_initial,
        "best_epoch": best_epoch,
        "best_loss": best_loss if best_loss != float("inf") else None,
    }

    save_checkpoint(CHECKPOINT_PATH, checkpoint)
    save_checkpoint(DAY2_CHECKPOINT_PATH, checkpoint)
    save_checkpoint(MODEL_CHECKPOINT_PATH, checkpoint)

    print("\nDay 2 model saved to:", CHECKPOINT_PATH)
    print("Day 2 model checkpoint saved to:", DAY2_CHECKPOINT_PATH)
    print("Week 1 model checkpoint saved to:", MODEL_CHECKPOINT_PATH)
    print("Best model checkpoint saved to:", BEST_CHECKPOINT_PATH)
    if best_epoch:
        print(f"Best epoch: {best_epoch} | Best total loss: {best_loss:.6f}")

    # ==================================================
    # 12. SAVE CSV, JSON, AND LOSS GRAPH
    # ==================================================

    save_training_history(history)
    save_training_history_json(history)
    plot_loss_convergence(history)

    # ==================================================
    # 13. REFERENCE TEST EVALUATION
    # ==================================================

    print("\nEvaluating held-out reference test data...")

    test_metrics = evaluate_model(
        model,
        data["reference_test_points"],
        data["reference_test_temperature"],
    )

    print("\nReference Test Results")
    print("----------------------")
    print(f"MSE:  {test_metrics['mse']:.6f} K^2")
    print(f"MAE:  {test_metrics['mae']:.6f} K")
    print(f"RMSE: {test_metrics['rmse']:.6f} K")

    # ==================================================
    # 14. BOUNDARY EVALUATION
    # ==================================================

    evaluate_boundaries(
        model,
        boundary_points,
        boundary_temperature,
    )

    print("\nDay 2 PINN training completed.")


# ==================================================
# 15. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":
    train()
