
import csv
import torch
import matplotlib.pyplot as plt
from pathlib import Path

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

RANDOM_SEED = 42


# ==================================================
# 3. DAY 2 OUTPUT PATHS
# ==================================================

CHECKPOINT_DIR = Path("saved_models")
CHECKPOINT_PATH = CHECKPOINT_DIR / "thermal_pinn_day2.pth"

RESULTS_DIR = Path("results")
HISTORY_PATH = RESULTS_DIR / "day2_training_history.csv"
LOSS_PLOT_PATH = RESULTS_DIR / "day2_loss_convergence.png"


# ==================================================
# 4. MINI-BATCH SAMPLING
# ==================================================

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


# ==================================================
# 5. SENSOR UNCERTAINTY WEIGHTS
# ==================================================

def calculate_sensor_weights(sensor_std):

    safe_std = sensor_std.clamp_min(1e-6)

    weights = (safe_std.mean() / safe_std) ** 2

    return weights / weights.mean()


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
        ])

        for row in history:
            writer.writerow(row)

    print("\nTraining history saved to:", HISTORY_PATH)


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

    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    print("Boundary loss weight:", LAMBDA_BOUNDARY)
    print("Checkpoint:", CHECKPOINT_PATH)

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    data = load_dataset(device=device)

    print("Dataset loaded successfully.")

    # --------------------------------------------------
    # Model and optimizer
    # --------------------------------------------------

    model = ThermalPINN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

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

    print("Sensor weights calculated.")
    print("Starting Day 2 PINN training...\n")

    # --------------------------------------------------
    # Training loop
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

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

        total_loss = (
            LAMBDA_SENSOR * sensor_loss
            + LAMBDA_PDE * pde_loss
            + LAMBDA_BOUNDARY * boundary_loss
            + LAMBDA_INITIAL * initial_loss
        )

        total_loss.backward()
        optimizer.step()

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
        ])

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
        "alpha": ALPHA,
        "epochs": EPOCHS,
        "layers": [3, 64, 64, 64, 1],
        "temperature_scale": TEMPERATURE_SCALE,
        "time_scale": TIME_SCALE,
        "learning_rate": LEARNING_RATE,
        "lambda_sensor": LAMBDA_SENSOR,
        "lambda_pde": LAMBDA_PDE,
        "lambda_boundary": LAMBDA_BOUNDARY,
        "lambda_initial": LAMBDA_INITIAL,
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH,
    )

    print("\nDay 2 model saved to:", CHECKPOINT_PATH)

    # ==================================================
    # 12. SAVE CSV AND LOSS GRAPH
    # ==================================================

    save_training_history(history)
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
