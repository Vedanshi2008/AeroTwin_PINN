from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.inference import (
    BATCH_SIZE,
    OUTPUT_DIR,
    export_temperature_grid,
    generate_temperature_grid as _generate_temperature_grid,
    load_model as _load_model,
    resolve_checkpoint_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = resolve_checkpoint_path()


def load_model(device: str | torch.device = "cpu"):
    model, checkpoint, _ = _load_model(device)
    return model, checkpoint


def generate_temperature_grid(
    model: torch.nn.Module,
    device: str | torch.device,
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> np.ndarray:
    return _generate_temperature_grid(
        model,
        device=device,
        x_values=x_values,
        y_values=y_values,
    )


def main() -> None:
    temperature, _, grid_path, metadata_path = export_temperature_grid(
        output_dir=OUTPUT_DIR,
        batch_size=BATCH_SIZE,
    )
    print("AeroTwin PINN Temperature Grid Export")
    print("-------------------------------------")
    print("Loading checkpoint:", resolve_checkpoint_path().name)
    print("\nEXPORT SUCCESSFUL")
    print("-----------------")
    print("Grid shape:", temperature.shape)
    print("Prediction count:", temperature.size)
    print(f"Minimum temperature: {temperature.min():.4f} K")
    print(f"Maximum temperature: {temperature.max():.4f} K")
    print(f"Mean temperature: {temperature.mean():.4f} K")
    print("Grid file:", grid_path)
    print("Metadata file:", metadata_path)


if __name__ == "__main__":
    main()
