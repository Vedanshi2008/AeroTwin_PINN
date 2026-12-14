
import torch

from backend.models.pinn_model import ThermalPINN


if __name__ == "__main__":

    # Initialize the 2D Thermal PINN model
    model = ThermalPINN()

    # Sample input: [x, y, t]
    sample_input = torch.rand((10, 3))

    # Forward pass
    output = model(sample_input)

    print("AeroTwin 2D PINN initialized successfully.")
    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)
