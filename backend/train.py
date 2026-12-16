import torch
from models.pinn_model import ThermalPINN

if __name__ == "__main__":
    model = ThermalPINN()
    sample_input = torch.rand((10, 4))  # [x, y, z, t]
    output = model(*sample_input.unbind(dim=1))
    print("AeroTwin PINN initialized. Output shape:", output.shape)