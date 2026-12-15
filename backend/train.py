import torch
from models.pinn_model import ThermalPINN


def main() -> None:
    model = ThermalPINN()
    sample_input = torch.rand((10, 4))  # [x, y, z, t]

    with torch.inference_mode():
        output = model(sample_input)

    print("AeroTwin PINN initialized. Output shape:", output.shape)


if __name__ == "__main__":
    main()