import torch
from models.pinn_model import ThermalPINN


def main() -> None:
    model = ThermalPINN()
    sample_input = torch.rand((10, 4))  # [x, y, z, t]

    with torch.inference_mode():
        output = model(sample_input)

    expected_shape = (sample_input.shape[0], 1)
    if tuple(output.shape) != expected_shape:
        raise RuntimeError(
            f"Expected model output shape {expected_shape}, got {tuple(output.shape)}"
        )
    if not torch.isfinite(output).all().item():
        raise RuntimeError("Model output contains non-finite values")

    print(
        f"AeroTwin PINN initialized. Output shape: {tuple(output.shape)}; "
        "all values finite: True"
    )


if __name__ == "__main__":
    main()