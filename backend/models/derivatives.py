import torch
def _compute_derivative(output, inputs):
    """Compute derivatives using PyTorch autograd."""
    return torch.autograd.grad(
        outputs=output.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]


def first_order_derivatives(model, points):
    """
    Calculate first-order temperature derivatives in 3D.

    Inputs:
        model: PINN predicting temperature.
        points: Tensor [N, 4] containing [x, y, z, t].

    Returns:
        Dictionary containing dT_dx, dT_dy, dT_dz and dT_dt.
    """
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(
            "points must have shape [N, 4]: [x, y, z, t]."
        )

    points = points.detach().clone().requires_grad_(True)

    temperature = model(points)

    if temperature.shape != (points.shape[0], 1):
        raise ValueError(
            "Model must return temperature with shape [N, 1]."
        )

    derivatives = _compute_derivative(temperature, points)

    return {
        "dT_dx": derivatives[:, 0:1],
        "dT_dy": derivatives[:, 1:2],
        "dT_dz": derivatives[:, 2:3],
        "dT_dt": derivatives[:, 3:4],
    }