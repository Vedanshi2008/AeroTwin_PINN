
import torch


def _compute_derivative(output, inputs):
    """Compute derivatives using PyTorch autograd."""
    return torch.autograd.grad(
        outputs=output.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]


def heat_equation_residual(model, points, alpha):
    """
    Calculate the 2D transient heat equation residual.

    Inputs:
        model: PINN predicting temperature.
        points: Tensor [N, 3] containing [x, y, t].
        alpha: Thermal diffusivity in m^2/s.

    Governing equation:
        T_t = alpha * (T_xx + T_yy)

    Residual:
        r = T_t - alpha * (T_xx + T_yy)
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]: [x, y, t].")

    if alpha <= 0:
        raise ValueError("Thermal diffusivity alpha must be positive.")

    points = points.detach().clone().requires_grad_(True)

    temperature = model(points)

    if temperature.shape != (points.shape[0], 1):
        raise ValueError("Model must return temperature with shape [N, 1].")

    first_derivatives = _compute_derivative(temperature, points)

    dT_dx = first_derivatives[:, 0:1]
    dT_dy = first_derivatives[:, 1:2]
    dT_dt = first_derivatives[:, 2:3]

    d2T_dx2 = _compute_derivative(dT_dx, points)[:, 0:1]
    d2T_dy2 = _compute_derivative(dT_dy, points)[:, 1:2]

    laplacian = d2T_dx2 + d2T_dy2

    return dT_dt - alpha * laplacian


def heat_equation_loss(model, points, alpha):
    """Calculate mean squared 2D heat equation residual."""
    residual = heat_equation_residual(model, points, alpha)
    return torch.mean(residual ** 2)
