
import torch


def _compute_derivative(output, inputs):
    """Compute the gradient of output with respect to inputs."""
    return torch.autograd.grad(
        outputs=output.sum(),
        inputs=inputs,
        create_graph=True,
    )[0]


def heat_equation_residual(model, points, alpha):
    """
    Calculate the 3D transient heat equation residual.

    Inputs:
        model: PINN model predicting temperature.
        points: Tensor [N, 4] containing [x, y, z, t].
        alpha: Positive thermal diffusivity.

    Heat equation:
        dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2)

    Returns:
        PDE residual tensor of shape [N, 1].
    """
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("points must have shape [N, 4]: [x, y, z, t].")

    if alpha <= 0:
        raise ValueError("Thermal diffusivity alpha must be positive.")

    points = points.detach().clone().requires_grad_(True)

    temperature = model(points)

    if temperature.shape != (points.shape[0], 1):
        raise ValueError("Model must return temperature with shape [N, 1].")

    first_derivatives = _compute_derivative(temperature, points)

    dT_dx = first_derivatives[:, 0:1]
    dT_dy = first_derivatives[:, 1:2]
    dT_dz = first_derivatives[:, 2:3]
    dT_dt = first_derivatives[:, 3:4]

    d2T_dx2 = _compute_derivative(dT_dx, points)[:, 0:1]
    d2T_dy2 = _compute_derivative(dT_dy, points)[:, 1:2]
    d2T_dz2 = _compute_derivative(dT_dz, points)[:, 2:3]

    laplacian = d2T_dx2 + d2T_dy2 + d2T_dz2

    residual = dT_dt - alpha * laplacian

    return residual


def heat_equation_loss(model, points, alpha):
    """Calculate the mean squared 3D heat equation residual."""
    residual = heat_equation_residual(model, points, alpha)
    return torch.mean(residual ** 2)
