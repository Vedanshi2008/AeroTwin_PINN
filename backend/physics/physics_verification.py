"""Physics verification metrics for the trained 2D thermal PINN."""

import torch

from backend.physics.pde_residual import heat_equation_residual


def calculate_boundary_drift(model, boundary_points, target_temperature):
    """Calculate temperature drift from prescribed boundary values."""
    predicted = model(boundary_points)

    target = torch.as_tensor(
        target_temperature,
        dtype=predicted.dtype,
        device=predicted.device,
    ).reshape_as(predicted)

    error = predicted - target

    return {
        "mae_K": float(error.detach().abs().mean()),
        "rmse_K": float(torch.sqrt(error.detach().square().mean())),
        "max_abs_error_K": float(error.detach().abs().max()),
        "finite": bool(torch.isfinite(predicted).all()),
    }


def calculate_pde_residual_metrics(model, points, alpha):
    """Calculate absolute heat-equation residual statistics."""
    residual = heat_equation_residual(model, points, alpha)
    absolute = residual.detach().abs()

    return {
        "mae_K_per_s": float(absolute.mean()),
        "rmse_K_per_s": float(torch.sqrt(absolute.square().mean())),
        "max_abs_K_per_s": float(absolute.max()),
        "finite": bool(torch.isfinite(residual).all()),
    }


def calculate_heat_content_balance(
    model,
    x_values,
    y_values,
    time_values,
    alpha,
):
    """
    Check the integrated heat-equation balance.

    For the source-free 2D heat equation:

        d/dt integral(T dA) = alpha * integral(boundary grad(T).n ds)

    The result is a temperature-area balance, not total energy in joules.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    x = torch.as_tensor(x_values, dtype=dtype, device=device)
    y = torch.as_tensor(y_values, dtype=dtype, device=device)
    times = torch.as_tensor(time_values, dtype=dtype, device=device)

    if len(x) < 2 or len(y) < 2 or len(times) < 2:
        raise ValueError("At least two coordinates are required per axis.")

    if not torch.all(x[1:] > x[:-1]) or not torch.all(y[1:] > y[:-1]):
        raise ValueError("Spatial coordinates must be increasing.")

    if not torch.all(times[1:] > times[:-1]):
        raise ValueError("Time coordinates must be increasing.")

    dx = float((x[-1] - x[0]).detach())
    dy = float((y[-1] - y[0]).detach())

    heat_contents = []
    boundary_fluxes = []

    for time_value in times:
        xx, yy = torch.meshgrid(x, y, indexing="xy")

        spatial_points = torch.stack(
            [
                xx.reshape(-1),
                yy.reshape(-1),
                torch.full_like(xx.reshape(-1), time_value),
            ],
            dim=1,
        ).detach().requires_grad_(True)

        temperature = model(spatial_points).reshape(len(y), len(x))

        # Integrate temperature over the rectangular spatial domain.
        heat_content = torch.trapezoid(
            torch.trapezoid(temperature, x, dim=1),
            y,
            dim=0,
        )

        gradients = torch.autograd.grad(
            temperature.sum(),
            spatial_points,
            create_graph=False,
        )[0]

        gradient_x = gradients[:, 0].reshape(len(y), len(x))
        gradient_y = gradients[:, 1].reshape(len(y), len(x))

        # Outward normal gradient integrated around all four edges.
        left = -torch.trapezoid(gradient_x[:, 0], y)
        right = torch.trapezoid(gradient_x[:, -1], y)
        bottom = -torch.trapezoid(gradient_y[0, :], x)
        top = torch.trapezoid(gradient_y[-1, :], x)

        boundary_integral = left + right + bottom + top

        heat_contents.append(heat_content.detach())
        boundary_fluxes.append(boundary_integral.detach())

    heat_contents = torch.stack(heat_contents)
    boundary_fluxes = torch.stack(boundary_fluxes)

    observed_rate = torch.diff(heat_contents) / torch.diff(times)
    predicted_rate = alpha * (
        boundary_fluxes[:-1] + boundary_fluxes[1:]
    ) / 2.0

    balance_error = observed_rate - predicted_rate

    return {
        "heat_content_initial_K_m2": float(heat_contents[0]),
        "heat_content_final_K_m2": float(heat_contents[-1]),
        "max_abs_balance_error_K_m2_per_s": float(
            balance_error.abs().max()
        ),
        "mean_abs_balance_error_K_m2_per_s": float(
            balance_error.abs().mean()
        ),
        "finite": bool(
            torch.isfinite(heat_contents).all()
            and torch.isfinite(boundary_fluxes).all()
            and torch.isfinite(balance_error).all()
        ),
        "time_intervals": int(len(times) - 1),
    }