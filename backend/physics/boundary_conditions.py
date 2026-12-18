
import torch


def _temperature_output(model, points):
    """Return one predicted temperature per input point."""
    temperature = model(points)

    if temperature.shape != (points.shape[0], 1):
        raise ValueError("Model must return temperature with shape [N, 1].")

    return temperature.squeeze(1)


def dirichlet_boundary_loss(model, boundary_points, target_temperature):
    """
    Calculate fixed-temperature boundary loss.

    boundary_points: [N, 3] containing [x, y, t].
    target_temperature: Prescribed temperature in Kelvin.
    """
    predicted = _temperature_output(model, boundary_points)

    target = torch.as_tensor(
        target_temperature,
        dtype=predicted.dtype,
        device=predicted.device,
    ).reshape(-1)

    if target.numel() == 1:
        target = target.expand_as(predicted)

    if target.shape != predicted.shape:
        raise ValueError("Target temperature must contain one value per point.")

    return torch.mean((predicted - target) ** 2)


def initial_condition_loss(model, initial_points, initial_temperature):
    """
    Calculate initial temperature loss at t = 0.

    initial_points: [N, 3] containing [x, y, t].
    """
    return dirichlet_boundary_loss(
        model,
        initial_points,
        initial_temperature,
    )


def neumann_boundary_loss(
    model,
    boundary_points,
    normals,
    heat_flux,
    thermal_conductivity,
):
    """
    Calculate prescribed heat-flux boundary loss.

    Uses Fourier's law:
        q_n = -k * (grad(T) dot normal)

    boundary_points: [N, 3] containing [x, y, t].
    normals: [N, 2] outward normals.
    """
    if thermal_conductivity <= 0:
        raise ValueError("Thermal conductivity must be positive.")

    points = boundary_points.detach().clone().requires_grad_(True)
    temperature = _temperature_output(model, points)

    gradients = torch.autograd.grad(
        outputs=temperature.sum(),
        inputs=points,
        create_graph=True,
    )[0]

    spatial_gradients = gradients[:, :2]

    normals = torch.as_tensor(
        normals,
        dtype=points.dtype,
        device=points.device,
    )

    if normals.shape != spatial_gradients.shape:
        raise ValueError("Normals must have shape [N, 2].")

    lengths = torch.linalg.vector_norm(normals, dim=1, keepdim=True)

    if torch.any(lengths == 0):
        raise ValueError("Boundary normals must be non-zero.")

    unit_normals = normals / lengths

    predicted_flux = -thermal_conductivity * torch.sum(
        spatial_gradients * unit_normals,
        dim=1,
    )

    target_flux = torch.as_tensor(
        heat_flux,
        dtype=predicted_flux.dtype,
        device=predicted_flux.device,
    ).reshape(-1)

    if target_flux.numel() == 1:
        target_flux = target_flux.expand_as(predicted_flux)

    if target_flux.shape != predicted_flux.shape:
        raise ValueError("Heat flux must contain one value per point.")

    return torch.mean((predicted_flux - target_flux) ** 2)
