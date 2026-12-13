
import torch


def _temperature_output(model, points):
    """Evaluate the PINN and return one temperature per point."""
    temperature = model(points)

    if temperature.ndim == 2 and temperature.shape[1] == 1:
        temperature = temperature.squeeze(1)

    if temperature.ndim != 1 or temperature.shape[0] != points.shape[0]:
        raise ValueError(
            "The model must return one temperature per input point."
        )

    return temperature


def dirichlet_boundary_loss(model, boundary_points, target_temperature):
    """
    Calculate Dirichlet boundary-condition loss.

    boundary_points: Tensor of shape [N, 4] containing [x, y, z, t].
    target_temperature: Prescribed temperature at each boundary point.
    """
    predicted_temperature = _temperature_output(model, boundary_points)

    target_temperature = torch.as_tensor(
        target_temperature,
        dtype=predicted_temperature.dtype,
        device=predicted_temperature.device,
    ).reshape(-1)

    if target_temperature.numel() == 1:
        target_temperature = target_temperature.expand_as(predicted_temperature)

    if target_temperature.shape != predicted_temperature.shape:
        raise ValueError("Target temperature must contain one value per point.")

    return torch.mean((predicted_temperature - target_temperature) ** 2)


def initial_condition_loss(model, initial_points, initial_temperature):
    """
    Calculate initial-condition loss at t = 0.

    initial_points: Tensor of shape [N, 4] containing [x, y, z, t].
    initial_temperature: Prescribed initial temperature.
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
    Calculate Neumann boundary-condition loss.

    Uses Fourier's law:
        q_n = -k * (grad(T) . n)

    boundary_points: Tensor of shape [N, 4] containing [x, y, z, t].
    normals: Outward unit normals, shape [N, 3].
    heat_flux: Prescribed outward heat flux.
    thermal_conductivity: Positive thermal conductivity k.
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

    spatial_gradients = gradients[:, :3]

    normals = torch.as_tensor(
        normals,
        dtype=points.dtype,
        device=points.device,
    )

    if normals.shape != spatial_gradients.shape:
        raise ValueError("Normals must have shape [N, 3].")

    normal_lengths = torch.linalg.vector_norm(
        normals, dim=1, keepdim=True
    )

    if torch.any(normal_lengths == 0):
        raise ValueError("Boundary normals must be non-zero.")

    unit_normals = normals / normal_lengths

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
