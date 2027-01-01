
import torch


DEFAULT_TEMPERATURE_THRESHOLD_K = 335.0


def calculate_temperature_gradient(model, points):
    """
    Calculate temperature and spatial gradients at physical coordinates.

    Args:
        model: Trained ThermalPINN model.
        points: Tensor [N, 3] containing [x, y, t] in metres and seconds.

    Returns:
        Dictionary containing temperature, gradient components,
        and gradient magnitude.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N, 3]: [x, y, t].")

    coordinates = points.detach().clone().requires_grad_(True)

    temperature = model(coordinates)

    if temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("Model must return temperature with shape [N, 1].")

    gradients = torch.autograd.grad(
        outputs=temperature.sum(),
        inputs=coordinates,
        create_graph=False,
    )[0]

    gradient_x = gradients[:, 0]
    gradient_y = gradients[:, 1]

    gradient_magnitude = torch.sqrt(
        gradient_x**2 + gradient_y**2
    )

    return {
        "temperature_K": temperature.detach().squeeze(1),
        "gradient_x_K_per_m": gradient_x.detach(),
        "gradient_y_K_per_m": gradient_y.detach(),
        "gradient_magnitude_K_per_m": gradient_magnitude.detach(),
    }


def detect_hotspots(
    model,
    points,
    safe_gradient_threshold_K_per_m,
    temperature_threshold_K=DEFAULT_TEMPERATURE_THRESHOLD_K,
):
    """
    Flag points exceeding both temperature and gradient thresholds.

    The safe gradient threshold must be supplied by the caller.
    It is not an approved engineering safety limit unless validated
    by the project team.
    """
    if safe_gradient_threshold_K_per_m <= 0:
        raise ValueError("Safe gradient threshold must be positive.")

    if temperature_threshold_K <= 0:
        raise ValueError("Temperature threshold must be positive.")

    diagnostics = calculate_temperature_gradient(model, points)

    temperature = diagnostics["temperature_K"]
    gradient = diagnostics["gradient_magnitude_K_per_m"]

    hotspot_mask = (
        (temperature > temperature_threshold_K)
        & (gradient > safe_gradient_threshold_K_per_m)
    )

    alerts = []

    for index in torch.where(hotspot_mask)[0].tolist():
        alerts.append({
            "x_m": float(points[index, 0].item()),
            "y_m": float(points[index, 1].item()),
            "time_s": float(points[index, 2].item()),
            "temperature_K": float(temperature[index].item()),
            "gradient_x_K_per_m": float(
                diagnostics["gradient_x_K_per_m"][index].item()
            ),
            "gradient_y_K_per_m": float(
                diagnostics["gradient_y_K_per_m"][index].item()
            ),
            "gradient_magnitude_K_per_m": float(
                gradient[index].item()
            ),
            "temperature_threshold_K": float(temperature_threshold_K),
            "safe_gradient_threshold_K_per_m": float(
                safe_gradient_threshold_K_per_m
            ),
            "diagnostic": "High temperature and high spatial thermal gradient",
        })

    return {
        "status": "hotspot_detected" if alerts else "normal",
        "temperature_threshold_K": float(temperature_threshold_K),
        "safe_gradient_threshold_K_per_m": float(
            safe_gradient_threshold_K_per_m
        ),
        "hotspot_count": len(alerts),
        "alerts": alerts,
    }



