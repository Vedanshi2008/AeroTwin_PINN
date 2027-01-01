import torch
import torch.nn as nn
import pytest

from backend.physics.physics_verification import (
    calculate_boundary_drift,
    calculate_pde_residual_metrics,
    calculate_heat_content_balance,
)


class ConstantTemperatureModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(0.0))

    def forward(self, points):
        return 300.0 + points[:, 0:1] * 0.0 + self.dummy * 0.0


class AnalyticalHeatModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.tensor(0.0))

    def forward(self, points):
        x = points[:, 0:1]
        y = points[:, 1:2]
        t = points[:, 2:3]

        return (
            300.0
            + x**2
            + y**2
            + 4.0 * 5e-6 * t
            + self.dummy * 0.0
        )


def test_boundary_drift_is_zero_for_exact_boundary():
    model = ConstantTemperatureModel()
    points = torch.rand(10, 3)

    metrics = calculate_boundary_drift(
        model, points, torch.full((10, 1), 300.0)
    )

    assert metrics["mae_K"] == pytest.approx(0.0)
    assert metrics["max_abs_error_K"] == pytest.approx(0.0)
    assert metrics["finite"] is True


def test_boundary_drift_detects_temperature_error():
    model = ConstantTemperatureModel()
    points = torch.rand(10, 3)

    metrics = calculate_boundary_drift(
        model, points, torch.full((10, 1), 290.0)
    )

    assert metrics["mae_K"] == pytest.approx(10.0)
    assert metrics["max_abs_error_K"] == pytest.approx(10.0)


def test_analytical_heat_solution_has_zero_pde_residual():
    model = AnalyticalHeatModel()
    points = torch.rand(20, 3)

    metrics = calculate_pde_residual_metrics(
        model, points, alpha=5e-6
    )

    assert metrics["mae_K_per_s"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["max_abs_K_per_s"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["finite"] is True


def test_constant_temperature_has_zero_heat_balance_error():
    model = ConstantTemperatureModel()

    metrics = calculate_heat_content_balance(
        model,
        torch.linspace(0.0, 0.1, 11),
        torch.linspace(0.0, 0.06, 7),
        torch.linspace(0.0, 10.0, 3),
        alpha=5e-6,
    )

    assert metrics["finite"] is True
    assert metrics["time_intervals"] == 2
    assert metrics["max_abs_balance_error_K_m2_per_s"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_heat_balance_rejects_non_increasing_coordinates():
    model = ConstantTemperatureModel()

    with pytest.raises(ValueError, match="increasing"):
        calculate_heat_content_balance(
            model,
            torch.tensor([0.0, 0.1, 0.05]),
            torch.linspace(0.0, 0.06, 3),
            torch.linspace(0.0, 10.0, 3),
            alpha=5e-6,
        )