"""Thermal response model and illustrative default parameters."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ThermalParameters:
    """Illustrative parameters for a one-state thermal system.

    Time is represented in seconds internally. The values are intentionally
    illustrative and do not describe a real device.
    """

    initial_temperature_c: float = 20.0
    ambient_temperature_c: float = 20.0
    target_temperature_c: float = 60.0
    heat_capacity_j_per_c: float = 12_000.0
    heat_loss_w_per_c: float = 2.0
    horizon_minutes: float = 30.0
    baseline_power_w: float = 250.0
    max_power_w: float = 2_000.0
    power_bounds: tuple[float, float] = (0.0, 2_000.0)
    sweep_powers_w: tuple[float, ...] = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0)
    sweep_heat_loss_coefficients: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0)

    def __post_init__(self) -> None:
        scalar_values = (
            self.initial_temperature_c,
            self.ambient_temperature_c,
            self.target_temperature_c,
            self.heat_capacity_j_per_c,
            self.heat_loss_w_per_c,
            self.horizon_minutes,
            self.baseline_power_w,
            self.max_power_w,
        )
        if not all(math.isfinite(float(value)) for value in scalar_values):
            raise ValueError("Thermal parameters must be finite numbers.")
        if self.heat_capacity_j_per_c <= 0:
            raise ValueError("heat_capacity_j_per_c must be greater than zero.")
        if self.heat_loss_w_per_c <= 0:
            raise ValueError("heat_loss_w_per_c must be greater than zero.")
        if self.horizon_minutes <= 0:
            raise ValueError("horizon_minutes must be greater than zero.")
        if self.baseline_power_w < 0 or self.max_power_w < 0:
            raise ValueError("Heating powers must be non-negative.")
        if len(self.power_bounds) != 2:
            raise ValueError("power_bounds must contain a lower and upper bound.")
        lower, upper = (float(value) for value in self.power_bounds)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower < 0 or upper <= lower:
            raise ValueError("power_bounds must be finite, non-negative, and ordered.")
        if not math.isclose(upper, self.max_power_w):
            raise ValueError("power_bounds upper bound must match max_power_w.")
        if not self.sweep_powers_w or not self.sweep_heat_loss_coefficients:
            raise ValueError("Parameter sweep ranges must not be empty.")
        if any(float(power) < 0 for power in self.sweep_powers_w):
            raise ValueError("sweep_powers_w must contain non-negative values.")
        if any(float(coefficient) <= 0 for coefficient in self.sweep_heat_loss_coefficients):
            raise ValueError("Sweep heat-loss coefficients must be greater than zero.")

    @property
    def horizon_seconds(self) -> float:
        return self.horizon_minutes * 60.0


def validate_power(power_w: float) -> float:
    """Validate and normalize a constant heating-power input."""

    power = float(power_w)
    if not math.isfinite(power) or power < 0:
        raise ValueError("heating_power_w must be a finite, non-negative number.")
    return power


def thermal_rhs(
    time_seconds: float,
    state: Sequence[float] | np.ndarray,
    parameters: ThermalParameters,
    heating_power_w: float,
) -> np.ndarray:
    """Return dT/dt for C*dT/dt = P - k*(T - T_ambient)."""

    del time_seconds
    power = validate_power(heating_power_w)
    temperature_c = float(state[0])
    derivative_c_per_s = (
        power - parameters.heat_loss_w_per_c * (temperature_c - parameters.ambient_temperature_c)
    ) / parameters.heat_capacity_j_per_c
    return np.asarray([derivative_c_per_s], dtype=float)
