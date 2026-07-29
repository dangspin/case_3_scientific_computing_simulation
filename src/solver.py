"""Numerical integration helpers for the thermal response model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp

from .model import ThermalParameters, thermal_rhs, validate_power


@dataclass(frozen=True)
class SimulationResult:
    """A compact, serializable view of one solver run."""

    time_seconds: np.ndarray
    temperature_c: np.ndarray
    heating_power_w: float
    success: bool
    message: str


def make_time_grid(parameters: ThermalParameters, points: int = 361) -> np.ndarray:
    """Return an evenly spaced grid in seconds for plotting and analysis."""

    if points < 2:
        raise ValueError("points must be at least 2.")
    return np.linspace(0.0, parameters.horizon_seconds, points)


def simulate_temperature(
    parameters: ThermalParameters,
    heating_power_w: float,
    time_points_seconds: Sequence[float] | None = None,
) -> SimulationResult:
    """Integrate the thermal model for a constant step heating power."""

    power = validate_power(heating_power_w)
    time_grid = (
        make_time_grid(parameters)
        if time_points_seconds is None
        else np.asarray(time_points_seconds, dtype=float)
    )
    if time_grid.ndim != 1 or len(time_grid) < 2 or not np.all(np.isfinite(time_grid)):
        raise ValueError("time_points_seconds must be a finite one-dimensional grid.")
    if not np.isclose(time_grid[0], 0.0) or not np.all(np.diff(time_grid) > 0):
        raise ValueError("time_points_seconds must start at zero and be strictly increasing.")
    if time_grid[-1] > parameters.horizon_seconds + 1e-9:
        raise ValueError("time_points_seconds cannot exceed the simulation horizon.")

    solution = solve_ivp(
        fun=lambda time_s, state: thermal_rhs(time_s, state, parameters, power),
        t_span=(float(time_grid[0]), float(time_grid[-1])),
        y0=[parameters.initial_temperature_c],
        t_eval=time_grid,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(f"Thermal ODE solver failed: {solution.message}")
    temperatures = np.asarray(solution.y[0], dtype=float)
    if not np.all(np.isfinite(temperatures)):
        raise RuntimeError("Thermal ODE solver returned non-finite temperatures.")
    return SimulationResult(
        time_seconds=np.asarray(solution.t, dtype=float),
        temperature_c=temperatures,
        heating_power_w=power,
        success=bool(solution.success),
        message=str(solution.message),
    )


def time_to_target_minutes(
    result: SimulationResult,
    target_temperature_c: float,
) -> float:
    """Return the first target-crossing time, or NaN when the target is not reached."""

    target = float(target_temperature_c)
    temperatures = result.temperature_c
    if temperatures[0] >= target:
        return 0.0
    crossing_indices = np.flatnonzero(temperatures >= target)
    if len(crossing_indices) == 0:
        return float("nan")
    index = int(crossing_indices[0])
    if index == 0:
        return 0.0
    t0, t1 = result.time_seconds[index - 1 : index + 1]
    y0, y1 = temperatures[index - 1 : index + 1]
    fraction = (target - y0) / (y1 - y0) if y1 != y0 else 0.0
    return float((t0 + fraction * (t1 - t0)) / 60.0)
