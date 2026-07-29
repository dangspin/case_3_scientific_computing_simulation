"""Minimum-power search for reaching the illustrative temperature target."""

from __future__ import annotations

from scipy.optimize import brentq

from .model import ThermalParameters
from .solver import simulate_temperature


def find_minimum_power(parameters: ThermalParameters) -> dict[str, float | bool]:
    """Find the lowest constant power that reaches the target at the horizon."""

    lower_power, upper_power = parameters.power_bounds

    def target_error(power_w: float) -> float:
        result = simulate_temperature(parameters, power_w)
        return float(result.temperature_c[-1] - parameters.target_temperature_c)

    lower_error = target_error(lower_power)
    upper_error = target_error(upper_power)
    if lower_error >= 0:
        recommended_power = float(lower_power)
    elif upper_error < 0:
        raise ValueError(
            f"Target temperature cannot be reached within the configured power bounds "
            f"({lower_power:.0f}–{upper_power:.0f} W)."
        )
    else:
        recommended_power = float(
            brentq(target_error, lower_power, upper_power, xtol=1e-8, rtol=1e-10)
        )

    final_result = simulate_temperature(parameters, recommended_power)
    return {
        "recommended_power_w": recommended_power,
        "final_temperature_c": float(final_result.temperature_c[-1]),
        "target_temperature_c": float(parameters.target_temperature_c),
        "success": bool(final_result.success),
    }
