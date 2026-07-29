"""Parameter sweeps for the illustrative thermal model."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .model import ThermalParameters
from .solver import simulate_temperature, time_to_target_minutes


def run_parameter_sweep(parameters: ThermalParameters) -> pd.DataFrame:
    """Evaluate final temperature and target time across configured ranges."""

    rows: list[dict[str, float | bool]] = []
    for heat_loss in parameters.sweep_heat_loss_coefficients:
        local_parameters = replace(parameters, heat_loss_w_per_c=float(heat_loss))
        for power in parameters.sweep_powers_w:
            result = simulate_temperature(local_parameters, float(power))
            time_to_target = time_to_target_minutes(result, parameters.target_temperature_c)
            rows.append(
                {
                    "heating_power_w": float(power),
                    "heat_loss_w_per_c": float(heat_loss),
                    "final_temperature_c": float(result.temperature_c[-1]),
                    "time_to_target_minutes": time_to_target,
                    "reaches_target": bool(np.isfinite(time_to_target)),
                }
            )
    return pd.DataFrame(rows)
