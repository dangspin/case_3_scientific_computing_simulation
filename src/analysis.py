"""Public workflow for the scientific computing simulation demo."""

from __future__ import annotations

from pathlib import Path

from .model import ThermalParameters
from .optimization import find_minimum_power
from .parameter_sweep import run_parameter_sweep
from .solver import SimulationResult, simulate_temperature
from .visualization import build_all_figures


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


def _solution_payload(result: SimulationResult) -> dict[str, object]:
    return {
        "time_minutes": result.time_seconds / 60.0,
        "temperature_c": result.temperature_c,
        "success": result.success,
    }


def _build_findings(
    baseline: SimulationResult,
    optimization_result: dict[str, float | bool],
    sweep,
    parameters: ThermalParameters,
) -> list[str]:
    findings = [
        (
            f"A constant heating power of {float(optimization_result['recommended_power_w']):.0f} W "
            f"reaches {parameters.target_temperature_c:.0f}°C within {parameters.horizon_minutes:.0f} minutes "
            "under this illustrative model."
        ),
        (
            f"The {parameters.baseline_power_w:.0f} W baseline reaches "
            f"{baseline.temperature_c[-1]:.1f}°C after {parameters.horizon_minutes:.0f} minutes "
            "under this illustrative model."
        ),
    ]
    lowest_loss = sweep[sweep["heat_loss_w_per_c"] == min(parameters.sweep_heat_loss_coefficients)]
    highest_loss = sweep[sweep["heat_loss_w_per_c"] == max(parameters.sweep_heat_loss_coefficients)]
    max_power = max(parameters.sweep_powers_w)
    low_final = float(lowest_loss.loc[lowest_loss["heating_power_w"] == max_power, "final_temperature_c"].iloc[0])
    high_final = float(highest_loss.loc[highest_loss["heating_power_w"] == max_power, "final_temperature_c"].iloc[0])
    findings.append(
        f"At {max_power:.0f} W, final temperature changes from {low_final:.1f}°C to {high_final:.1f}°C "
        f"as heat loss increases from {min(parameters.sweep_heat_loss_coefficients):g} to "
        f"{max(parameters.sweep_heat_loss_coefficients):g} W/°C under this illustrative model."
    )
    return findings[:3]


def run_workflow(parameters: ThermalParameters | None = None) -> dict[str, object]:
    """Run the model, solver, sweep, optimization, findings, and figure export."""

    parameters = parameters or ThermalParameters()
    baseline = simulate_temperature(parameters, parameters.baseline_power_w)
    optimization_result = find_minimum_power(parameters)
    optimized = simulate_temperature(parameters, float(optimization_result["recommended_power_w"]))
    sweep = run_parameter_sweep(parameters)
    figures = build_all_figures(
        baseline=baseline,
        optimized=optimized,
        sweep=sweep,
        parameters=parameters,
        optimization_result=optimization_result,
        output_dir=DEFAULT_FIGURES_DIR,
    )
    relative_figures = {
        name: str(Path(path).relative_to(PROJECT_ROOT))
        for name, path in figures.items()
    }
    return {
        "baseline_solution": _solution_payload(baseline),
        "parameter_sweep": sweep,
        "optimization_result": optimization_result,
        "figures": relative_figures,
        "findings": _build_findings(baseline, optimization_result, sweep, parameters),
    }
