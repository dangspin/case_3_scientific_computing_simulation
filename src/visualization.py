"""Four static, client-facing thermal simulation figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from .model import ThermalParameters
from .solver import SimulationResult


NAVY = "#102A43"
BLUE = "#2F80ED"
TEAL = "#17BEBB"
CORAL = "#F26B5B"
GOLD = "#F4B942"
LIGHT = "#F5F8FC"
GRID = "#D9E2EC"
TEXT = "#243B53"


def _temperature_axis(value: float, _position: int) -> str:
    return f"{value:.0f}°C"


def _format_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(_temperature_axis))
    ax.title.set_color(NAVY)


def _save(fig: plt.Figure, output_dir: Path, filename: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor=LIGHT)
    plt.close(fig)
    return str(path)


def plot_temperature_response(
    baseline: SimulationResult,
    optimized: SimulationResult,
    parameters: ThermalParameters,
    output_dir: Path,
) -> str:
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=LIGHT)
    ax.plot(
        baseline.time_seconds / 60.0,
        baseline.temperature_c,
        color=BLUE,
        linewidth=2.8,
        label=f"Baseline: {baseline.heating_power_w:.0f} W",
    )
    ax.plot(
        optimized.time_seconds / 60.0,
        optimized.temperature_c,
        color=CORAL,
        linewidth=2.8,
        linestyle="--",
        label=f"Optimized: {optimized.heating_power_w:.0f} W",
    )
    ax.axhline(parameters.ambient_temperature_c, color=TEAL, linewidth=1.8, linestyle=":", label="Ambient")
    ax.axhline(parameters.target_temperature_c, color=GOLD, linewidth=1.8, linestyle="-.", label="Target")
    ax.set_title("Temperature Response", loc="left", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Time (minutes)", color=TEXT)
    ax.set_ylabel("Temperature", color=TEXT)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    _format_axes(ax)
    return _save(fig, output_dir, "temperature_response.png")


def plot_power_sensitivity(
    sweep: pd.DataFrame,
    parameters: ThermalParameters,
    output_dir: Path,
) -> str:
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=LIGHT)
    for heat_loss, group in sweep.groupby("heat_loss_w_per_c"):
        group = group.sort_values("heating_power_w")
        ax.plot(
            group["heating_power_w"],
            group["final_temperature_c"],
            marker="o",
            linewidth=2.2,
            label=f"Heat loss k = {heat_loss:g} W/°C",
        )
    ax.axhline(parameters.target_temperature_c, color=CORAL, linewidth=1.8, linestyle="--", label="Target")
    ax.set_title("Power Sensitivity", loc="left", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Constant heating power (W)", color=TEXT)
    ax.set_ylabel("Final temperature", color=TEXT)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    _format_axes(ax)
    return _save(fig, output_dir, "power_sensitivity.png")


def plot_time_to_target(
    sweep: pd.DataFrame,
    parameters: ThermalParameters,
    output_dir: Path,
) -> str:
    baseline_rows = sweep[np.isclose(sweep["heat_loss_w_per_c"], parameters.heat_loss_w_per_c)].copy()
    baseline_rows = baseline_rows.sort_values("heating_power_w")
    heights = baseline_rows["time_to_target_minutes"].fillna(0.0)
    colors = [TEAL if reaches else "#B8C4CE" for reaches in baseline_rows["reaches_target"]]
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=LIGHT)
    bars = ax.bar(baseline_rows["heating_power_w"].astype(str), heights, color=colors, width=0.72)
    for bar, reaches in zip(bars, baseline_rows["reaches_target"]):
        label = f"{bar.get_height():.1f} min" if reaches else "Not reached"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(bar.get_height(), 1.0) + 0.8,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
            color=TEXT,
        )
    ax.axhline(parameters.horizon_minutes, color=CORAL, linewidth=1.8, linestyle="--", label="30-minute horizon")
    ax.set_title("Time to Target", loc="left", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("Constant heating power (W)", color=TEXT)
    ax.set_ylabel("Minutes to reach 60°C", color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    _format_axes(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:.0f}"))
    return _save(fig, output_dir, "time_to_target.png")


def plot_thermal_kpi_summary(
    parameters: ThermalParameters,
    optimization_result: dict[str, float | bool],
    output_dir: Path,
) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(10, 5), facecolor=LIGHT)
    cards = [
        ("TARGET TEMPERATURE", f"{parameters.target_temperature_c:.0f}°C", BLUE),
        ("RECOMMENDED POWER", f"{float(optimization_result['recommended_power_w']):.0f} W", CORAL),
        ("FINAL TEMPERATURE", f"{float(optimization_result['final_temperature_c']):.1f}°C", TEAL),
        ("SIMULATION HORIZON", f"{parameters.horizon_minutes:.0f} min", GOLD),
    ]
    for axis, (label, value, color) in zip(axes.flat, cards):
        axis.set_facecolor("white")
        axis.axis("off")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(color)
            spine.set_linewidth(3)
        axis.text(0.08, 0.68, label, transform=axis.transAxes, fontsize=12, fontweight="bold", color=TEXT)
        axis.text(0.08, 0.30, value, transform=axis.transAxes, fontsize=28, fontweight="bold", color=NAVY)
    fig.suptitle("Thermal KPI Summary", x=0.08, ha="left", fontsize=16, fontweight="bold", color=NAVY)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=2.0)
    return _save(fig, output_dir, "thermal_kpi_summary.png")


def build_all_figures(
    baseline: SimulationResult,
    optimized: SimulationResult,
    sweep: pd.DataFrame,
    parameters: ThermalParameters,
    optimization_result: dict[str, float | bool],
    output_dir: Path | str,
) -> dict[str, str]:
    """Export the four required PNG files."""

    output_dir = Path(output_dir)
    return {
        "temperature_response": plot_temperature_response(baseline, optimized, parameters, output_dir),
        "power_sensitivity": plot_power_sensitivity(sweep, parameters, output_dir),
        "time_to_target": plot_time_to_target(sweep, parameters, output_dir),
        "thermal_kpi_summary": plot_thermal_kpi_summary(parameters, optimization_result, output_dir),
    }
