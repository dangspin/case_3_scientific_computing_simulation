# Engineering Simulation with Python

An end-to-end scientific computing workflow that turns a simple thermal model into simulation results, sensitivity insights, and a minimum-power recommendation.

This is a compact portfolio demonstration using synthetic, illustrative parameters. It does not represent a real device, industrial design, safety analysis, or production control system.

## Engineering Problem

Many engineering problems require numerical simulation to understand system behavior and evaluate parameter choices.

This example asks:

> What is the minimum constant heating power needed for a thermal system to reach 60°C within 30 minutes?

## Mathematical Model

The model uses a first-order thermal response with heat loss:

```text
C · dT/dt = P - k · (T - T_ambient)
```

Where:

- `T` is system temperature in °C;
- `P` is constant heating power in W;
- `k` is heat-loss coefficient in W/°C;
- `C` is heat capacity in J/°C.

Time is calculated internally in seconds and displayed in minutes in the charts.

## Numerical Workflow

```mermaid
flowchart LR
    A[Mathematical Model] --> B[scipy.solve_ivp]
    B --> C[Parameter Sweep]
    C --> D[Minimum-Power Search]
    D --> E[Simulation Results]
    E --> F[Engineering Insights]
```

The optimization problem is:

```text
Find the minimum P >= 0 such that T(30 minutes) >= 60°C.
```

`scipy.optimize.brentq` searches the configured power range from 0 W to 2,000 W. If the target is infeasible within that range, the workflow raises a clear error.

## Simulation Views

![Temperature response](outputs/figures/temperature_response.png)

![Power sensitivity](outputs/figures/power_sensitivity.png)

![Time to target](outputs/figures/time_to_target.png)

![Thermal KPI summary](outputs/figures/thermal_kpi_summary.png)

## Illustrative Parameters

```python
initial_temperature_c = 20.0
ambient_temperature_c = 20.0
target_temperature_c = 60.0
heat_capacity_j_per_c = 12_000.0
heat_loss_w_per_c = 2.0
horizon_minutes = 30.0
baseline_power_w = 250.0
max_power_w = 2_000.0
```

Parameter sweep ranges:

```python
sweep_powers_w = [0, 100, 200, 300, 400, 500, 600]
sweep_heat_loss_coefficients = [1.0, 2.0, 3.0, 4.0]
```

These values are intentionally illustrative and should not be used for real equipment decisions.

## One-Run Workflow

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open `notebooks/engineering_simulation.ipynb` and choose **Run All**.

The reusable Python entry point is:

```python
from src.analysis import run_workflow

results = run_workflow()
```

The returned dictionary contains the baseline solver output, parameter-sweep DataFrame, optimization result, four figure paths, and up to three findings generated from the calculated results.

## Project Structure

```text
case_3_scientific_computing_simulation/
├── notebooks/
│   └── engineering_simulation.ipynb
├── src/
│   ├── model.py              # ODE model and ThermalParameters
│   ├── solver.py             # scipy.solve_ivp wrapper
│   ├── parameter_sweep.py    # Power and heat-loss analysis
│   ├── optimization.py       # Minimum-power search
│   ├── visualization.py      # Four static PNG figures
│   └── analysis.py           # Public run_workflow() entry point
├── outputs/figures/
├── portfolio/
│   └── cover.png
├── tests/
│   └── test_smoke.py
├── README.md
└── requirements.txt
```

## Suitable Client Scenarios

This workflow pattern is suitable for clients who need:

- ODE-based engineering simulations;
- parameter sensitivity analysis;
- numerical experiments for design exploration;
- a lightweight optimization step;
- clear plots from a mathematical model;
- a repeatable Python scientific-computing workflow.

The same structure can later be adapted to mechanical response, chemical concentration, or other dynamic systems without adding a dashboard or machine-learning layer.
