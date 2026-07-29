"""Basic numerical smoke tests for the illustrative thermal workflow."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import unittest

import numpy as np

from src.analysis import run_workflow
from src.model import ThermalParameters
from src.optimization import find_minimum_power
from src.solver import simulate_temperature, time_to_target_minutes


class ThermalWorkflowSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.parameters = ThermalParameters()

    def test_no_power_at_ambient_stays_stable(self) -> None:
        parameters = replace(self.parameters, initial_temperature_c=self.parameters.ambient_temperature_c)
        result = simulate_temperature(parameters, heating_power_w=0.0)
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.temperature_c, parameters.ambient_temperature_c, atol=1e-8)

    def test_solver_matches_first_order_analytical_solution(self) -> None:
        power = 250.0
        result = simulate_temperature(self.parameters, power)
        elapsed = result.time_seconds
        k = self.parameters.heat_loss_w_per_c
        c = self.parameters.heat_capacity_j_per_c
        expected = self.parameters.ambient_temperature_c + (
            self.parameters.initial_temperature_c
            - self.parameters.ambient_temperature_c
            - power / k
        ) * np.exp(-k * elapsed / c) + power / k
        np.testing.assert_allclose(result.temperature_c, expected, atol=1e-5)

    def test_more_power_increases_final_temperature(self) -> None:
        low = simulate_temperature(self.parameters, 100.0)
        high = simulate_temperature(self.parameters, 600.0)
        self.assertGreater(high.temperature_c[-1], low.temperature_c[-1])

    def test_more_heat_loss_decreases_final_temperature(self) -> None:
        low_loss = replace(self.parameters, heat_loss_w_per_c=1.0)
        high_loss = replace(self.parameters, heat_loss_w_per_c=4.0)
        low_result = simulate_temperature(low_loss, 600.0)
        high_result = simulate_temperature(high_loss, 600.0)
        self.assertGreater(low_result.temperature_c[-1], high_result.temperature_c[-1])

    def test_minimum_power_reaches_target_within_bounds(self) -> None:
        result = find_minimum_power(self.parameters)
        power = float(result["recommended_power_w"])
        self.assertTrue(result["success"])
        self.assertGreaterEqual(power, self.parameters.power_bounds[0])
        self.assertLessEqual(power, self.parameters.power_bounds[1])
        self.assertGreaterEqual(
            float(result["final_temperature_c"]),
            self.parameters.target_temperature_c - 1e-6,
        )
        self.assertTrue(math.isclose(power, 309.0, abs_tol=1.0))

    def test_infeasible_target_is_explicit(self) -> None:
        parameters = replace(self.parameters, target_temperature_c=500.0, max_power_w=100.0, power_bounds=(0.0, 100.0))
        with self.assertRaisesRegex(ValueError, "cannot be reached"):
            find_minimum_power(parameters)

    def test_time_to_target_marks_unreachable_power(self) -> None:
        result = simulate_temperature(self.parameters, 100.0)
        self.assertTrue(math.isnan(time_to_target_minutes(result, self.parameters.target_temperature_c)))

    def test_workflow_returns_relative_figure_paths(self) -> None:
        results = run_workflow(self.parameters)
        expected_names = {
            "temperature_response",
            "power_sensitivity",
            "time_to_target",
            "thermal_kpi_summary",
        }
        self.assertEqual(set(results["figures"]), expected_names)
        for figure_path in results["figures"].values():
            self.assertTrue(str(figure_path).startswith("outputs/figures/"))
            self.assertTrue(Path(figure_path).is_file())


if __name__ == "__main__":
    unittest.main()
