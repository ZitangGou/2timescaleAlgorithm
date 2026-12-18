"""Run solver integration tests with RAIL_SOLVER_TESTS=1."""

import csv
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
from test_network import TemporaryCase

from rail_dispatch.__main__ import commands
from rail_dispatch.inputs import generate
from rail_dispatch.study import run, verify


@unittest.skipUnless(
    os.environ.get("RAIL_SOLVER_TESTS") == "1", "enable Gurobi tests explicitly"
)
class Integration(TemporaryCase):
    def setUp(self):
        super().setUp()
        generate(self.path)

    def execute(self, name, *args):
        folder = self.tmp / name
        parsed = commands().parse_args(
            [args[0], str(self.path), "--out", str(folder), *args[1:]]
        )
        results = run(parsed)
        verify(folder)
        return results

    def test_timing_and_cost(self):
        values = self.execute("base", "run", "--horizon", "4")["coupled"]
        self.assertEqual(values["steps"], 180)
        self.assertGreater(values["stages"].get("nonlinear", 0), 0)
        self.assertGreater(values["regenerative_mwh"], 0)
        self.assertLess(values["max_balance_residual_mw"], 1e-8)
        self.assertEqual(values["soc_violation_steps"], 0)
        with (self.tmp / "base" / "stations.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (self.path / "signals.csv").open() as f:
            tariff = [float(row["price"]) for row in csv.DictReader(f)]
        cost = sum(
            max(0, float(row["grid_mw"])) * tariff[int(row["second"])] / 3.6
            for row in rows
        )
        change = sum(50 - float(row["soc_pct"]) for row in rows[-3:]) * 5
        self.assertAlmostEqual(values["purchase_cost"], cost)
        self.assertAlmostEqual(values["equivalent_cost"], cost + tariff[-1] * change)
        with self.assertRaises(FileExistsError):
            self.execute("base", "run")
        verify(self.tmp / "base")
        self.execute(
            "reuse",
            "run",
            "--steps",
            "4",
            "--horizon",
            "4",
            "--soc-nodes",
            str(self.tmp / "base" / "continuous_soc_nodes.csv"),
            "--interpolation",
            "quadratic",
        )
        np.testing.assert_allclose(
            np.loadtxt(
                self.tmp / "base" / "continuous_soc_nodes.csv",
                delimiter=",",
                skiprows=1,
            ),
            np.loadtxt(
                self.tmp / "reuse" / "supplied_soc_nodes.csv", delimiter=",", skiprows=1
            ),
        )

    def test_comparisons(self):
        comparison = self.execute("all", "compare", "--horizon", "3", "--steps", "4")
        self.assertEqual(set(comparison), {"coupled", "binary", "station"})
        self.assertLess(comparison["binary"]["peak_overlap_kw"], 1e-4)
        ablation = self.execute(
            "tracking", "ablation", "--horizon", "3", "--steps", "4"
        )
        self.assertEqual(len(ablation), 4)
        self.assertEqual(
            [p.name for p in (self.tmp / "tracking").glob("*_soc_nodes.csv")],
            ["binary_soc_nodes.csv"],
        )
        for key in ablation:
            settings = json.loads(
                (self.tmp / "tracking" / key / "settings.json").read_text()
            )
            self.assertEqual(settings["policy"]["bound"], 200)
            self.assertEqual(settings["policy"]["tracking"], int(key.endswith("_on")))

    def test_fallback(self):
        # Advance only the controller clock, leaving the actual solver ample time.
        with patch(
            "rail_dispatch.controller.perf_counter", side_effect=[0.0, 0.1, 0.2, 0.85]
        ):
            values = self.execute("fallback", "run", "--steps", "1", "--horizon", "3")[
                "coupled"
            ]
        self.assertEqual(values["fallback_reasons"], {"after_linear": 1})
        self.assertLess(values["max_balance_residual_mw"], 1e-8)

    def test_incomplete_run(self):
        with self.assertRaises(ValueError):
            self.execute("bad", "run", "--interval", "61")
        with self.assertRaisesRegex(ValueError, "did not complete"):
            verify(self.tmp / "bad")

    def test_projection(self):
        from rail_dispatch.controller import project
        from rail_dispatch.models import Action

        a = Action(
            np.array([1.0, 2.0]), np.array([0.5, 3.0]), np.array([]), np.zeros(2)
        )
        direct = project(a, np.full(2, 50.0), 500)
        np.testing.assert_allclose(direct.net, a.net)
        np.testing.assert_array_equal(direct.charge * direct.discharge, 0)
        limited = project(a, np.array([100.0, 0.0]), 500)
        np.testing.assert_allclose(limited.net, 0)
