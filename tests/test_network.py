"""Generator, electrical checks, interpolation and file handling without an optimizer."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rail_dispatch.inputs import Train, generate, load
from rail_dispatch.network import RS, E, network, power_flow
from rail_dispatch.planning import aggregate, interpolate
from rail_dispatch.study import _read_nodes, _save_table, inventory, verify


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        keep = os.environ.get("RAIL_TEST_ARTIFACTS")
        if keep:
            self.tmp = Path(tempfile.mkdtemp(dir=keep))
        else:
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            self.tmp = Path(folder.name)
        self.path = self.tmp / "case"


class Inputs(TemporaryCase):
    def test_perturb_forecasts_only(self):
        other = self.tmp / "other"
        generate(self.path, seconds=600)
        generate(other, seconds=600, ar1=True, jitter=15)
        base, changed = load(self.path), load(other)
        np.testing.assert_array_equal(base.price, changed.price)
        np.testing.assert_array_equal(base.pv, changed.pv)
        self.assertEqual(base.trains, changed.trains)
        self.assertNotEqual(base.timetable, changed.timetable)
        self.assertFalse(np.array_equal(base.forecast, changed.forecast))

    def test_reproducible(self):
        generate(self.path, ar1=True)
        other = self.tmp / "other"
        generate(other, ar1=True)
        self.assertEqual(inventory(self.path), inventory(other))
        with self.assertRaises(FileExistsError):
            generate(other)

    def test_invalid_price(self):
        generate(self.path)
        f = self.path / "signals.csv"
        f.write_text(f.read_text().replace("0,0.25,", "0,-1,", 1))
        with self.assertRaises(ValueError):
            load(self.path)

    def test_hash_check(self):
        (self.tmp / "status.json").write_text('{"state":"complete"}')
        (self.tmp / "manifest.json").write_text(json.dumps(inventory(self.tmp)))
        self.assertEqual(verify(self.tmp), 1)
        (self.tmp / "status.json").write_text("{}")
        with self.assertRaises(ValueError):
            verify(self.tmp)

    def test_nodes(self):
        generate(self.path)
        case = load(self.path)
        nodes = np.array(
            [
                [50.0, 50.0, 50.0],
                [55.0, 42.0, 60.0],
                [55.0, 43.0, 52.0],
                [50.0, 50.0, 50.0],
            ]
        )
        out = self.tmp / "nodes.csv"
        _save_table(out, nodes, 60)
        np.testing.assert_array_equal(_read_nodes(out, case, 60), nodes)
        with self.assertRaises(ValueError):
            _read_nodes(out, case, 30)
        for mode in ("linear", "hold", "quadratic"):
            ref = interpolate(nodes, 60, mode)
            np.testing.assert_allclose(ref[::60], nodes)
        np.testing.assert_allclose(
            interpolate(nodes, 60)[30], (nodes[0] + nodes[1]) / 2
        )
        np.testing.assert_array_equal(interpolate(nodes, 60, "hold")[59], nodes[0])

    def test_aggregation(self):
        generate(self.path)
        case = load(self.path)
        forecast = aggregate(case, 60)
        np.testing.assert_allclose(forecast.pv.sum(axis=0) * 60, case.pv.sum(axis=0))
        self.assertEqual(forecast.load.shape, (3, 3))
        with self.assertRaises(ValueError):
            aggregate(case, 61)
        # This switch only affects preallocation, never the online frame.
        legacy = aggregate(case, 60, dwell="legacy")
        self.assertLess(legacy.load[0].sum(), forecast.load[0].sum())
        self.assertAlmostEqual(case.frame(0).stopped.sum(), 0.8)


class Network(unittest.TestCase):
    stations = np.array([0.0, 1.2, 2.4])

    def test_parallel_tracks(self):
        f = network(self.stations, [])
        self.assertAlmostEqual(f.y[0, 1], 2 / (0.05 * 1.2))
        np.testing.assert_allclose(f.y.sum(axis=1), 0, atol=1e-10)
        v, p, _ = power_flow(f)
        np.testing.assert_allclose(v, E)
        np.testing.assert_allclose(p, 0)

    def test_stopped_trains_are_loads(self):
        f = network(self.stations, [Train(4, 1, 0.0, 0.4), Train(5, -1, 0.0, 0.4)])
        self.assertEqual(f.nodes, 3)
        for split in [False, True]:
            _, p, _ = power_flow(f, preliminary=split)
            self.assertGreater(p.sum(), 0.8)
            self.assertTrue(np.all(p > 0))

    def test_energy_balance_and_coupling(self):
        f = network(self.stations, [Train(4, 1, 0.8, 4.0), Train(5, -1, 1.6, -2.0)])
        np.testing.assert_allclose(f.y, f.y.T)
        v, grid, error = power_flow(f)
        losses = -v @ f.y @ v + np.sum((E - v[:3]) ** 2) / RS
        self.assertAlmostEqual(grid.sum(), f.power.sum() + losses, places=6)
        self.assertLess(error, 1e-8)
        _, other, _ = power_flow(f, injection=np.array([0.0, 0.0, 1.0]))
        self.assertGreater(grid[0], other[0])

    def test_dissipation_avoids_regeneration(self):
        f = network(self.stations, [Train(4, -1, 0.6, -4.0)])
        self.assertLess(power_flow(f)[1].min(), 0)
        np.testing.assert_allclose(power_flow(f, dissipation=[4.0])[1], 0, atol=1e-8)

    def test_collision(self):
        with self.assertRaises(ValueError):
            network(self.stations, [Train(4, -1, 0.6, -3.0), Train(5, -1, 0.6, 3.0)])
