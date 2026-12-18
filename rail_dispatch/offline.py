"""Optional full-horizon nonlinear OPF reference with a cyclic battery constraint."""

import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from .controller import Decision
from .models import Action
from .network import E_TRAIN, ETA, RATING, RS, V_MIN, V_TRAIN_MAX, E
from .report import json_file


def _warm_start(source, digests, case, capacity):
    """Require a complete trajectory for the same network, inputs and batteries."""
    if source is None:
        return {}, {}
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    if settings["inputs"] != digests or settings["capacity_kwh"] != capacity:
        raise ValueError("Warm start input hashes or capacity do not match")
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if summary["steps"] != case.seconds:
        raise ValueError("Use an online run spanning the entire case for a warm start")
    with (source / "stations.csv").open(encoding="utf-8") as f:
        stations = {
            (int(row["second"]), int(row["station"]) - 1): row
            for row in csv.DictReader(f)
        }
    with (source / "moving_trains.csv").open(encoding="utf-8") as f:
        trains = {
            (int(row["second"]), int(row["train"])): row for row in csv.DictReader(f)
        }
    if len(stations) != case.n * case.seconds:
        raise ValueError("Incomplete station trajectory")
    return stations, trains


def solve(case, capacity, folder, digests, *, warm=None, iterations=900):
    """Build one continuous NLP over all seconds. Return executed controls for replay."""
    import pyomo.environ as pe

    exe = shutil.which("ipopt") or str(Path(sys.executable).with_name("ipopt"))
    if not Path(exe).is_file():
        raise RuntimeError("Install the IPOPT executable and put it on PATH")
    stations, trains = _warm_start(warm, digests, case, capacity)
    frames = [case.frame(t) for t in range(case.seconds)]
    times = range(case.seconds)
    n = case.n
    m = pe.ConcreteModel()
    m.station = pe.RangeSet(0, n - 1)
    m.time = pe.RangeSet(0, case.seconds - 1)
    m.moving = pe.Set(
        dimen=2,
        initialize=((t, i) for t, f in enumerate(frames) for i in range(n, f.nodes)),
    )
    m.node = pe.Set(
        dimen=2,
        initialize=((t, i) for t, f in enumerate(frames) for i in range(f.nodes)),
    )

    def station_var(bounds, init=0.0):
        return pe.Var(m.time, m.station, bounds=bounds, initialize=init)

    m.v = pe.Var(
        m.node,
        bounds=lambda m, t, i: (V_MIN, E if i < n else V_TRAIN_MAX),
        initialize=E_TRAIN,
    )
    m.soc = station_var((0, 100), 50)
    m.pb = station_var((-10, 10))
    m.ch = station_var((0, RATING))
    m.dis = station_var((0, RATING))
    m.pg = station_var((-10, 10))
    m.pin = station_var((0, 30))
    m.brake = pe.Var(
        m.moving,
        bounds=lambda m, t, i: (0, min(5, max(0, -frames[t].power[i - n]))),
        initialize=0,
    )
    m.eq = pe.ConstraintList()
    soc = np.full(n, 50.0)
    for t, f in enumerate(frames):
        for i in range(f.nodes):
            k = t, i
            vi = m.v[k]
            flow = sum(f.y[i, j] * vi * m.v[t, j] for j in np.flatnonzero(f.y[i]))
            if i < n:
                if stations:
                    row = stations[k]
                    net = float(row["battery_net_mw"])
                    ch = min(RATING, max(0, net * ETA))
                    dis = min(RATING, max(0, -net / ETA))
                    soc[i] = np.clip(
                        soc[i] + 100 * (ch - dis) / (3.6 * capacity), 0, 100
                    )
                    m.ch[k].value, m.dis[k].value = ch, dis
                    m.pb[k].value = ch / ETA - dis * ETA
                    m.pg[k].value = case.pv[k] - m.pb[k].value
                    vi.value = np.clip(float(row["voltage_kv"]), V_MIN, E)
                    m.pin[k].value = min(30, E * (E - vi.value) / RS)
                    m.soc[k].value = soc[i]
                prev = m.soc[t - 1, i] if t else 50
                m.eq.add(m.pb[k] == m.ch[k] / ETA - ETA * m.dis[k])
                m.eq.add(
                    1e4
                    * (m.soc[k] - prev - 100 * (m.ch[k] - m.dis[k]) / (3.6 * capacity))
                    == 0
                )
                if t == case.seconds - 1:
                    m.eq.add(m.soc[k] == 50)
                m.eq.add(100 * (case.pv[k] - m.pb[k] - m.pg[k]) == 0)
                m.eq.add(1e4 * (m.pb[k] + m.pg[k]) >= 1e4 * min(0, case.pv[k]))
                m.eq.add(1e4 * (RS * m.pin[k] - E * (E - vi)) == 0)
                m.eq.add(flow + (E - vi) * vi / RS + m.pg[k] - f.stopped[i] == 0)
            else:
                if stations:
                    row = trains[t, f.trains[i - n]]
                    vi.value = np.clip(float(row["voltage_kv"]), V_MIN, V_TRAIN_MAX)
                    m.brake[k].value = np.clip(
                        float(row["dissipation_mw"]), 0, m.brake[k].ub
                    )
                m.eq.add(flow == f.power[i - n] + m.brake[k])
    m.obj = pe.Objective(
        expr=pe.quicksum(
            50 * case.price[t] * m.pin[t, i] + 20 * (m.ch[t, i] + m.dis[t, i])
            for t in times
            for i in range(n)
        )
        + 300 * pe.quicksum(m.brake.values())
    )
    optimizer = pe.SolverFactory("ipopt", executable=exe)
    optimizer.options["max_iter"] = iterations
    optimizer.options["bound_relax_factor"] = 0
    result = optimizer.solve(
        m, logfile=str((folder / "ipopt.log").resolve()), load_solutions=False
    )
    status = str(result.solver.termination_condition)
    info = {
        "termination": status,
        "max_iterations": iterations,
        "variables": m.nvariables(),
        "constraints": m.nconstraints(),
        "seconds": case.seconds,
    }
    json_file(folder / "solver.json", info)
    if not pe.check_optimal_termination(result) or not result.solution:
        raise RuntimeError(
            f"IPOPT terminated with {status}. See solver.json and ipopt.log."
        )
    m.solutions.load_from(result)
    for t, f in enumerate(frames):

        def series(x, t=t):
            return np.array([pe.value(x[t, i]) for i in range(n)])

        brake = np.array([pe.value(m.brake[t, i]) for i in range(n, f.nodes)])
        a = Action(series(m.ch), series(m.dis), brake, np.zeros(n))
        yield f, Decision(a, "offline", "", None), series(m.soc)
