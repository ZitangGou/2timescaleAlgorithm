"""One-second receding-horizon controller and timing of the two solver phases."""

from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
import numpy as np

from .models import Action, coupled, station
from .network import ETA, RATING


@dataclass
class Decision:
    action: Action
    stage: str
    reason: str
    elapsed: float | None
    linear_status: int | None = None
    nonlinear_status: int | None = None
    linear_build: float | None = None
    linear_solve: float | None = None
    nonlinear_build: float | None = None
    nonlinear_solve: float | None = None


def _run(m, seconds):
    m.Params.TimeLimit = seconds
    m.Params.MIPGap = 0.1
    m.Params.Threads = 1
    m.optimize()
    # Reject unfinished iterates with large constraint violations.
    return m.SolCount > 0 and m.ConstrVio <= 1e-5 and m.BoundVio <= 1e-5


def project(action, initial, capacity):
    """Apply a single direction to a nonlinear BESS command before SOC feedback."""
    net = action.net
    headroom = np.maximum(0, 100 - initial) * (3.6 * capacity / 100)
    stored = np.maximum(0, initial) * (3.6 * capacity / 100)
    ch = np.minimum(np.clip(net * ETA, 0, RATING), headroom)
    dis = np.minimum(np.clip(-net / ETA, 0, RATING), stored)
    return Action(ch, dis, action.brake, action.curtail)


def decide(env, frames, pv, price, initial, reference, cfg):
    """Use the first second of a plan. The reference slice includes the current time."""
    begin = perf_counter()
    if cfg.scheme == "station":
        with gp.Model("station", env=env) as m:
            # The station benchmark indexes the reference at the start of the interval.
            controls = station(m, frames, pv, price, initial, reference[:-1], cfg)
            if not _run(m, cfg.budget):
                raise RuntimeError(
                    f"No usable station-level solution (status {m.Status})"
                )
            return Decision(
                controls.first(frames[0]), "station", "", perf_counter() - begin
            )

    args = frames, pv, price, initial, reference[1:], cfg
    with gp.Model("linear", env=env) as m:
        controls = coupled(m, *args, linear=True)
        m.update()
        built = perf_counter()
        if not _run(m, cfg.budget):
            raise RuntimeError(f"No usable linear candidate (status {m.Status})")
        solved = perf_counter()
        action = controls.first(frames[0])
        starts = {
            v.VarName: v.X
            for v in m.getVars()
            if v.VarName.endswith("_H0")
            and v.VarName.startswith(("Volt_", "P_Battery_", "P_brake_", "P_to_Grid_"))
        }
        result = Decision(
            action,
            "linear",
            "after_linear",
            solved - begin,
            linear_status=m.Status,
            linear_build=built - begin,
            linear_solve=solved - built,
        )
    result.elapsed = perf_counter() - begin
    if result.elapsed > 0.8 * cfg.budget:
        return result

    with gp.Model("nonlinear", env=env) as m:
        m.Params.NonConvex = 2
        controls = coupled(m, *args, linear=False)
        m.update()
        for v in m.getVars():
            if v.VarName in starts:
                v.Start = starts[v.VarName]
        ready = perf_counter()
        result.elapsed = ready - begin
        result.nonlinear_build = ready - solved
        left = cfg.budget - result.elapsed
        if left < 0.2:
            result.reason = "after_construction"
            return result
        ok = _run(m, left)
        stop = perf_counter()
        result.elapsed = stop - begin
        result.nonlinear_solve = stop - ready
        result.nonlinear_status = m.Status
        if not ok:
            result.reason = "no_usable_nonlinear_solution"
            return result
        result.action = controls.first(frames[0])
        if cfg.one_way:
            result.action = project(result.action, initial, cfg.capacity)
        result.stage = "nonlinear"
        result.reason = ""
        return result


def dispatch(env, case, reference, cfg, steps):
    """Advance SOC with the executed powers. Reuse overlapping topology slices."""
    soc = np.full(case.n, 50.0)
    frames = []
    for t in range(steps):
        end = min(case.seconds, t + cfg.horizon)
        frames = frames[1:]
        while len(frames) < end - t:
            frames.append(case.frame(t + len(frames)))
        try:
            decision = decide(
                env,
                frames,
                case.pv[t:end],
                case.price[t:end],
                soc,
                reference[t : end + 1],
                cfg,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"At second {t}, {exc}") from exc
        a = decision.action
        soc = soc + 100 * (a.charge - a.discharge) / (3.6 * cfg.capacity)
        yield frames[0], decision, soc
