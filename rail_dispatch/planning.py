"""Minute-resolution station balances and one-second SOC references."""

from dataclasses import dataclass, replace

import numpy as np

from .network import ETA, RATING, RS, V_MIN, E, power_flow


@dataclass(frozen=True)
class Forecast:
    load: np.ndarray
    pv: np.ndarray
    price: np.ndarray
    interval: int


def aggregate(case, interval, *, dwell="demand"):
    """Precompute station imports without PV, BESS or resistor dissipation."""
    if interval < 1 or case.seconds % interval:
        raise ValueError("Duration must be a multiple of the day-ahead interval")
    if dwell not in {"legacy", "demand"}:
        raise ValueError("Unknown day-ahead dwell convention")
    loads = np.empty_like(case.pv)
    for t in range(case.seconds):
        frame = case.frame(t, forecast=True)
        if dwell == "legacy":
            # Reproduce the signed stop term used in the original load preprocessor.
            # The real-time network and replay always treat a stop as demand.
            frame = replace(frame, stopped=-frame.stopped)
        loads[t] = power_flow(frame, preliminary=True)[1]

    def average(data):
        return data.reshape(-1, interval, *data.shape[1:]).mean(axis=1)

    return Forecast(
        np.round(average(loads), 6),
        average(case.forecast),
        average(case.price),
        interval,
    )


def plan(env, forecast, capacity, *, binary=False):
    """Solve the day-ahead LP or MILP. Each column is a BESS, row zero is initial SOC."""
    import gurobipy as gp

    dt = forecast.interval
    periods, n = forecast.load.shape
    limit = 0.9 * RATING
    with gp.Model("day_ahead", env=env) as m:
        soc, pb, ch, dis, pg, pin, v, mode = ({} for _ in range(8))
        cost = gp.LinExpr()
        throughput = gp.LinExpr()
        for t in range(periods):
            for i in range(n):
                key = t, i
                label = f"N{i + 1}_H{t}"
                soc[key] = m.addVar(ub=100, name="SOC_" + label)
                pb[key] = m.addVar(lb=-10, ub=10, name="P_Battery_" + label)
                ch[key] = m.addVar(ub=limit, name="P_Battery_Charge_" + label)
                # The day-ahead implementation uses negative discharge power.
                dis[key] = m.addVar(
                    lb=-limit, ub=0, name="P_Battery_DisCharge_" + label
                )
                pg[key] = m.addVar(lb=-10, ub=10, name="P_to_Grid_" + label)
                pin[key] = m.addVar(ub=30, name="P_from_Source_" + label)
                v[key] = m.addVar(lb=V_MIN, ub=E, name="Volt_" + label)
                if binary:
                    mode[key] = m.addVar(vtype=gp.GRB.BINARY, name="u_battery_" + label)
                cost.addTerms(forecast.price[t] * dt, pin[key])
                throughput.addTerms(dt, ch[key])
                throughput.addTerms(-dt, dis[key])
            for i in range(n):
                key = t, i
                m.addConstr(pb[key] == ch[key] / ETA + dis[key] * ETA)
                previous = soc[t - 1, i] if t else 50
                m.addConstr(
                    soc[key]
                    == previous + 100 * ((ch[key] + dis[key]) * dt) / (3.6 * capacity)
                )
                if t == periods - 1:
                    m.addConstr(soc[key] == 50)
                if binary:
                    m.addConstr(ch[key] <= limit * mode[key])
                    m.addConstr(dis[key] >= -limit * (1 - mode[key]))
                m.addConstr(-pb[key] - pg[key] + forecast.pv[key] == 0)
                m.addConstr(pb[key] + pg[key] >= min(0, forecast.pv[key]))
                m.addConstr(pin[key] * RS == E * (E - v[key]))
                m.addConstr(pin[key] + pg[key] == forecast.load[key])
        m.setObjective(20 * cost if binary else 20 * cost + 7 * throughput)
        # Fix the LP algorithm to avoid a timing-dependent choice among tied SOC plans.
        if not binary:
            m.Params.Method = 0
        m.Params.Presolve = 2
        m.Params.NumericFocus = 3
        m.Params.FeasibilityTol = 1e-8
        m.Params.MIPGap = 0.05
        m.optimize()
        if not m.SolCount:
            raise RuntimeError(
                f"No day-ahead solution (status {m.Status}). Check PV surplus, "
                "station load, power limits and terminal SOC feasibility."
            )
        nodes = np.full((periods + 1, n), 50.0)
        for (t, i), x in soc.items():
            nodes[t + 1, i] = x.X
        return nodes


def interpolate(nodes, interval, method="linear"):
    """Return references for t = 0,...,T, including both endpoints."""
    knots = np.arange(len(nodes)) * interval
    t = np.arange(knots[-1] + 1)
    if method == "linear":
        return np.column_stack([np.interp(t, knots, column) for column in nodes.T])
    if method == "hold":
        return nodes[t // interval]
    if method == "quadratic":
        from scipy.interpolate import make_interp_spline

        if len(nodes) < 3:
            raise ValueError(
                "Quadratic interpolation requires at least three SOC nodes"
            )
        return make_interp_spline(knots, nodes, k=2)(t)
    raise ValueError(f"Unknown interpolation method {method}")
