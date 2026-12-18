"""Gurobi formulations for one window of real-time BESS dispatch."""

from dataclasses import dataclass

import gurobipy as gp
import numpy as np

from .network import E_TRAIN, ETA, RATING, RS, V_MIN, V_TRAIN_MAX, E, power_flow


@dataclass(frozen=True)
class Policy:
    scheme: str = "coupled"
    capacity: float = 500.0  # kWh per BESS
    horizon: int = 15
    tracking: float = 1.0
    bound: float = 20.0  # percentage points in nonlinear OPF only
    budget: float = 1.0
    one_way: bool = False

    def __post_init__(self):
        if self.scheme not in ("coupled", "station", "binary"):
            raise ValueError("Invalid controller")
        if not np.isfinite(
            [self.capacity, self.tracking, self.bound, self.budget]
        ).all():
            raise ValueError("All controller parameters must be finite")
        if (
            min(self.capacity, self.horizon, self.budget) <= 0
            or min(self.tracking, self.bound) < 0
        ):
            raise ValueError(
                "Invalid capacity, horizon, time budget, weight or tracking bound"
            )
        if self.one_way and self.scheme != "coupled":
            raise ValueError(
                "One-way execution applies to the continuous coupled controller"
            )


@dataclass(frozen=True)
class Action:
    charge: np.ndarray
    discharge: np.ndarray
    brake: np.ndarray
    curtail: np.ndarray

    @property
    def net(self):
        return self.charge / ETA - self.discharge * ETA


@dataclass
class Controls:
    charge: dict
    discharge: dict
    brake: dict
    curtail: dict | None = None

    def first(self, frame):
        def vector(x):
            return np.array([x[0, i].X for i in range(frame.n)])

        brake = np.array(
            [
                self.brake[0, i].X if self.brake else 0.0
                for i in range(frame.n, frame.nodes)
            ]
        )
        curtail = np.zeros(frame.n) if self.curtail is None else vector(self.curtail)
        return Action(vector(self.charge), vector(self.discharge), brake, curtail)


def coupled(m, frames, pv, price, initial, target, cfg, *, linear):
    """Build either phase of the network-constrained MPC in the supplied model."""
    v, soc, pb, ch, dis, pg, pin, current, brake, error = ({} for _ in range(10))
    purchase, throughput, dissipation = (gp.LinExpr() for _ in range(3))
    scale = 1000
    binary = cfg.scheme == "binary"
    bound = 200.0 if linear else cfg.bound
    for t, f in enumerate(frames):
        for i in range(f.n):
            key = t, i
            label = f"N{i + 1}_H{t}"
            soc[key] = m.addVar(ub=100, name="SOC_" + label)
            pb[key] = m.addVar(lb=-10, ub=10, name="P_Battery_" + label)
            ch[key] = m.addVar(ub=RATING, name="P_Battery_Charge_" + label)
            dis[key] = m.addVar(ub=RATING, name="P_Battery_DisCharge_" + label)
            if binary:
                mode = m.addVar(vtype=gp.GRB.BINARY, name="U_" + label)
                m.addConstr(ch[key] <= RATING * mode)
                m.addConstr(dis[key] <= RATING * (1 - mode))
            pg[key] = m.addVar(lb=-10, ub=10, name="P_to_Grid_" + label)
            pin[key] = m.addVar(ub=30, name="P_from_Source_" + label)
            if linear:
                current[key] = m.addVar(ub=20, name="J_from_Source_" + label)
            v[key] = m.addVar(lb=V_MIN, ub=E, name="Volt_" + label)
            purchase.addTerms(price[t], pin[key])
            throughput.addTerms(1, ch[key])
            throughput.addTerms(1, dis[key])
            error[key] = m.addVar(lb=-bound, ub=bound, name="Track_" + label)
        for i, number in enumerate(f.trains, start=f.n):
            label = f"N{number}_H{t}"
            v[t, i] = m.addVar(lb=V_MIN, ub=V_TRAIN_MAX, name="Volt_" + label)
            limit = min(5.0, max(0.0, -f.power[i - f.n]))
            brake[t, i] = m.addVar(ub=limit, name="P_brake_" + label)
            dissipation.addTerms(1, brake[t, i])

        for i in range(f.nodes):
            key = t, i
            vi = v[key]
            neighbors = np.flatnonzero(f.y[i])
            if i < f.n:
                m.addConstr(pb[key] == ch[key] / ETA - dis[key] * ETA)
                previous = soc[t - 1, i] if t else initial[i]
                m.addConstr(
                    scale * soc[key]
                    == scale * previous
                    + scale * 100 * (ch[key] - dis[key]) / (3.6 * cfg.capacity)
                )
                if linear:
                    m.addConstr(error[key] == target[key] - soc[key])
                m.addConstr(scale * (-pb[key] - pg[key] + pv[key]) == 0)
                m.addConstr(scale * (pb[key] + pg[key]) >= scale * min(0, pv[key]))
                m.addConstr(scale * (RS * pin[key] + E * vi) == scale * E * E)
                if linear:
                    m.addConstr(scale * current[key] == scale * pin[key] / E)
                    yv = gp.quicksum(f.y[i, j] * v[t, j] for j in neighbors)
                    m.addConstr(-yv == current[key] - f.stopped[i] / E + pg[key] / E)
                else:
                    power = -vi * vi / RS + gp.quicksum(
                        f.y[i, j] * vi * v[t, j] for j in neighbors
                    )
                    m.addQConstr(-power == E / RS * vi + pg[key] - f.stopped[i])
                    m.addConstr(error[key] == soc[key] - target[key])
            else:
                demand = f.power[i - f.n]
                if linear:
                    yv = gp.quicksum(f.y[i, j] * v[t, j] for j in neighbors)
                    m.addConstr(yv == (demand + brake[key]) / E_TRAIN)
                else:
                    power = gp.quicksum(f.y[i, j] * vi * v[t, j] for j in neighbors)
                    m.addQConstr(power - brake[key] == demand)

    m.setObjective(
        cfg.tracking * gp.quicksum(x * x for x in error.values())
        + 300 * dissipation
        + 50 * purchase
        + (0 if binary else 20) * throughput
    )
    return Controls(ch, dis, brake)


def station(m, frames, pv, price, initial, target, cfg):
    """Decoupled dispatch with fixed network-side supplies and penalized violations."""
    # The station-level benchmark schedules nonnegative PV generation.
    pv = np.maximum(pv, 0)
    horizon, n = pv.shape
    pb = m.addVars(horizon, n, lb=-10, ub=10, name="Pb")
    ch = m.addVars(horizon, n, ub=RATING, name="Pch")
    dis = m.addVars(horizon, n, ub=RATING, name="Pdis")
    soc = m.addVars(horizon, n, ub=100, name="SOC")
    pg = m.addVars(horizon, n, lb=-10, ub=10, name="Pg")
    curtail = m.addVars(horizon, n, name="Pcurt")
    pin = m.addVars(horizon, n, lb=-30, ub=30, name="PinUp")
    current = m.addVars(horizon, n, lb=-20, ub=20, name="Jin")
    v = m.addVars(horizon, n, lb=1, ub=2, name="Volt_tss")
    objective = gp.QuadExpr()
    error, reverse, high = {}, {}, {}
    for t, i in soc:
        error[t, i] = m.addVar(lb=-gp.GRB.INFINITY, name=f"soc_err_{t}_{i}")
        m.addConstr(error[t, i] == soc[t, i] - target[t, i])
    for t, i in soc:
        reverse[t, i] = m.addVar(name=f"pin_reverse_{t}_{i}")
        high[t, i] = m.addVar(name=f"v_over_e_{t}_{i}")
    for t, f in enumerate(frames):
        voltage = power_flow(f, injection=pv[t])[0][:n]
        load = voltage * (E - voltage) / RS
        for i in range(n):
            key = t, i
            m.addConstr(pb[key] == ch[key] / ETA - dis[key] * ETA)
            previous = soc[t - 1, i] if t else initial[i]
            m.addConstr(
                soc[key] == previous + 100 * (ch[key] - dis[key]) / (3.6 * cfg.capacity)
            )
            m.addConstr(pg[key] + pb[key] + curtail[key] == pv[key])
            m.addConstr(pb[key] + pg[key] >= 0)
            m.addConstr(pin[key] + pg[key] == load[i])
            m.addConstr(RS * pin[key] + E * v[key] == E * E)
            m.addConstr(E * current[key] == pin[key])
            m.addConstr(reverse[key] >= -pin[key])
            m.addConstr(high[key] >= v[key] - E)
            objective += (
                50 * price[t] * pin[key]
                + cfg.tracking * error[key] ** 2
                + 20 * (ch[key] + dis[key])
                + 1e-6 * curtail[key]
                + 500 * (reverse[key] + high[key])
            )
    m.setObjective(objective)
    m.Params.OptimalityTol = 1e-4
    return Controls(ch, dis, {}, curtail)
