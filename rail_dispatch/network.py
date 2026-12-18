"""Moving train nodes, parallel tracks and nonlinear DC power flow.

All distances are in km, voltages in kV, currents in kA and powers in MW.
Nodes are ordered by substation first and then by moving train.
"""

import itertools
from dataclasses import dataclass

import numpy as np

E = 1.593  # substation source voltage
E_TRAIN = 1.585  # train reference for the linear approximation
RS = 0.02  # internal resistance, ohm
RC, RR = 0.03, 0.02  # catenary and rail resistance, ohm/km
V_MIN, V_TRAIN_MAX = 1.2, 1.75
ETA = 0.9
RATING = 3.0  # battery-side charge and discharge limits


@dataclass(frozen=True)
class Train:
    number: int
    direction: int
    km: float
    mw: float  # positive demand, negative regeneration


@dataclass(frozen=True)
class Frame:
    y: np.ndarray
    stopped: np.ndarray
    power: np.ndarray
    trains: tuple[int, ...]

    @property
    def n(self):
        return len(self.stopped)

    @property
    def nodes(self):
        return len(self.y)


def network(stations, trains):
    """Build a signed admittance matrix for one second of two-track operation."""
    n = len(stations)
    stopped = np.zeros(n)
    moving = []
    tracks = {d: [(km, i) for i, km in enumerate(stations)] for d in (-1, 1)}
    for train in trains:
        station = int(np.argmin(np.abs(stations - train.km)))
        if abs(stations[station] - train.km) < 1e-9:
            if train.mw < 0:
                raise ValueError("Regenerating trains must be between stations")
            stopped[station] += train.mw
        else:
            tracks[train.direction].append((train.km, n + len(moving)))
            moving.append(train)
    y = np.zeros((n + len(moving),) * 2)
    for track in tracks.values():
        track.sort()
        for (a, i), (b, j) in itertools.pairwise(track):
            if b - a < 1e-9:
                raise ValueError("Two nodes on one track have the same position")
            g = 1 / ((b - a) * (RC + RR))
            y[i, j] += g
            y[j, i] += g
            y[i, i] -= g
            y[j, j] -= g
    return Frame(
        y, stopped, np.array([m.mw for m in moving]), tuple(m.number for m in moving)
    )


def _split_return(frame):
    """Eliminate rail potentials for the preliminary PF with grounded station rails."""
    n = frame.n
    yc = frame.y * ((RC + RR) / RC)
    yr = frame.y * ((RC + RR) / RR)
    if frame.trains:
        # V_contact = V + V_rail, with opposite line and rail currents at a train.
        rail = np.linalg.solve((yc + yr)[n:, n:], -yc[n:, :])
        return yc + yc[:, n:] @ rail
    return yc


def power_flow(frame, injection=None, dissipation=None, *, preliminary=False):
    """Solve the high-voltage branch by Newton iteration, without clipping reverse imports."""
    n = frame.n
    y = _split_return(frame) if preliminary else frame.y
    rhs = np.concatenate((frame.stopped, frame.power))
    if injection is not None:
        rhs[:n] -= injection
    if dissipation is not None:
        rhs[n:] += dissipation
    v = np.full(frame.nodes, E)
    # F_i = v_i * (Y v)_i - demand_i, plus v_i (E - v_i)/Rs at a station.
    for _ in range(30):
        current = y @ v
        f = v * current - rhs
        f[:n] += v[:n] * (E - v[:n]) / RS
        error = np.max(np.abs(f))
        if error < 1e-8:
            return v, E * (E - v[:n]) / RS, float(error)
        jacobian = v[:, None] * y + np.diag(current)
        i = np.arange(n)
        jacobian[i, i] += (E - 2 * v[:n]) / RS
        v -= np.linalg.solve(jacobian, f)
        if np.any(v <= 0) or not np.all(np.isfinite(v)):
            break
    raise ArithmeticError(
        f"Nonlinear power flow did not converge (residual {error:.4g} MW)"
    )
