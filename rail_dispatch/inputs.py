"""An artificial line and open CSV interchange for actual and day-ahead inputs."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .network import Train, network

INPUTS = ("stations.csv", "signals.csv", "trains.csv", "forecast_trains.csv")


@dataclass(frozen=True)
class Case:
    positions: np.ndarray
    price: np.ndarray
    pv: np.ndarray
    forecast: np.ndarray
    trains: list
    timetable: list

    def frame(self, t, *, forecast=False):
        rows = self.timetable if forecast else self.trains
        return network(self.positions, rows[t])

    @property
    def n(self):
        return len(self.positions)

    @property
    def seconds(self):
        return len(self.price)


def _segment():
    """Sample a 1.2 km interstation run at the centers of one-second intervals."""
    for k in range(95):
        t = k + 0.5
        if t < 15:
            x, p = t**2 / 2, 5.0
        elif t < 80:
            x, p = 112.5 + 15 * (t - 15), 1.5 if t < 45 else 0.4
        else:
            x, p = 1200 - (95 - t) ** 2 / 2, -5.0
        yield x / 1000, p


def _timetable(n, seconds, headway, jitter, rng):
    rows = [[] for _ in range(seconds)]
    number = n
    for direction in (1, -1):
        # Seed ongoing service on long lines. The first new train starts at t=0.
        lifetime = 115 * (n - 1) + 20
        start = -((lifetime - 1) // headway) * headway
        while start < seconds:
            number += 1
            t = start
            i = 0 if direction == 1 else n - 1
            while t < seconds:
                for _ in range(min(20, seconds - t)):
                    if t >= 0:
                        rows[t].append((t, number, direction, round(1.2 * i, 8), 0.4))
                    t += 1
                if not 0 <= i + direction < n or t >= seconds:
                    break
                for x, p in _segment():
                    if t >= seconds:
                        break
                    if t >= 0:
                        rows[t].append(
                            (t, number, direction, round(1.2 * i + direction * x, 8), p)
                        )
                    t += 1
                i += direction
            start += headway + (
                int(rng.integers(-jitter, jitter + 1)) if start >= 0 else 0
            )
    return rows


def _write(path, header, rows):
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(header)
        writer.writerows(rows)


def _signals_header(n):
    return ["second", "price"] + [
        f"{prefix}_{i}_mw" for prefix in ("pv", "forecast") for i in range(1, n + 1)
    ]


def generate(
    folder: Path,
    *,
    stations=3,
    seconds=180,
    headway=294,
    jitter=0,
    pv_scale=1.0,
    ar1=False,
    seed=101,
):
    """Create all four input files from equations and a random seed."""
    if stations < 2 or seconds < 1 or seed < 0:
        raise ValueError(
            "Use at least two stations, a positive duration and a nonnegative seed"
        )
    if jitter < 0 or headway - jitter <= 20:
        raise ValueError(
            "Use a nonnegative jitter and a minimum headway longer than the dwell"
        )
    if not np.isfinite(pv_scale) or pv_scale < 0:
        raise ValueError("Supply a finite nonnegative forecast multiplier")
    folder.mkdir(parents=True, exist_ok=False)
    _write(
        folder / INPUTS[0],
        ["station", "km"],
        [(i + 1, 1.2 * i) for i in range(stations)],
    )
    # The analytic profiles span the chosen duration. No measured trace is needed.
    u = (np.arange(seconds) + 0.5) / seconds
    pv = 0.12 * np.sin(np.pi * u) ** 2 * (1 - 0.25 * np.sin(9 * np.pi * u) ** 2)
    price = np.select([u < 1 / 3, u < 2 / 3], [0.25, 0.92], default=0.57)
    error = np.zeros((seconds + 59) // 60)
    rng = np.random.default_rng(seed)
    if ar1:
        for k in range(1, len(error)):
            error[k] = 0.9 * error[k - 1] + 0.2 * np.sqrt(1 - 0.9**2) * rng.normal()
    forecast = pv * pv_scale * np.maximum(0, 1 + np.repeat(error, 60)[:seconds])
    _write(
        folder / INPUTS[1],
        _signals_header(stations),
        (
            [t, price[t]] + [pv[t]] * stations + [forecast[t]] * stations
            for t in range(seconds)
        ),
    )
    for filename, offset in ((INPUTS[2], 0), (INPUTS[3], jitter)):
        rows = _timetable(
            stations, seconds, headway, offset, np.random.default_rng(seed)
        )
        _write(
            folder / filename,
            ["second", "train", "direction", "km", "power_mw"],
            (sample for step in rows for sample in step),
        )
    metadata = {
        "kind": "synthetic",
        "stations": stations,
        "seconds": seconds,
        "headway": headway,
        "jitter": jitter,
        "pv_scale": pv_scale,
        "ar1": ar1,
        "seed": seed,
    }
    (folder / "generator.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def _read(path, header):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != header:
            raise ValueError(f"Unexpected CSV header in {path.name}, expected {header}")
        for line, row in enumerate(rows, 2):
            if len(row) != len(header):
                raise ValueError(f"{path.name} line {line} has the wrong column count")
            yield row


def load(folder):
    stations = list(_read(folder / INPUTS[0], ["station", "km"]))
    positions = np.array([float(km) for _, km in stations])
    n = len(stations)
    if (
        n < 2
        or not np.isfinite(positions).all()
        or np.any(np.diff(positions) <= 0)
        or [int(i) for i, _ in stations] != list(range(1, n + 1))
    ):
        raise ValueError(
            "Stations must be numbered 1 to N in increasing position order"
        )
    data = np.array(list(_read(folder / INPUTS[1], _signals_header(n))), dtype=float)
    if not len(data) or not np.array_equal(data[:, 0], np.arange(len(data))):
        raise ValueError("Expected consecutive signal timestamps from second zero")
    if not np.isfinite(data).all() or np.any(data[:, 1] < 0):
        raise ValueError("Powers must be finite and prices finite and nonnegative")

    def read_trains(name):
        frames = [[] for _ in range(len(data))]
        for t, number, direction, km, p in _read(
            folder / name, ["second", "train", "direction", "km", "power_mw"]
        ):
            t = int(t)
            train = Train(int(number), int(direction), float(km), float(p))
            if (
                not 0 <= t < len(frames)
                or train.direction not in (-1, 1)
                or not positions[0] <= train.km <= positions[-1]
                or not np.isfinite(train.mw)
                or train.number <= n
                or any(x.number == train.number for x in frames[t])
            ):
                raise ValueError(f"Invalid train {number} at second {t} in {name}")
            frames[t].append(train)
        return frames

    return Case(
        positions,
        data[:, 1],
        data[:, 2 : n + 2],
        data[:, n + 2 :],
        read_trains(INPUTS[2]),
        read_trains(INPUTS[3]),
    )
