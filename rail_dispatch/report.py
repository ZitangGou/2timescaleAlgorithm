"""Replay executed storage and braking powers in the nonlinear network."""

import csv
import json
from collections import Counter
from contextlib import ExitStack

import numpy as np

from .network import V_MIN, V_TRAIN_MAX, E, power_flow


def json_file(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def report(folder, case, capacity, decisions, reference=None):
    """Stream per-step records and compute physical metrics from replayed injections."""
    purchase = reverse_kwh = peak_reverse = voltage_excursion = 0.0
    overlap_kwh = peak_overlap = brake = regen = curt = residual = error2 = 0.0
    station_violations = train_violations = reverse_steps = soc_violations = 0
    stages, reasons, durations = Counter(), Counter(), []
    within = 0
    steps = 0
    with ExitStack() as stack:

        def output(name, header):
            f = stack.enter_context(
                (folder / name).open("x", newline="", encoding="utf-8")
            )
            writer = csv.writer(f)
            writer.writerow(header)
            return writer

        timing = output(
            "steps.csv",
            [
                "second",
                "stage",
                "fallback_reason",
                "seconds",
                "linear_status",
                "nonlinear_status",
                "linear_build_s",
                "linear_solve_s",
                "nonlinear_build_s",
                "nonlinear_solve_s",
                "max_balance_residual_mw",
            ],
        )
        stations = output(
            "stations.csv",
            [
                "second",
                "station",
                "soc_pct",
                "target_pct",
                "charge_mw",
                "discharge_mw",
                "battery_net_mw",
                "curtail_mw",
                "grid_mw",
                "voltage_kv",
            ],
        )
        trains = output(
            "moving_trains.csv",
            ["second", "train", "power_mw", "dissipation_mw", "voltage_kv"],
        )
        for t, (frame, d, soc) in enumerate(decisions):
            steps += 1
            a = d.action
            net = a.net
            injected = case.pv[t] - a.curtail - net
            v, imports, r = power_flow(frame, injected, a.brake)
            residual = max(residual, r)
            vs, vt = v[: case.n], v[case.n :]
            target = reference[t + 1] if reference is not None else None
            if target is not None:
                error2 += np.sum((soc - target) ** 2)
            timing.writerow(
                [
                    t,
                    d.stage,
                    d.reason,
                    d.elapsed,
                    d.linear_status,
                    d.nonlinear_status,
                    d.linear_build,
                    d.linear_solve,
                    d.nonlinear_build,
                    d.nonlinear_solve,
                    r,
                ]
            )
            for i in range(case.n):
                stations.writerow(
                    [
                        t,
                        i + 1,
                        soc[i],
                        target[i] if target is not None else None,
                        a.charge[i],
                        a.discharge[i],
                        net[i],
                        a.curtail[i],
                        imports[i],
                        vs[i],
                    ]
                )
            for i, number in enumerate(frame.trains):
                trains.writerow([t, number, frame.power[i], a.brake[i], vt[i]])
            stages[d.stage] += 1
            if d.reason:
                reasons[d.reason] += 1
            if d.elapsed is not None:
                durations.append(d.elapsed)
                within += int(d.stage == "nonlinear" and d.elapsed <= 1.0)
            purchase += case.price[t] * np.maximum(0, imports).sum() / 3.6
            reverse = np.maximum(0, -imports) * 1000
            peak_reverse = max(peak_reverse, reverse.max())
            reverse_steps += int(reverse.max() > 0.1)
            reverse_kwh += reverse.sum() / 3600
            overlap = np.maximum(0, np.minimum(a.charge, a.discharge)) * 1000
            overlap_kwh += overlap.sum() / 3600
            peak_overlap = max(peak_overlap, overlap.max())
            regen += np.maximum(0, -frame.power).sum() / 3600
            brake += a.brake.sum() / 3600
            curt += a.curtail.sum() / 3600
            peak = 1000 * max(0, vs.max() - E, V_MIN - vs.min())
            voltage_excursion = max(voltage_excursion, peak)
            station_violations += int(peak > 0.1)
            train_violations += int(
                np.any((vt < V_MIN - 0.0001) | (vt > V_TRAIN_MAX + 0.0001))
            )
            soc_violations += int(np.any((soc < -1e-6) | (soc > 100 + 1e-6)))
    if not steps:
        raise RuntimeError("No decisions were returned")
    adjustment = case.price[steps - 1] * capacity * np.sum(50 - soc) / 100
    values = {
        "steps": steps,
        "total_seconds": case.seconds,
        "stations": case.n,
        "purchase_cost": purchase,
        "equivalent_cost": purchase + adjustment,
        "terminal_adjustment": adjustment,
        "mean_terminal_soc_pct": soc.mean(),
        "regenerative_mwh": regen,
        "braking_dissipation_mwh": brake,
        "pv_curtailment_mwh": curt,
        "overlap_kwh": overlap_kwh,
        "peak_overlap_kw": peak_overlap,
        "reverse_steps": reverse_steps,
        "reverse_kwh": reverse_kwh,
        "peak_reverse_kw": peak_reverse,
        "max_substation_excursion_v": voltage_excursion,
        "substation_voltage_violation_steps": station_violations,
        "train_voltage_violation_steps": train_violations,
        "soc_violation_steps": soc_violations,
        "max_balance_residual_mw": residual,
        "stages": stages,
        "fallback_reasons": reasons,
    }
    if reference is not None:
        values["tracking_rmse_pp"] = np.sqrt(error2 / (case.n * steps))
    if durations:
        values.update(
            mean_step_s=np.mean(durations),
            p95_step_s=np.percentile(durations, 95),
            steps_above_1s=int(np.sum(np.asarray(durations) > 1)),
            nonlinear_within_1s=within,
        )
    json_file(folder / "summary.json", values)
    return values
