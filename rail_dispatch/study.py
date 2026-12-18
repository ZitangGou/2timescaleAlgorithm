"""Run isolated simulations with shareable source code and local result files."""

import hashlib
import importlib.metadata
import json
import platform
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .inputs import INPUTS, load
from .planning import aggregate, interpolate, plan
from .report import json_file, report


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def snapshot(src, folder):
    """Copy just the four CSV inputs. Subsequent solves read this snapshot."""
    data = folder / "inputs"
    data.mkdir()
    for name in INPUTS:
        shutil.copyfile(src / name, data / name)
    return data


def inventory(root):
    return {
        file.relative_to(root).as_posix(): digest(file)
        for file in sorted(root.rglob("*"))
        if file.is_file() and file != root / "manifest.json"
    }


def verify(root):
    expected = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    actual = inventory(root)
    changed = sorted(
        p for p in set(actual) | set(expected) if expected.get(p) != actual.get(p)
    )
    if changed:
        raise ValueError(f"Missing, extra or changed files: {changed}")
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("This run did not complete")
    return len(expected)


def _save_table(path, a, step):
    rows = np.column_stack((np.arange(len(a)) * step, a))
    header = "second," + ",".join(f"station_{i + 1}" for i in range(a.shape[1]))
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.17g")


def _read_nodes(path, case, interval):
    expected = "second," + ",".join(f"station_{i + 1}" for i in range(case.n))
    with path.open(encoding="utf-8-sig") as f:
        if f.readline().strip() != expected:
            raise ValueError(
                "Expected an SOC node file with the stations in numerical order"
            )
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    if (
        interval <= 0
        or case.seconds % interval
        or data.shape[1] != case.n + 1
        or not np.array_equal(data[:, 0], np.arange(0, case.seconds + 1, interval))
    ):
        raise ValueError(
            "SOC timestamps must include 0 and the end of the case at the selected interval"
        )
    nodes = data[:, 1:]
    if (
        not np.isfinite(nodes).all()
        or np.min(nodes) < -1e-6
        or np.max(nodes) > 100 + 1e-6
        or not np.allclose(nodes[[0, -1]], 50, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "SOC nodes must lie in [0,100] and start and end at 50 percent"
        )
    return nodes


def perform(args, root, src):
    """Run one policy or a comparison in which matched controllers share SOC nodes."""
    import gurobipy as gp

    from .controller import dispatch
    from .models import Policy

    data = snapshot(src, root)
    hashes = inventory(data)
    case = load(data)
    steps = case.seconds if args.steps is None else args.steps
    if not 1 <= steps <= case.seconds:
        raise ValueError("Steps must be within the input duration")
    if args.capacity <= 0 or not np.isfinite(args.capacity):
        raise ValueError("Capacity must be positive and finite")
    if args.mode == "offline":
        from .offline import solve

        if args.iterations < 1:
            raise ValueError("The IPOPT iteration limit must be positive")
        if args.warm:
            verify(args.warm)
        warm_digest = digest(args.warm / "manifest.json") if args.warm else None
        json_file(
            root / "settings.json",
            {
                "inputs": hashes,
                "capacity_kwh": args.capacity,
                "mode": args.mode,
                "warm_start_manifest": warm_digest,
                "iterations": args.iterations,
            },
        )
        solutions = solve(
            case,
            args.capacity,
            root,
            hashes,
            warm=args.warm,
            iterations=args.iterations,
        )
        return {"offline": report(root, case, args.capacity, solutions)}

    fixed = getattr(args, "soc_nodes", None)
    if fixed is not None:
        if args.planner is not None or args.dwell != "demand":
            raise ValueError("Choose fixed SOC nodes or planner options")
        shutil.copyfile(fixed, root / "supplied_nodes.csv")
        supplied = _read_nodes(root / "supplied_nodes.csv", case, args.interval)
    else:
        forecast = aggregate(case, args.interval, dwell=args.dwell)
        _save_table(root / "assigned_load_mw.csv", forecast.load, args.interval)
        _save_table(root / "forecast_pv_mw.csv", forecast.pv, args.interval)
    errors = case.forecast - case.pv
    json_file(
        root / "pv_errors.json",
        {
            "mae_mw_per_station": np.mean(abs(errors), axis=0).tolist(),
            "rmse_mw_per_station": np.sqrt(np.mean(errors**2, axis=0)).tolist(),
            "energy_error_mwh_per_station": (errors.sum(axis=0) / 3600).tolist(),
        },
    )
    horizon = args.horizon
    shared = {"capacity": args.capacity, "horizon": horizon}
    if args.mode == "ablation":
        policies = {
            f"{scheme}_{enabled}": (
                "binary",
                Policy(
                    scheme=scheme,
                    **shared,
                    bound=200,
                    budget=2 if scheme == "binary" else 1,
                    tracking=tracking,
                ),
            )
            for scheme in ("coupled", "binary")
            for enabled, tracking in (("off", 0), ("on", 1))
        }
    elif args.mode == "compare":
        policies = {
            "coupled": ("continuous", Policy(**shared)),
            "station": ("continuous", Policy(scheme="station", **shared)),
            "binary": (
                "binary",
                Policy(scheme="binary", budget=2, bound=200, **shared),
            ),
        }
    else:
        is_binary = args.scheme == "binary"
        budget = args.budget if args.budget is not None else (2 if is_binary else 1)
        bound = args.bound if args.bound is not None else (200 if is_binary else 20)
        planner = (
            "supplied"
            if fixed
            else args.planner or ("binary" if is_binary else "continuous")
        )
        policies = {
            args.scheme: (
                planner,
                Policy(
                    scheme=args.scheme,
                    **shared,
                    budget=budget,
                    tracking=args.tracking,
                    bound=bound,
                    one_way=args.one_way,
                ),
            )
        }

    plans, summaries = {}, {}
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for name, (kind, cfg) in policies.items():
            folder = root if len(policies) == 1 else root / name
            if folder != root:
                folder.mkdir()
            settings = {
                "mode": args.mode,
                "inputs": hashes,
                "capacity_kwh": args.capacity,
                "interval_s": args.interval,
                "interpolation": args.interpolation,
                "day_ahead_dwell": None if fixed else args.dwell,
                "planner": kind,
                "policy": asdict(cfg),
                "steps": steps,
                "total_seconds": case.seconds,
            }
            json_file(folder / "settings.json", settings)
            if kind not in plans:
                nodes = (
                    supplied
                    if fixed
                    else plan(env, forecast, args.capacity, binary=kind == "binary")
                )
                plans[kind] = interpolate(nodes, args.interval, args.interpolation)
                _save_table(root / f"{kind}_soc_nodes.csv", nodes, args.interval)
            reference = plans[kind]
            solutions = dispatch(env, case, reference, cfg, steps)
            summaries[name] = report(folder, case, args.capacity, solutions, reference)
    if len(policies) > 1:
        json_file(root / "comparison.json", summaries)
    return summaries


def run(args):
    from .inputs import generate

    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    try:
        versions = {"python": platform.python_version()}
        for package in ("numpy", "gurobipy", "scipy", "pyomo"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        versions["source_sha256"] = {
            p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        }
        json_file(root / "environment.json", versions)
        if args.mode == "demo":
            src = root / "example"
            generate(src)
        else:
            src = args.case
        summaries = perform(args, root, src)
    except BaseException as exc:
        json_file(
            root / "status.json",
            {"state": "incomplete", "error": type(exc).__name__, "message": str(exc)},
        )
        raise
    else:
        json_file(root / "status.json", {"state": "complete"})
        return summaries
    finally:
        json_file(root / "manifest.json", inventory(root))
