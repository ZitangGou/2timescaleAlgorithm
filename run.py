"""Drive the archived solver modules from portable, PV-free input files."""
import argparse
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "inputs"
N = 64800


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def cases():
    return {k: v for f in sorted((ROOT/"experiments").glob("*.json")) for k, v in read(f).items()}


def extract(name, dest=None, prefix=None):
    meta = read(DATA/"manifest.json")[name]
    path = DATA / name
    digest = hashlib.sha256()
    num = 0
    with (lzma.open(path) if path.suffix == ".xz" else path.open("rb")) as src:
        out = dest.open("xb") if dest else None
        try:
            if prefix:
                for line in src:
                    num += int(line.startswith(b"1,"))
                    if num > prefix:
                        break
                    out.write(line)
                if num < prefix:
                    raise ValueError("Missing traction frames")
                return
            for block in iter(lambda: src.read(2**20), b""):
                num += len(block)
                digest.update(block)
                if out:
                    out.write(block)
        finally:
            if out:
                out.close()
    if (digest.hexdigest(), num) != (meta["sha256"], meta["size_bytes"]):
        raise ValueError("Unexpected contents in " + name)


def signal(path, shape=0):
    import numpy as np
    import pandas as pd
    if path is None:
        t = np.arange(1080) / 1080
        sun = np.sin(np.pi*np.clip((t-.065)/.72, 0, 1))**2
        y = 0.55*sun*(.87+.10*np.cos(8*np.pi*t+shape)+.03*np.cos(26*np.pi*t+shape))
    else:
        tab = pd.read_csv(path, float_precision="round_trip")
        if list(tab) != ["PV"]:
            raise ValueError("Expected exactly one column, PV in MW per substation")
        y = tab.PV.to_numpy(dtype=float)
    if len(y) == 1080:
        y = np.repeat(y, 60)
    if len(y) == N:
        y = np.append(y, y[-1])
    if len(y) != N+1 or not np.isfinite(y).all():
        raise ValueError("Provide 1080 minute values, 64800 or 64801 second values, finite MW readings")
    return y


def forecast(case, pv, source):
    import numpy as np
    if case.startswith(("Shape", "Bias")):
        i = int(case[-1])
        if case.startswith("Bias"):
            return signal(source, 1)[:-1:60] * (0.7, 0.8, 1.2, 1.3)[i-1]
        return signal(source, i)[:-1:60]
    if case.startswith(("J", "PV")):
        seed = int(case[2:]) if case.startswith("PV") else 101 + (int(case[1:])-25)//10
        eps = np.random.default_rng(seed).normal(size=1080)
        error = np.zeros_like(eps)
        for i in range(1, len(eps)):
            error[i] = .9*error[i-1]+.2*np.sqrt(1-.9**2)*eps[i]
        # The forecast pipeline reread the minute profile through pandas' default parser.
        # Preserve that conversion separately from the real-time metered signal.
        import pandas as pd
        csv = pd.Series(pv[:-1:60],name="PV").to_csv(index=False)
        base = pd.read_csv(io.StringIO(csv)).PV.to_numpy()
        return np.maximum(base*(1+error), 0)
    return None


def launch(cmd, cwd, log, env):
    print("Running", cwd.name, "in", cwd.parent, flush=True)
    with log.open("xb") as out:
        result = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise SystemExit(f"Solver process failed ({result.returncode}), see {log}")


def main():
    cfg = cases()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", nargs="?", choices=sorted(cfg))
    p.add_argument("--list", action="store_true")
    p.add_argument("--check-inputs", action="store_true", help="stream and verify all non-PV inputs")
    p.add_argument("--out", type=Path, help="new directory outside this checkout")
    duration = p.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="prefix smoke test, default 180 s")
    duration.add_argument("--full", action="store_true", help="use 64,800 control steps")
    p.add_argument("--plan-only", action="store_true", help="solve day ahead only")
    p.add_argument("--plan-from", type=Path, help="reuse the minute nodes from another run")
    p.add_argument("--primal", action="store_true", help="use Method=0 for continuous day-ahead LP")
    p.add_argument("--pv", type=Path, help="local PV CSV, never shipped, one column named PV")
    p.add_argument("--forecast-source", type=Path, help="unscaled alternate profile for Shape/Bias")
    a = p.parse_args()
    if a.list:
        for k, v in cfg.items():
            print(f"{k:10} {v['entry']:50} {v['group']} {v['title']}")
        return
    if a.check_inputs:
        for name in read(DATA/"manifest.json"):
            extract(name)
            print("OK", name, flush=True)
        return
    if not a.case or not a.out:
        p.error("Specify a case and --out, or use --list or --check-inputs")
    case = a.case
    offline = case.startswith("O")
    steps = N if a.full else (a.steps if a.steps is not None else 180)
    if steps < 60 or steps % 60 or (not a.full and steps >= N):
        p.error("--steps is for short tests, positive multiples of 60 below 64800")
    if case == "QUAD" and steps < 120:
        p.error("QUAD needs at least 120 s")
    if case.startswith(("Bias", "Shape")):
        if bool(a.pv) != bool(a.forecast_source):
            p.error("Provide both --pv and --forecast-source or use fully synthetic data")
    elif a.forecast_source:
        p.error("--forecast-source is only valid for Bias and Shape")
    run = a.out.expanduser().resolve()
    if run.is_relative_to(ROOT) or run.exists():
        p.error("--out must be a new directory outside this checkout")
    x = cfg["M1" if offline else case]
    args = dict(x["options"])
    files = read(DATA/"cases.json")["M1" if offline else case]
    if offline:
        args.pop("stop-after-realtime", None)
        args.update({"stop-after-cplx": True, "dayahead-sec": "30", "cplx-weight-track": case[1:]})
    dt = int(args["dayahead-sec"])
    if a.primal and args.get("dayahead-mode") == "binary":
        p.error("--primal only applies to continuous DA")
    if a.plan_from and a.primal:
        p.error("--plan-from already fixes the day-ahead plan")
    if a.full and case in ("HOLD","QUAD","A0","A1","B0-500") and not a.plan_from and not a.plan_only:
        p.error("Use --plan-from for the matched comparison, see README")
    import numpy as np
    import pandas as pd
    extract("price.csv")
    signal_values = signal(a.pv)
    predicted = forecast(case, signal_values, a.forecast_source)
    assert (predicted is not None) == ("dayahead-pv-csv" in x["inputs"])
    identity = {
        "dayahead_seconds":dt, "stations":x["stations"], "capacity_kWh":x["kWh"],
        "model":args.get("dayahead-mode","l1"), "load":files["load-avg-csv"],
        "pv":hashlib.sha256(signal_values.tobytes()).hexdigest(),
        "prediction": None if predicted is None else hashlib.sha256(predicted.tobytes()).hexdigest(),
        "tariff": read(DATA/"manifest.json")["price.csv"]["sha256"],
    }
    if not a.full and identity["model"] == "binary" and not a.plan_from and a.plan_only:
        p.error("For binary day-ahead plans use --full --plan-only. A single short cycle may be infeasible.")
    plan = a.plan_from.resolve() if a.plan_from else None
    if plan:
        prev = read(plan/"settings.json")
        if prev["identity"] != identity or prev["steps"] < steps or not (plan/"plan_complete.json").is_file():
            p.error("Incompatible day-ahead configuration, shorter or incomplete plan")
    run.mkdir(parents=True, exist_ok=False)
    # For short binary tests, do not force the battery back to 50% after just one minute.
    if not plan and not a.full and identity["model"] == "binary":
        plan = run/"full_plan"
        cmd = [sys.executable,"-B",str(ROOT/"run.py"),case,"--full","--plan-only","--out",str(plan)]
        if a.pv:
            cmd += ["--pv",str(a.pv.resolve())]
        subprocess.run(cmd,check=True)
    work = run/"work"
    shutil.copytree(ROOT/"src/online",work)
    entry = Path(x["entry"])
    if case == "QUAD":
        entry = Path("src/online/log_mixed_quadratic.py")
    if case.startswith(("Bias", "Shape")):
        entry = Path("src/online/log_mixed_ipopt.py")
    if entry.parent.name != "online":
        shutil.copytree(ROOT/entry.parent,work/"variant")
        relative = Path("variant")/entry.name
    else:
        relative = Path(entry.name)
    if a.primal:
        file = work/"Funcs/OPF/efficiencyOPF/dayAheadEfficiencyOPF.py"
        text = file.read_text()
        target = "    model.optimize()"
        assert text.count(target) == 1
        file.write_text(text.replace(target, '    model.setParam("Method",0)\n'+target))
    cache = run/"inputs"
    cache.mkdir()
    np.save(cache/"pv.npy",signal_values)
    if predicted is not None:
        f = cache/"forecast.csv"
        pd.DataFrame({"time":pd.date_range("2025-06-28 05:00", periods=1080, freq="min"),
                      "PV":predicted}).to_csv(f,index=False)
        args["dayahead-pv-csv"] = str(f)
    for key, name in files.items():
        target = cache/Path(name).stem
        train = "traction" in key
        if not target.exists() and not (a.plan_only and train):
            extract(name, target, prefix=steps if train and steps<N else None)
        args[key] = str(target)
    args.update({"horizon-hours":str(steps/3600), "result-dir":str(run/"result")})
    options = {"case":case,"steps":steps, "stage":cfg[case]["stage"],"entry":str(relative),
               "identity":identity, "signal":"external" if a.pv else "synthetic",
               "plan_from":str(plan) if plan else None,"plan_only":a.plan_only,
               "primal":a.primal,"full":a.full, "args":args}
    dump(run/"settings.json", options)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONPATH="",
               MPLCONFIGDIR=str(run/"mpl"),MPLBACKEND="Agg",TRACKING_CAMPAIGN_RUN_DIR=str(run),
               PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"])
    for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"]:
        env[k] = "1"
    print(case, "PV:", options["signal"], "|", steps, "seconds",
          "|", "full horizon" if a.full else "short test", flush=True)
    from importlib.metadata import version
    versions = {k:version(k) for k in ("numpy","scipy","pandas","matplotlib","pyomo","gurobipy")}
    dump(run/"environment.json", {"python":sys.version, "packages":versions,
        "source_manifest":hashlib.sha256((ROOT/"SHA256SUMS").read_bytes()).hexdigest()
            if (ROOT/"SHA256SUMS").is_file() else None})
    launch([sys.executable, "-B", str(ROOT/"engine.py"),str(run)],work,run/"run.log",env)
    if not (run/"plan_complete.json").exists():
        raise SystemExit("Day-ahead export incomplete")
    if a.plan_only:
        print("Plan saved under",run/"result/dayahead")
        return
    from metrics import collect
    stats = collect(run, options)
    dump(run/"metrics.json",stats)
    if offline:
        from offline import solve
        solve(run, options, env)
    print("Results:",run/"result")


if __name__ == "__main__":
    main()
