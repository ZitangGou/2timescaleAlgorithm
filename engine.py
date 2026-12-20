"""Input and output adapters. Import the experiment from an isolated work tree."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from run import DATA, read, dump


class PlanReady(Exception):
    pass


def main(run):
    opts = read(run/"settings.json")
    identity = opts["identity"]
    n = opts["steps"]
    path = run/"work"/opts["entry"]
    sys.path[:0] = [str(path.parent),str(run/"work")]
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)

    class SignalProcess(mod.Process):
        def load_PV_Price_different(self, *args, **kwargs):
            times = pd.date_range("2025-06-28 05:00", periods=n+1, freq="s")
            pv = np.load(run/"inputs/pv.npy", allow_pickle=False)[:n+1]
            tariff = pd.read_csv(DATA/"price.csv").set_index("time").PRICE
            return pd.DataFrame({"time":times,**{i:pv for i in range(1,identity["stations"]+1)},
                                 "PRICE": tariff.loc[times.hour].to_numpy()})
        if opts["plan_only"]:
            def compute_DFs(self, *args, **kwargs):
                pass
            def compute_Ys_cached(self, *args, **kwargs):
                pass

    mod.Process = SignalProcess
    saved = {}
    if opts["plan_from"]:
        prior = Path(opts["plan_from"])/"result/dayahead"
        saved = {p.stem:pd.read_csv(p,index_col=0,float_precision="round_trip")
                 for p in prior.glob("*.csv")}
        def use_plan(**kwargs):
            k = kwargs["schedule_horizon"]
            return {name:frame.iloc[:k+int(name=="SOCs")].copy() for name, frame in saved.items()}
        for name in ("_da_bin","_da_l1","dayAhead_OPF_efficiency_avg"):
            if hasattr(mod,name):
                setattr(mod,name,use_plan)
    if opts["case"] == "QUAD":
        original = mod.SOCInterpolate
        def soc_only(frame, interval, horizon, stations, method="linear"):
            if str(frame.columns[0]).startswith("SOC_"):
                full = saved.get("SOCs",frame).copy()
                return original(full,interval,(len(full)-1)*interval,stations,"quadratic").iloc[:horizon+1].copy()
            return original(frame, interval, horizon, stations, "linear")
        mod.SOCInterpolate = soc_only
    export = mod.export_dayahead_filled
    def publish_plan(*args, **kwargs):
        answer = export(*args, **kwargs)
        dump(run/"plan_complete.json",{"steps":n})
        if opts["plan_only"]:
            raise PlanReady
        return answer
    mod.export_dayahead_filled = publish_plan
    sys.argv = [str(path)]
    for k,v in opts["args"].items():
        if v is not False:
            sys.argv.append("--"+k)
            if v is not True:
                sys.argv.append(str(v))
    try:
        mod.main()
    except PlanReady:
        pass


if __name__ == "__main__":
    main(Path(sys.argv[1]))
