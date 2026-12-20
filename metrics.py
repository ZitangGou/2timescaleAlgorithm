"""Report replayed, rather than solver-internal, energy and costs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(stage, price, capacity, stations, steps, reference=None):
    def read_frame(name, cells=True):
        df = pd.read_csv(stage/"powerflow"/(name+".csv"), index_col=0)
        if stage.name == "offline" and name == "SOCs" and len(df) == steps+1:
            df = df.iloc[1:].reset_index(drop=True)
        if len(df) != steps:
            raise ValueError(f"Unexpected replay length in {name}: {len(df)} != {steps}")
        if cells and (df.shape[1] != stations or not np.isfinite(df.to_numpy()).all()):
            raise ValueError("Invalid station data in "+name)
        return df
    grid = read_frame("p_ins").to_numpy()
    soc = read_frame("SOCs").to_numpy()
    brake = read_frame("p_bras",False).to_numpy()
    overlap = np.minimum(read_frame("p_chs").to_numpy(),read_frame("p_dischs").to_numpy()).clip(min=0)
    v = read_frame("vs",False)
    vsub = v[[f"Volt_N{i}" for i in range(1,stations+1)]].to_numpy()
    if not np.isfinite(vsub).all() or price.shape!=(steps,) or not np.isfinite(price).all():
        raise ValueError("Missing substation voltage or tariff")
    purchase = (price[:,None]*grid.clip(min=0)).sum()/3.6
    equivalent = purchase + (50-soc[-1]).sum()*capacity/100*price[-1]
    stats = dict(steps=steps, purchase_cost=float(purchase), equivalent_cost=float(equivalent),
                 terminal_mean_soc_pct=float(soc[-1].mean()), braking_MWh=float(np.nansum(brake)/3600),
                 overlap_kWh=float(overlap.sum()/3.6), peak_overlap_kW=float(overlap.max()*1000),
                 reverse_steps_above_0_1kW=int((grid<-.0001).any(axis=1).sum()),
                 peak_reverse_kW=float(max(0,-grid.min()*1000)),
                 reverse_kWh=float(-grid.clip(max=0).sum()/3.6),
                 max_substation_overvoltage_V=float(max(0,1000*(vsub.max()-1.593))),
                 substation_voltage_violations=int(((vsub>1.5931)|(vsub<1.1999)).any(1).sum()),
                 soc_violations=int(((soc<-1e-6)|(soc>100+1e-6)).any(1).sum()))
    if reference is not None:
        if reference.shape != (steps+1,stations):
            raise ValueError("Unexpected reference size")
        stats["tracking_RMSE_pp"] = float(np.sqrt(np.mean((soc-reference[1:])**2)))
    if (stage/"df_time.csv").exists():
        t = pd.read_csv(stage/"df_time.csv",index_col=0)
        if {"linearModel_time","nonlinearSolve_time","linearSum_time"} <= set(t):
            duration = t.linearModel_time+t.nonlinearSolve_time
            stats.update(complete_times=int(duration.count()),
                         nonlinear_within_1s=int((duration<=1).sum()),
                         recorded_over_1s=int(((duration>1)|(t.linearSum_time>1)).sum()),
                         missing_complete_time=int(duration.isna().sum()))
            if duration.count():
                stats.update(mean_complete_s=float(duration.mean()),p95_complete_s=float(duration.quantile(.95)))
    return stats


def collect(run, opts):
    result = run/"result"
    steps = opts["steps"]
    cfg = opts["identity"]
    price = pd.read_csv(result/"PV_Price_Noised.csv",usecols=["PRICE"],nrows=steps).PRICE.to_numpy()
    ref = pd.read_csv(result/"dayahead/filled/SOCs.csv",index_col=0).to_numpy()
    stages = {}
    for stage in ["realtime_cplx","realtime_decoupled","offline"]:
        if (result/stage/"powerflow/p_ins.csv").is_file():
            stages[stage] = summarize(result/stage,price,cfg["capacity_kWh"],cfg["stations"],steps,
                                      None if stage=="offline" else ref)
    required = "realtime_cplx" if opts["stage"]=="offline" else opts["stage"]
    if required not in stages:
        raise ValueError("Missing replay for "+required)
    return {"case":opts["case"],"pv":opts["signal"],"full_horizon":opts["full"],"replay":stages}


if __name__ == "__main__":
    import sys
    folder = Path(sys.argv[1]).resolve()
    print(json.dumps(collect(folder,json.loads((folder/"settings.json").read_text())),indent=2,allow_nan=False))
