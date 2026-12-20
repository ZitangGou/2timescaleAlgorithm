"""Build an IPOPT snapshot from a fresh 30 s warm-start experiment."""
from pathlib import Path
import os
import shutil
import sys
import pandas as pd
from run import ROOT, DATA, dump, read, launch


def solve(run, opts, env):
    from metrics import collect
    n = opts['steps']
    snap = run/"snapshot"
    snap.mkdir()
    params = read(DATA/"offline_parameters.json")
    params.update(offline_horizon=n,address_DF=opts["args"]["actual-traction-csv"])
    manifest = dict(schedule_start=0,schedule_horizon=n,offline_horizon_param=n,
                    nums_Tss=11,in_PV=True,address_DF=params["address_DF"],params=params)
    dump(snap/"offline_snapshot_manifest.json",manifest)
    sig = pd.read_csv(run/"result/PV_Price_Noised.csv",index_col=0,float_precision="round_trip")
    sig.iloc[:n].reset_index(drop=True).to_csv(snap/"PV_Price_horizon.csv")
    tree = run/"work_offline"
    shutil.copytree(ROOT/"src/offline",tree)
    result = run/"result"
    count = "900" if opts["full"] else "30"
    argv = [sys.executable,"-B","run_new_with_copt_settings.py","--snapshot-dir",str(snap),
            "--out-dir",str(result/"offline"),"--warm-start-dir",str(result/"realtime_cplx"),
            "--no-ys-cache","--time-limit-hours","96","--ipopt-max-iter",count,
            "--ipopt-mu-target","3e-4","--ipopt-tol","1e-8","--ipopt-acceptable-tol","1e-6",
            "--ipopt-constr-viol-tol","1e-6","--ipopt-dual-inf-tol","1e-4",
            "--checkpoint-iter-chunk","300" if opts["full"] else count,
            "--checkpoint-save-format","both","--allow-suboptimal-checkpoint"]
    dump(run/"offline_args.json",argv)
    launch(argv,tree,run/"offline.log",env)
    launch([sys.executable,"-B",str(ROOT/"offline.py"),str(run)],run/"work",
           run/"replay.log",env)
    stats = collect(run,opts)
    if "offline" not in stats["replay"]:
        raise RuntimeError("Missing offline replay")
    dump(run/"offline_metrics.json",stats)


def replay(run):
    sys.path.insert(0,str(run/"work"))
    import log_mixed_ipopt as solver
    snapshot = read(run/"snapshot/offline_snapshot_manifest.json")
    par = solver.Params()
    for name,value in snapshot["params"].items():
        if hasattr(par,name):
            setattr(par,name,value)
    par.address_DF = snapshot["address_DF"]
    proc = solver.Process(par)
    proc.compute_DFs()
    proc.compute_Ys_cached()
    par.p_in_min,par.p_in_max = -30,30
    par.v_tss_min,par.v_tss_max = 1.2,1.85
    out = run/"result/offline"
    frames = {name:pd.read_csv(out/(name+".csv"),index_col=0,float_precision="round_trip")
              for name in ("SOCs","p_bras","p_bs","p_chs","p_dischs","p_gs","p_ins","vs")}
    solver.align_dataframe_format(frames,snapshot["schedule_horizon"])
    sig = pd.read_csv(run/"result/PV_Price_Noised.csv",index_col=0,float_precision="round_trip")
    sig.columns = [int(k) if k.isdigit() else k for k in sig]
    sig.index = pd.to_datetime(sig.index)
    result = solver.run_power_flow(frames,par,proc,sig)
    result["p_ins"] = result["p_ins"].astype(float).reset_index(drop=True)
    solver.save_powerflow_csv(result,out/"powerflow")


if __name__=="__main__":
    replay(Path(sys.argv[1]))
