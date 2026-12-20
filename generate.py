"""Rebuild a timetable, and optionally the preliminary loads, with the research scripts."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
from run import ROOT,DATA,read,dump


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenario", help="for example n11_j0_s15, n11_j15_s25, n33_j0_s15")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--loads",action="store_true",help="also solve the PV-free network for the day-ahead load input")
    p.add_argument("--full",action="store_true",help="regenerate the original full input, potentially expensive")
    a=p.parse_args()
    name=a.scenario
    keys=read(DATA/"manifest.json")
    key=f"scenarios/{name}_traction.csv.xz"
    if key not in keys:
        p.error("Use a scenario name from inputs/manifest.json")
    out=a.out.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        p.error("Use a new directory outside the checkout")
    n,jitter,seed=[int(s[1:]) for s in name.split("_")]
    out.mkdir(parents=True)
    os.chdir(out)
    sys.path.insert(0,str(ROOT/"src/online"))
    if n==11:
        from scripts import generate_traction_scenarios as train
        from scripts import generate_load_avg_scenarios as load
    else:
        from scaling.scripts import gen_traction_scaling as train
        from scaling.scripts import gen_load_avg_scaling as load
        load.TSS_NUM=n
        if n==33:
            train.TSS_INFO_DIR=ROOT/"src/online/scaling/tss_info_33"
    # The generator emits the initial frame as well as each simulated second.
    seconds=(86400 if n==11 else 64800) if a.full else 89
    tr=out/(name+"_traction.csv")
    ld=out/(name+"_load.csv")
    train.generate_traction_scenario(train.TractionScenarioConfig(
        output_csv=tr,output_drop_location_csv=out/"secondary.csv",horizon_seconds=seconds,
        base_headway_seconds=294,jitter_seconds=jitter,seed=seed,tss_num=n))
    files=[tr]
    if a.loads:
        load.generate_one(load.LoadAvgScenario(jitter,tr,ld),18 if a.full else 90/3600,1)
        files.append(ld)
    summary={}
    for f in files:
        h=hashlib.sha256()
        with f.open("rb") as stream:
            for data in iter(lambda:stream.read(2**20),b""):
                h.update(data)
        summary[f.name]={"sha256":h.hexdigest()}
        if a.full:
            summary[f.name]["matches_archive"]=h.hexdigest()==keys["scenarios/"+f.name+".xz"]["sha256"]
    dump(out/"regeneration.json",summary)
    print(summary)


if __name__=="__main__":
    main()
