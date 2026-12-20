"""Print the actual commands for the campaign. Nothing is launched by this script."""
import argparse
from pathlib import Path
import shlex
from run import ROOT,cases


def schedules(folder, external=False):
    """Build each day-ahead plan once within each matched group."""
    table=cases()
    shared={
        "M0":"M1","M5":"M1","M10":"M1","M40":"M1","M100":"M1",
        "SOFT":"M1","EXEC":"M1","HOLD":"M40","QUAD":"M40","D40":"M1",
        "A0":"B1","A1":"B1","B0-500":"B1","A1000":"B0-1000","A2000":"B0-2000",
        "S33-8":"S33-15"
    }
    # Four paired runs also write the decoupled result, at the same tracking weight.
    paired={"D1":"M1","D5":"M5","D10":"M10","D100":"M100"}
    done=set()
    def emit(key):
        if key in done:
            return
        parent=shared.get(key)
        if parent:
            yield from emit(parent)
        if key in paired:
            yield from emit(paired[key])
            done.add(key)
            return
        cmd=["python","run.py",key,"--full","--out",str(folder/key)]
        if key=="M1":
            cmd+=["--primal"]
        if parent:
            cmd+=["--plan-from",str(folder/parent)]
        if external:
            cmd+=["--pv",str(external/"actual.csv")]
            if key.startswith(("Shape","Bias")):
                alt=key if key.startswith("Shape") else "Shape1"
                cmd+=["--forecast-source",str(external/(alt+".csv"))]
        done.add(key)
        yield key,cmd
    for key in ["M1","B1","M40","BASE","S33-15",*table]:
        yield from emit(key)
    assert done == set(table)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--pv-directory",type=Path,help="optional external folder with actual.csv and Shape1.csv to Shape4.csv")
    a=p.parse_args()
    if a.out.resolve().is_relative_to(ROOT):
        p.error("Place results outside the checkout")
    for k,cmd in schedules(a.out, a.pv_directory):
        print(shlex.join(cmd))
