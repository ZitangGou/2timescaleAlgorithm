import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from commands import schedules
from run import ROOT,DATA,read,cases,signal,forecast,extract,N


class Checks(unittest.TestCase):
    def test_release_index(self):
        if not (ROOT/"SHA256SUMS").exists():
            self.skipTest("Run on the packaged tree")
        for row in (ROOT/"SHA256SUMS").read_text().splitlines():
            code,name=row.split("  ",1)
            with (ROOT/name).open("rb") as f:
                h=hashlib.sha256()
                for block in iter(lambda:f.read(2**20),b""):
                    h.update(block)
                self.assertEqual(h.hexdigest(),code,name)

    def test_coverage_and_inputs(self):
        plans=cases()
        inputs=read(DATA/"cases.json")
        self.assertEqual((len(plans),len(inputs)),(67,61))
        self.assertEqual(set(plans)-set(inputs),{"O0","O1","O5","O10","O40","O100"})
        self.assertEqual({e for v in inputs.values() for e in v.values()}|{"price.csv"},set(read(DATA/"manifest.json")))
        for k,c in plans.items():
            self.assertTrue((ROOT/c["entry"]).is_file())
            self.assertEqual(c["steps"],N)
            if k in inputs:
                self.assertEqual("dayahead-pv-csv" in c["inputs"],forecast(k,signal(None),None) is not None)
        with (ROOT/"docs/reference_results.csv").open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(set(plans),{r["case"] for r in rows})
        self.assertEqual(len(rows),len(plans))

    def test_prices_and_traction(self):
        extract("price.csv")
        self.assertEqual(len(pd.read_csv(DATA/"price.csv")),24)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"sample.csv"
            extract(read(DATA/"cases.json")["M1"]["actual-traction-csv"],p,3)
            tab=pd.read_csv(p)
            self.assertEqual(int((tab.name==1).sum()),3)
            self.assertEqual(tab.distance_postTss.iloc[0],2.025)

    def test_matched_plans_and_outputs(self):
        runs=dict(schedules(Path("../campaign"),Path("../local")))
        self.assertEqual(len(runs),63)
        plans=cases()
        files=read(DATA/"cases.json")
        done=set()
        for k,args in runs.items():
            if "--plan-from" in args:
                parent=Path(args[args.index("--plan-from")+1]).name
                self.assertIn(parent,done)
                for field in ["kWh","dt_da","da_model","stations"]:
                    self.assertEqual(plans[parent][field],plans[k][field],k)
                self.assertEqual(files[parent]["load-avg-csv"],files[k]["load-avg-csv"])
            done.add(k)
        for d in ["1","5","10","100"]:
            self.assertTrue(plans["M"+d]["options"]["stop-after-realtime"])
            self.assertEqual(plans["D"+d]["options"],plans["M"+d]["options"])

    def test_pv(self):
        y=signal(None)
        self.assertEqual(y.shape,(N+1,))
        for j in range(5):
            z=forecast("PV"+str(j+101),y,None)
            self.assertEqual(len(z),1080)
            np.testing.assert_array_equal(z,forecast("J"+str(25+10*j),y,None))
        for i,factor in enumerate([.7,.8,1.2,1.3],1):
            np.testing.assert_array_equal(forecast("Bias"+str(i),y,None),forecast("Shape1",y,None)*factor)
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/"local.csv"
            pd.DataFrame({"PV":np.arange(1080)/1000}).to_csv(f,index=False)
            self.assertEqual(signal(f)[60],.001)
            pd.DataFrame({"PV":[1.0]}).to_csv(f,index=False)
            with self.assertRaises(ValueError):
                signal(f)


if __name__=="__main__":
    unittest.main()
