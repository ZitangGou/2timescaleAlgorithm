#!/usr/bin/env python3
"""使用 new 原始离线入口，显式配置 COPT 参照的 acceptable 参数。"""
from pathlib import Path
import runpy
import sys
repo = Path.cwd()
sys.path.insert(0, str(repo))
from Funcs.OPF.efficiencyOPF import offlineEfficiencyOPF_ipopt as offline
options = {"acceptable_iter": 10, "acceptable_tol": 1e-6,
           "acceptable_constr_viol_tol": 1e-6, "acceptable_dual_inf_tol": 1e-4}
offline._IPOPT_STABILITY_DEFAULTS.update(options)
print("本批显式 acceptable 配置:", options, flush=True)
runpy.run_path(str(repo / "log_solve_offline_ipopt.py"), run_name="__main__")
