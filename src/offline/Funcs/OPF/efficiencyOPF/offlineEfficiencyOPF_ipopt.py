#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
离线直流潮流 OPF：与 ``offlineEfficiencyOPF.offline_OPF_efficiency_org`` **同一数学模型**，
改用 IPOPT（经 Pyomo）求解。不读/不写 Gurobi .lp；若给定 ``snapshot_dir``，默认在求解前写入
``offline_org.nl``（与 Gurobi 快照里写 ``offline_org.lp`` 的方式对应）。

依赖：``pip install pyomo``，且系统 PATH 中可调用 ``ipopt``（或配置 PYOMO 求解器路径）。

IPOPT 时间限制：通过求解器选项 ``max_cpu_time``（秒）对应 Gurobi 的 ``TimeLimit``。

默认将 ``max_iter`` 设为很大的值（见 ``DEFAULT_IPOPT_MAX_ITER``），避免过早因迭代上限停止；
可用参数 ``ipopt_max_iter`` 或 ``ipopt_options["max_iter"]`` 覆盖（后者优先）。
"""

from __future__ import annotations

# IPOPT 默认迭代上限（显式加大，避免大规模问题很快触顶；可用 ipopt_max_iter / ipopt_options 调整）
DEFAULT_IPOPT_MAX_ITER = 100_000_000
_IPOPT_STABILITY_DEFAULTS = {
    # 见好就收：当达到可接受精度后尽快返回，降低后期数值崩溃概率。
    "acceptable_iter": 1,
    "acceptable_tol": 1e-2,
    "acceptable_constr_viol_tol": 5e-3,
    "acceptable_dual_inf_tol": 1.0,
    # 抑制 mu 自适应“跳水”，避免 KKT 系统在极小势垒下病态化。
    "mu_strategy": "monotone",
    "mu_target": 1e-1,
    # 稳定 MUMPS 主元选择，降低线性系统数值爆炸概率。
    "mumps_pivtol": 1e-4,
}

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from pyomo.environ import ConcreteModel
    from pyomo.environ import Constraint
    from pyomo.environ import Objective
    from pyomo.environ import SolverFactory
    from pyomo.environ import TerminationCondition
    from pyomo.environ import minimize
    from pyomo.environ import quicksum
    from pyomo.environ import value
    from pyomo.environ import Var
    from pyomo.opt import SolverStatus
except ImportError as e:
    raise ImportError(
        "offlineEfficiencyOPF_ipopt 需要 Pyomo：pip install pyomo，并安装 IPOPT 可执行文件。"
    ) from e

import matplotlib.pyplot as plt
import re


def _parse_last_ipopt_iter_from_log(path_log: str) -> dict:
    """
    从 IPOPT 日志末尾解析最近一条迭代行，提取 iter/objective/inf_pr/inf_du。
    兼容科学计数法，解析失败则返回空 dict。
    """
    if not path_log:
        return {}
    p = Path(path_log)
    if not p.is_file():
        return {}
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return {}
    lines = txt.splitlines()
    # 迭代行典型形态：
    #  428  5.9014359e+07 1.93e-04 8.11e+02  -3.8 ...
    pat = re.compile(
        r"^\s*(\d+)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
    )
    for ln in reversed(lines):
        m = pat.match(ln)
        if not m:
            continue
        try:
            return {
                "iter": int(m.group(1)),
                "objective_from_log": float(m.group(2)),
                "inf_pr": float(m.group(3)),
                "inf_du": float(m.group(4)),
            }
        except (TypeError, ValueError):
            continue
    return {}


def _json_safe(v):
    if v is None:
        return None
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(kk): _json_safe(vv) for kk, vv in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_json_safe(x) for x in v]
    return str(v)


def _write_offline_snapshot_manifest_only(
    *,
    snapshot_dir: Path,
    params,
    schedule_start: int,
    schedule_horizon: int,
    in_pv: bool,
    path_log: str,
    pv_horizon_df: pd.DataFrame,
    extra_manifest: dict | None = None,
) -> None:
    """写入 manifest + PV 切片；Gurobi 版另有 ``offline_org.lp``，本模块由调用方在写 manifest 前生成 ``offline_org.nl``。"""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schedule_start": _json_safe(schedule_start),
        "schedule_horizon": _json_safe(schedule_horizon),
        "in_PV": bool(in_pv),
        "logfile": path_log,
        "address_DF": str(getattr(params, "address_DF", "") or ""),
        "offline_horizon_param": _json_safe(getattr(params, "offline_horizon", None)),
        "nums_Tss": _json_safe(getattr(params, "nums_Tss", None)),
        "solver": "ipopt_pyomo",
        "note": (
            "数学模型与 offline_OPF_efficiency_org（Gurobi）一致；IPOPT 路径默认含 offline_org.nl（AMPL NL），"
            "可用 ``ipopt offline_org.nl`` 命令行重解；带 CSV 的复现请用 offline_OPF_efficiency_ipopt 或 log_solve_offline_ipopt。"
        ),
        "params": {k: _json_safe(val) for k, val in vars(params).items()},
    }
    if extra_manifest:
        for k, v in extra_manifest.items():
            manifest[k] = _json_safe(v)
    (snapshot_dir / "offline_snapshot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    pv_horizon_df.to_csv(snapshot_dir / "PV_Price_horizon.csv", index=True)


def extract_offline_solution_from_ipopt_values(
    params,
    DFs,
    dfs_noStop_window: list,
    *,
    horizon: int,
    schedule_start: int = 0,
    soc_0: np.ndarray | None = None,
    v: dict,
    soc: dict,
    p_b: dict,
    p_ch: dict,
    p_disch: dict,
    p_g: dict,
    p_in: dict,
    p_brake: dict,
) -> dict:
    """从已赋值的 Pyomo 变量字典抽取与 ``extract_offline_solution_from_model`` 相同结构的 DataFrame。"""
    if soc_0 is None:
        soc_0 = np.ones(params.nums_Tss) * 50

    vs = pd.DataFrame(
        columns=["Volt_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    SOCs = pd.DataFrame(
        columns=["SOC_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    df_p_gs = pd.DataFrame(
        columns=["P_to_Grid_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    df_p_ins = pd.DataFrame(
        columns=["P_from_Source_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    df_p_bs = pd.DataFrame(
        columns=["P_Battery_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    df_p_chs = pd.DataFrame(
        columns=["P_Battery_Charge_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )
    df_p_dischs = pd.DataFrame(
        columns=[
            "P_Battery_DisCharge_N{}".format(i) for i in range(1, params.nums_Tss + 1)
        ]
    )
    df_p_bras = pd.DataFrame(
        columns=["P_brake_N{}".format(i) for i in range(1, params.nums_Tss + 1)]
    )

    def _xf(var):
        return float(value(var))

    for (tt, ii), var in v.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        vs.loc[tt, "Volt_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in soc.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        SOCs.loc[tt, "SOC_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_g.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_gs.loc[tt, "P_to_Grid_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_in.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_ins.loc[tt, "P_from_Source_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_b.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_bs.loc[tt, "P_Battery_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_ch.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_chs.loc[tt, "P_Battery_Charge_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_disch.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_dischs.loc[tt, "P_Battery_DisCharge_N{}".format(nid)] = _xf(var)
    for (tt, ii), var in p_brake.items():
        nid = int(dfs_noStop_window[tt].loc[ii, "name"])
        df_p_bras.loc[tt, "P_brake_N{}".format(nid)] = _xf(var)

    SOCs.reset_index(inplace=True, drop=True)
    SOCs.index = range(1, 1 + len(SOCs))
    SOCs.loc[0, :] = soc_0
    SOCs.sort_index(inplace=True)

    for col in vs.columns[11:]:
        match = re.match(r"Volt_N(\d+)", col)
        num_train = int(match.group(1))
        for idx in vs[col].index:
            if pd.isna(vs.loc[idx, col]):
                num_horizon = idx
                df_global_idx = schedule_start + int(num_horizon)
                if 0 <= df_global_idx < len(DFs):
                    current_DF = DFs[df_global_idx]
                else:
                    continue
                if num_train in current_DF["name"].values:
                    stoppingTss = current_DF.loc[
                        current_DF["name"] == num_train, "stopping"
                    ].values[0]
                    if stoppingTss > 0:
                        vs.loc[idx, col] = vs.loc[idx, "Volt_N" + str(stoppingTss)]

    return {
        "vs": vs,
        "p_ins": df_p_ins,
        "SOCs": SOCs,
        "p_gs": df_p_gs,
        "p_bs": df_p_bs,
        "p_chs": df_p_chs,
        "p_dischs": df_p_dischs,
        "p_bras": df_p_bras,
    }


def _read_realtime_opf_csv(realtime_dir: Path, name: str) -> pd.DataFrame | None:
    """读 ``realtime_cplx`` 风格目录下的单个 OPF CSV（根目录或 ``powerflow/``）。"""
    for sub in (realtime_dir, realtime_dir / "powerflow"):
        p = sub / name
        if p.is_file():
            return pd.read_csv(p, index_col=0)
    return None


def _warm_cell(df: pd.DataFrame | None, global_g: int, col: str):
    if df is None or df.empty or col not in df.columns:
        return None
    h = "H{}".format(global_g)
    if h in df.index:
        v = df.loc[h, col]
    elif global_g in df.index:
        v = df.loc[global_g, col]
    else:
        return None
    if pd.isna(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pv_row_for_station(
    PV_Price: pd.DataFrame, global_g: int, t_local: int, col_i: int, nid
):
    """与离线 ``dfs_pv.iloc[t,i]`` 对齐：优先按全局时刻取行，再退回 ``iloc[t_local]``。"""
    if global_g in PV_Price.index:
        row = PV_Price.loc[global_g]
    else:
        h = "H{}".format(global_g)
        if h in PV_Price.index:
            row = PV_Price.loc[h]
        else:
            try:
                row = PV_Price.iloc[t_local]
            except (IndexError, KeyError):
                return 0.0
    try:
        if nid in row.index:
            return float(row[nid])
        ni = int(nid)
        if ni in row.index:
            return float(row[ni])
        return float(row.iloc[col_i])
    except (TypeError, ValueError, IndexError):
        return 0.0


def build_offline_ipopt_warm_start_from_realtime_cplx(
    realtime_dir: Path,
    *,
    schedule_start: int,
    horizon: int,
    PV_Price: pd.DataFrame,
    DFs_noStop_window: list,
    params,
    eps_pb: float = 1e-5,
    logger=None,
) -> dict | None:
    """
    用 **realtime_cplx**（或同结构的 OPF 目录）的轨迹构造离线 IPOPT 初值，避免「同时充放」与 PV/购电 不一致：

    - **电压** ``v``：直接来自实时 ``vs.csv``。
    - **电池**：仅用实时 **净** ``p_b``，按符号拆成 **互斥** 的 ``p_ch`` 或 ``p_disch``（小残差置零），
      再按离线公式算一致的 ``p_b``；不把实时 ``p_ch``/``p_disch`` 同时原样写入。
    - **p_g**：由 PV 平衡 ``p_g = pv - p_b``（``pv`` 与离线同一套 ``PV_Price`` 行/列规则）。
    - **p_in**：由牵引站电压与离线约束 ``p_in*Rs = E*(E-v)`` 解析写出，与 ``v`` 一致。
    - **SOC**：用上述 ``p_ch,p_disch`` 按离线 SOC 差分 **前推**（初值 50），不用实时 SOCs，以免与互斥功率矛盾。
    - **机车**：只写 ``V``；``p_brake`` 若实时有则写入，否则跳过。

    若目录缺 ``vs.csv`` 等则返回 ``None``。
    """
    rd = Path(realtime_dir)
    if not rd.is_dir():
        return None

    vs_df = _read_realtime_opf_csv(rd, "vs.csv")
    p_bs_df = _read_realtime_opf_csv(rd, "p_bs.csv")
    p_bras_df = _read_realtime_opf_csv(rd, "p_bras.csv")

    if vs_df is None or vs_df.empty:
        if logger:
            logger.warning("realtime 初值: %s 无 vs.csv，跳过 warm_start", rd)
        return None

    e = float(params.battery_efficiency)
    dt = float(params.delta_t)
    den = float(params.battery_max - params.battery_min)
    E = float(params.E)
    Rs = float(params.Rs)

    idx = list(range(int(schedule_start), int(schedule_start) + int(horizon)))

    def _cols_for(prefix: str, nids: set):
        return ["{}_N{}".format(prefix, n) for n in sorted(nids)]

    nids_all = set()
    for t in range(int(horizon)):
        dfns = DFs_noStop_window[t]
        for _, r in dfns.iterrows():
            nids_all.add(int(r["name"]))

    cols_v = _cols_for("Volt", nids_all)
    cols_soc = _cols_for("SOC", nids_all)
    cols_pg = _cols_for("P_to_Grid", nids_all)
    cols_pb = _cols_for("P_Battery", nids_all)
    cols_pch = _cols_for("P_Battery_Charge", nids_all)
    cols_pd = _cols_for("P_Battery_DisCharge", nids_all)
    cols_pin = _cols_for("P_from_Source", nids_all)
    cols_br = _cols_for("P_brake", nids_all)

    out_v = pd.DataFrame(index=idx, columns=cols_v, dtype=float)
    out_soc = pd.DataFrame(index=idx, columns=cols_soc, dtype=float)
    out_pg = pd.DataFrame(index=idx, columns=cols_pg, dtype=float)
    out_pb = pd.DataFrame(index=idx, columns=cols_pb, dtype=float)
    out_pch = pd.DataFrame(index=idx, columns=cols_pch, dtype=float)
    out_pd = pd.DataFrame(index=idx, columns=cols_pd, dtype=float)
    out_pin = pd.DataFrame(index=idx, columns=cols_pin, dtype=float)
    out_br = pd.DataFrame(index=idx, columns=cols_br, dtype=float)

    soc_by_nid = {}

    for t_local in range(int(horizon)):
        global_g = int(schedule_start) + t_local
        dfns = DFs_noStop_window[t_local]
        for col_i, i in enumerate(dfns.index):
            row = dfns.loc[i]
            nid = int(row["name"])
            cl = int(row["class"])
            c_v = "Volt_N{}".format(nid)

            vv = _warm_cell(vs_df, global_g, c_v)
            if vv is not None:
                out_v.loc[global_g, c_v] = vv

            if cl == 1:
                if nid not in soc_by_nid:
                    soc_by_nid[nid] = 50.0

                if vv is None:
                    continue

                pb_rt = _warm_cell(p_bs_df, global_g, "P_Battery_N{}".format(nid))
                if pb_rt is None:
                    pb_rt = 0.0

                if pb_rt > eps_pb:
                    p_ch = pb_rt * e
                    p_disch = 0.0
                elif pb_rt < -eps_pb:
                    p_ch = 0.0
                    p_disch = -pb_rt / e
                else:
                    p_ch = 0.0
                    p_disch = 0.0

                p_ch = max(float(params.p_ch_min), min(float(params.p_ch_max), p_ch))
                p_disch = max(0.0, min(-float(params.p_disch_min), p_disch))
                p_b = p_ch / e - p_disch * e

                pv_ij = _pv_row_for_station(PV_Price, global_g, t_local, col_i, nid)
                p_g = pv_ij - p_b
                p_g = max(float(params.p_g_min), min(float(params.p_g_max), p_g))
                p_in = E * (E - vv) / Rs
                p_in = max(float(params.p_in_min), min(float(params.p_in_max), p_in))

                soc_prev = soc_by_nid[nid]
                soc_new = soc_prev + 100.0 * (p_ch - p_disch) * dt / den
                soc_new = max(float(params.soc_min), min(float(params.soc_max), soc_new))
                soc_by_nid[nid] = soc_new

                out_soc.loc[global_g, "SOC_N{}".format(nid)] = soc_new
                out_pb.loc[global_g, "P_Battery_N{}".format(nid)] = p_b
                out_pch.loc[global_g, "P_Battery_Charge_N{}".format(nid)] = p_ch
                out_pd.loc[global_g, "P_Battery_DisCharge_N{}".format(nid)] = p_disch
                out_pg.loc[global_g, "P_to_Grid_N{}".format(nid)] = p_g
                out_pin.loc[global_g, "P_from_Source_N{}".format(nid)] = p_in

            elif cl == 0:
                c_br = "P_brake_N{}".format(nid)
                br = _warm_cell(p_bras_df, global_g, c_br)
                if br is not None:
                    out_br.loc[global_g, c_br] = br

    warm = {
        "vs": out_v,
        "SOCs": out_soc,
        "p_gs": out_pg,
        "p_bs": out_pb,
        "p_chs": out_pch,
        "p_dischs": out_pd,
        "p_ins": out_pin,
        "p_bras": out_br,
    }
    if logger:
        logger.info(
            "已构造 IPOPT realtime 初值（互斥充放+PV 平衡+p_in 与 v 一致+SOC 前推）来源: %s",
            rd,
        )
    return warm


def apply_offline_warm_start_ipopt(
    v: dict,
    soc: dict,
    p_b: dict,
    p_ch: dict,
    p_disch: dict,
    p_g: dict,
    p_in: dict,
    p_brake: dict,
    warm: dict,
    *,
    schedule_start: int,
    horizon: int,
) -> int:
    """与 ``apply_offline_warm_start_from_cplx_trajectory`` 对齐：对 Pyomo 变量设初值。"""
    frames: dict[str, pd.DataFrame] = {}
    for key in ("vs", "p_ins", "SOCs", "p_gs", "p_bs", "p_chs", "p_dischs", "p_bras"):
        df = warm.get(key)
        if isinstance(df, pd.DataFrame) and not df.empty:
            frames[key] = df

    if not frames:
        return 0

    def _row_key_for_df(df: pd.DataFrame, global_t: int):
        h = f"H{global_t}"
        if h in df.index:
            return h
        if global_t in df.index:
            return global_t
        return None

    rules = [
        (re.compile(r"^Volt_N(\d+)_H(\d+)$"), "vs", "Volt_N{}"),
        (re.compile(r"^SOC_N(\d+)_H(\d+)$"), "SOCs", "SOC_N{}"),
        (re.compile(r"^P_to_Grid_N(\d+)_H(\d+)$"), "p_gs", "P_to_Grid_N{}"),
        (re.compile(r"^P_from_Source_N(\d+)_H(\d+)$"), "p_ins", "P_from_Source_N{}"),
        (re.compile(r"^P_Battery_N(\d+)_H(\d+)$"), "p_bs", "P_Battery_N{}"),
        (re.compile(r"^P_Battery_Charge_N(\d+)_H(\d+)$"), "p_chs", "P_Battery_Charge_N{}"),
        (re.compile(r"^P_Battery_DisCharge_N(\d+)_H(\d+)$"), "p_dischs", "P_Battery_DisCharge_N{}"),
        (re.compile(r"^P_brake_N(\d+)_H(\d+)$"), "p_bras", "P_brake_N{}"),
    ]

    name_to_var = {}
    for d in (v, soc, p_b, p_ch, p_disch, p_g, p_in, p_brake):
        for var in d.values():
            name_to_var[var.name] = var

    n_set = 0
    for name, var in name_to_var.items():
        for pat, fk, colfmt in rules:
            m = pat.match(name)
            if not m:
                continue
            nid, local_h = int(m.group(1)), int(m.group(2))
            if local_h < 0 or local_h >= horizon:
                break
            df = frames.get(fk)
            if df is None:
                break
            g = int(schedule_start) + local_h
            rk = _row_key_for_df(df, g)
            if rk is None:
                break
            col = colfmt.format(nid)
            if col not in df.columns:
                break
            val = df.loc[rk, col]
            if pd.isna(val):
                break
            try:
                x = float(val)
                var.set_value(x, skip_validation=True)
                n_set += 1
            except (TypeError, ValueError):
                pass
            break

    return n_set


def _ipopt_results_acceptable(results) -> bool:
    if results.solver.status != SolverStatus.ok:
        return False
    tc = results.solver.termination_condition
    return tc in (
        TerminationCondition.optimal,
        TerminationCondition.locallyOptimal,
        TerminationCondition.feasible,
    )


def _safe_solution_count(results) -> int:
    if results is None:
        return 0
    sols = getattr(results, "solution", None)
    if sols is None:
        return 0
    try:
        return len(sols)
    except Exception:
        return 0


def offline_OPF_efficiency_ipopt(
    schedule_horizon,
    DFs,
    DFs_noStop,
    PV_Price,
    Ys,
    params,
    in_PV=False,
    schedule_start=0,
    plot=False,
    path="",
    snapshot_dir=None,
    time_limit_sec: int = 10800,
    warm_start=None,
    ipopt_options: dict | None = None,
    ipopt_max_iter: int | None = None,
    snapshot_write_nl: bool = True,
    snapshot_only: bool = False,
    allow_suboptimal_extract: bool = False,
    solve_logfile_append: bool = False,
):
    """
    与 ``offline_OPF_efficiency_org`` 相同的输入/输出约定与约束、目标；求解器为 IPOPT。

    ``ipopt_max_iter``：覆盖默认的极大 ``max_iter``；若 ``None`` 则用 ``DEFAULT_IPOPT_MAX_ITER``。

    ``ipopt_options``：写入 ``solver.options``（在 ``max_cpu_time`` / ``max_iter`` 默认值之后应用），
    可再次覆盖同名键，例如 ``{"max_iter": 5000, "print_level": 5}``。

    ``snapshot_write_nl``：当 ``snapshot_dir`` 非空时，是否在求解前写出 ``offline_org.nl``（默认 True，
    与 Gurobi 在快照中写 ``offline_org.lp`` 对齐）；超大规模可设 False 以省磁盘与时间。

    ``snapshot_only``：只构建模型并写 snapshot，不调用 IPOPT 求解器；用于把 ``offline_org.nl``
    交给云端或其他机器重解。
    """
    current_t = schedule_start
    horizon = schedule_horizon
    current_t += 0
    print("这是第 {} 次求解 (IPOPT)\n".format(current_t))

    time_DF_read = time.time()

    dfs = DFs[current_t : current_t + horizon]
    dfs_pv = PV_Price.loc[current_t : current_t + horizon - 1, :]
    if "PRICE" in dfs_pv.columns:
        dfs_pv.drop(columns=["PRICE"], inplace=True)
    if "time" in dfs_pv.columns:
        dfs_pv.drop(columns=["time"], inplace=True)

    df_price = PV_Price.loc[current_t : current_t + horizon - 1, "PRICE"].values
    dfs_noStop = DFs_noStop[current_t : current_t + horizon]
    ys = Ys[current_t : current_t + horizon]
    time_df_read = time.time()

    scaleNum = 10000
    scaleNum_pvBalance = 100
    nums_noStop = np.zeros(shape=horizon, dtype="int64")
    params.nums_Tss = dfs[0]["class"].sum()

    P = {}
    soc_0 = np.ones(params.nums_Tss) * 50

    for t in range(horizon):
        dfs[t].reset_index(drop=True, inplace=True)
        dfs_noStop[t].reset_index(drop=True, inplace=True)
        nums_noStop[t] = len(dfs_noStop[t].name)
        P[t] = dfs_noStop[t]["P"].values

    print("every t nums_noStop is {}".format(nums_noStop))

    m = ConcreteModel()

    v = {}
    soc = {}
    p_b = {}
    p_ch = {}
    p_disch = {}
    p_g = {}
    p_in = {}
    p_brake = {}

    terms_pi = []
    terms_l1 = []
    terms_br = []

    for t in range(horizon):
        for i in dfs_noStop[t].index:
            if dfs_noStop[t].loc[i, "class"] == 1:
                nid = dfs_noStop[t].loc[i, "name"]
                soc[t, i] = Var(
                    bounds=(params.soc_min, params.soc_max),
                    name="SOC_N{}_H{}".format(nid, t),
                )
                m.add_component(soc[t, i].name, soc[t, i])
                p_b[t, i] = Var(
                    bounds=(params.p_b_min, params.p_b_max),
                    name="P_Battery_N{}_H{}".format(nid, t),
                )
                m.add_component(p_b[t, i].name, p_b[t, i])
                p_ch[t, i] = Var(
                    bounds=(params.p_ch_min, params.p_ch_max),
                    name="P_Battery_Charge_N{}_H{}".format(nid, t),
                )
                m.add_component(p_ch[t, i].name, p_ch[t, i])
                p_disch[t, i] = Var(
                    bounds=(0.0, -float(params.p_disch_min)),
                    name="P_Battery_DisCharge_N{}_H{}".format(nid, t),
                )
                m.add_component(p_disch[t, i].name, p_disch[t, i])
                p_g[t, i] = Var(
                    bounds=(params.p_g_min, params.p_g_max),
                    name="P_to_Grid_N{}_H{}".format(nid, t),
                )
                m.add_component(p_g[t, i].name, p_g[t, i])
                p_in[t, i] = Var(
                    bounds=(params.p_in_min, params.p_in_max),
                    name="P_from_Source_N{}_H{}".format(nid, t),
                )
                m.add_component(p_in[t, i].name, p_in[t, i])
                v[t, i] = Var(
                    bounds=(params.v_tss_min, params.v_tss_max),
                    name="Volt_N{}_H{}".format(str(nid), t),
                )
                m.add_component(v[t, i].name, v[t, i])

                terms_pi.append(float(df_price[t]) * float(params.delta_t) * p_in[t, i])
                terms_l1.append(float(params.delta_t) * p_ch[t, i])
                terms_l1.append(float(params.delta_t) * p_disch[t, i])
            elif dfs_noStop[t].loc[i, "class"] == 0:
                nid = dfs_noStop[t].loc[i, "name"]
                v[t, i] = Var(
                    bounds=(params.v_train_min, params.v_train_max),
                    name="Volt_N{}_H{}".format(str(nid), t),
                )
                m.add_component(v[t, i].name, v[t, i])
                p_brake[t, i] = Var(
                    bounds=(params.p_brake_min, min(float(params.p_brake_max), max(0.0, -float(P[t][i])))),
                    name="P_brake_N{}_H{}".format(nid, t),
                )
                m.add_component(p_brake[t, i].name, p_brake[t, i])
                terms_br.append(p_brake[t, i])

        for i in dfs_noStop[t].index:
            if dfs_noStop[t].loc[i, "class"] == 1:
                nid = dfs_noStop[t].loc[i, "name"]
                m.add_component(
                    "PB_charge_discharge_N{}_H{}".format(nid, t),
                    Constraint(
                        expr=p_b[t, i]
                        == p_ch[t, i] / params.battery_efficiency
                        - p_disch[t, i] * params.battery_efficiency
                    ),
                )

                if t == 0:
                    m.add_component(
                        "SOC_change_N{}_H{}".format(nid, t),
                        Constraint(
                            expr=scaleNum * soc[t, i]
                            == scaleNum * float(soc_0[i])
                            + scaleNum
                            * 100
                            * (
                                (p_ch[t, i] - p_disch[t, i])
                                * float(params.delta_t)
                                / (params.battery_max - params.battery_min)
                            )
                        ),
                    )
                elif t >= 1:
                    m.add_component(
                        "SOC_change_N{}_H{}".format(nid, t),
                        Constraint(
                            expr=scaleNum * soc[t, i]
                            == scaleNum * soc[t - 1, i]
                            + scaleNum
                            * 100
                            * (
                                (p_ch[t, i] - p_disch[t, i])
                                * float(params.delta_t)
                                / (params.battery_max - params.battery_min)
                            )
                        ),
                    )

                if t == horizon - 1:
                    m.add_component(
                        "initial_soc=end_soc_N{}".format(i),
                        Constraint(expr=soc[t, i] == float(soc_0[i])),
                    )

                pv_ij = float(dfs_pv.iloc[t, i])
                m.add_component(
                    "PV_Balance_N{}_H{}".format(i, t),
                    Constraint(
                        expr=scaleNum_pvBalance
                        * (-p_b[t, i] - p_g[t, i] + pv_ij)
                        == 0
                    ),
                )

                m.add_component(
                    "BESS_Feasible_{}_H{}".format(i, t),
                    Constraint(
                        expr=scaleNum * p_b[t, i] + scaleNum * p_g[t, i]
                        >= scaleNum * min(0, pv_ij)
                    ),
                )

                m.add_component(
                    "P_IN_{}_H{}".format(i, t),
                    Constraint(
                        expr=scaleNum * p_in[t, i] * float(params.Rs)
                        == scaleNum
                        * float(params.E)
                        * (float(params.E) - v[t, i])
                    ),
                )

                q_side = (
                    -(1.0 / float(params.Rs)) * v[t, i] * v[t, i]
                    + sum(
                        float(ys[t][i, j]) * v[t, i] * v[t, j]
                        for j in range(int(nums_noStop[t]))
                    )
                )
                if in_PV:
                    p_sum = dfs_pv.iloc[t, i]
                else:
                    p_sum = 0
                p_sum = 0
                if dfs_noStop[t].loc[i, "upStop"] > 0:
                    p_sum -= dfs[t].loc[
                        dfs[t]["name"] == dfs_noStop[t].loc[i, "upStop"], "P"
                    ].values[0]
                if (
                    dfs_noStop[t].loc[i, "downStop"] > 0
                    and dfs_noStop[t].loc[i, "downStop"]
                    != dfs_noStop[t].loc[i, "upStop"]
                ):
                    p_sum -= dfs[t].loc[
                        dfs[t]["name"] == dfs_noStop[t].loc[i, "downStop"], "P"
                    ].values[0]
                p_sum = float(p_sum)
                l_side = (
                    -float(params.E) / float(params.Rs) * v[t, i]
                    - p_g[t, i]
                    - p_sum
                )
                m.add_component(
                    "PF_N{}_H{}".format(nid, t),
                    Constraint(expr=(q_side == l_side)),
                )

            elif dfs_noStop[t].loc[i, "class"] == 0:
                nid = dfs_noStop[t].loc[i, "name"]
                q_tr = sum(
                    float(ys[t][i, j]) * v[t, i] * v[t, j]
                    for j in range(int(nums_noStop[t]))
                )
                rhs = float(P[t][i]) + p_brake[t, i]
                m.add_component(
                    "PF_N{}_H{}".format(nid, t),
                    Constraint(expr=(q_tr == rhs)),
                )

    _e_pi = quicksum(terms_pi) if terms_pi else 0
    _e_l1 = quicksum(terms_l1) if terms_l1 else 0
    _e_br = quicksum(terms_br) if terms_br else 0
    m.obj = Objective(
        expr=float(params.realTime_weight_p_in) * _e_pi
        + float(params.realTime_weight_L1) * _e_l1
        + float(params.realTime_weight_brake) * _e_br,
        sense=minimize,
    )

    time_model = time.time()

    if warm_start:
        n_ws = apply_offline_warm_start_ipopt(
            v,
            soc,
            p_b,
            p_ch,
            p_disch,
            p_g,
            p_in,
            p_brake,
            warm_start,
            schedule_start=int(current_t),
            horizon=int(horizon),
        )
        print("warm_start (IPOPT 初值): {} 个变量\n".format(n_ws))

    _mi_base = (
        int(ipopt_max_iter)
        if ipopt_max_iter is not None
        else int(DEFAULT_IPOPT_MAX_ITER)
    )
    snap_extra: dict = {
        "ipopt_max_cpu_time_sec": int(time_limit_sec),
        "ipopt_max_iter_base": _mi_base,
    }
    if ipopt_options and "max_iter" in ipopt_options:
        snap_extra["ipopt_max_iter_options_override"] = _json_safe(ipopt_options["max_iter"])

    if snapshot_dir:
        sd = Path(snapshot_dir)
        if snapshot_write_nl:
            nl_path = sd / "offline_org.nl"
            try:
                m.write(
                    str(nl_path),
                    io_options={"symbolic_solver_labels": True},
                )
            except (TypeError, ValueError, AttributeError):
                m.write(str(nl_path))
            snap_extra["offline_org_nl"] = nl_path.name
            snap_extra["nl_replay_hint"] = (
                "命令行重解: ipopt offline_org.nl（版本需与生成 NL 的 Pyomo/IPOPT 兼容）"
            )
        else:
            snap_extra["offline_org_nl"] = None
            snap_extra["nl_skipped"] = True
        _write_offline_snapshot_manifest_only(
            snapshot_dir=sd,
            params=params,
            schedule_start=current_t,
            schedule_horizon=horizon,
            in_pv=in_PV,
            path_log=str(path) if path else "",
            pv_horizon_df=PV_Price.loc[current_t : current_t + horizon - 1].copy(),
            extra_manifest=snap_extra,
        )

    if snapshot_only:
        if not snapshot_dir:
            raise ValueError("snapshot_only=True requires snapshot_dir")
        return {
            "_snapshot_only": True,
            "_snapshot_dir": str(Path(snapshot_dir)),
            "_solve_info": {
                "snapshot_only": True,
                "solver_skipped": "ipopt",
            },
        }

    solver = SolverFactory("ipopt")
    if not solver.available(False):
        raise RuntimeError("未找到 IPOPT 可执行文件；请安装 IPOPT 并加入 PATH。")
    solver.options["max_cpu_time"] = float(time_limit_sec)
    solver.options["max_iter"] = _mi_base
    for kk, vv in _IPOPT_STABILITY_DEFAULTS.items():
        solver.options[str(kk)] = vv
    if solve_logfile_append:
        # IPOPT 选项：日志文件追加写，便于长跑/续跑保留全量历史。
        solver.options["file_append"] = "yes"
    if ipopt_options:
        for kk, vv in ipopt_options.items():
            solver.options[str(kk)] = vv

    logfile_kw = {}
    tee_kw = {}
    if path:
        logfile_kw["logfile"] = str(path)
        tee_kw["tee"] = True

    solve_exc = None
    try:
        results = solver.solve(m, load_solutions=False, **logfile_kw, **tee_kw)
    except Exception as e:
        results = None
        solve_exc = e

    time_solve = time.time()

    status_str = str(results.solver.status) if results is not None else "error"
    term_str = (
        str(results.solver.termination_condition)
        if results is not None
        else "solver_exception"
    )
    solution_count = _safe_solution_count(results)
    loaded_solution = False
    load_exc = None
    if solution_count > 0:
        try:
            m.solutions.load_from(results)
            loaded_solution = True
        except Exception as e:
            load_exc = e

    try:
        obj_val = float(value(m.obj))
    except Exception:
        obj_val = float("nan")
    is_acc = _ipopt_results_acceptable(results) if results is not None else False
    if (not loaded_solution) and ((not is_acc) or (not allow_suboptimal_extract)):
        details = []
        if solve_exc is not None:
            details.append("solve_exception={!r}".format(solve_exc))
        if load_exc is not None:
            details.append("load_exception={!r}".format(load_exc))
        details.append("solutions={}".format(solution_count))
        detail_str = ", ".join(details)
        print(
            "离线求解未得到可读解 (IPOPT): status={}, termination={}, {}".format(
                status_str, term_str, detail_str
            )
        )
        raise RuntimeError(
            "offline_OPF_efficiency_ipopt: 无可用解 (status={}, termination={}, {}).".format(
                status_str, term_str, detail_str
            )
        )

    result = extract_offline_solution_from_ipopt_values(
        params,
        DFs,
        dfs_noStop,
        horizon=horizon,
        schedule_start=current_t,
        soc_0=soc_0,
        v=v,
        soc=soc,
        p_b=p_b,
        p_ch=p_ch,
        p_disch=p_disch,
        p_g=p_g,
        p_in=p_in,
        p_brake=p_brake,
    )
    if plot:
        result["SOCs"].plot(figsize=(20, 6))
        plt.show()

    print(
        "建模耗时: {} s\n求解耗时: {} s\n".format(
            time_model - time_df_read, time_solve - time_model
        )
    )
    result["_solve_info"] = {
        "status": status_str,
        "termination_condition": term_str,
        "acceptable": bool(is_acc),
        "solution_count": int(solution_count),
        "solution_loaded": bool(loaded_solution),
        "objective_value": obj_val,
        "max_cpu_time_sec": int(time_limit_sec),
        "max_iter": int(_mi_base),
    }
    if solve_exc is not None:
        result["_solve_info"]["solve_exception"] = repr(solve_exc)
    if load_exc is not None:
        result["_solve_info"]["load_exception"] = repr(load_exc)
    if path:
        result["_solve_info"].update(_parse_last_ipopt_iter_from_log(str(path)))

    return result
