#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
在同一套数据上依次运行（与 ``log_mixed.py`` 流程一致，**仅离线 OPF 求解器改为 IPOPT**）：
  - 日前 (dayahead)
  - 实时耦合 realTime_OPF_efficiency_cplx → 潮流落盘
  - 实时解耦 realTime_OPF_decoupled → 潮流落盘
  - **此后**再离线基准 ``offline_OPF_efficiency_ipopt`` → 潮流落盘（避免未跑完实时就占用机器做超长离线求解）。

各路径 ``power_flow_onlineDisp`` 结果写入对应 ``*/powerflow/``。

求解与成本（读代码前必读）：
  * **日前** ``dayAhead_OPF_efficiency_avg``：Gurobi，粗粒度 ``DAYAHEAD_SEC``。
  * **实时 cplx** ``realTime_OPF_efficiency_cplx``：滚动 horizon + Gurobi（线性/非线性子问题，带 MIPGap/TimeLimit）。
  * **实时 dec** ``realTime_OPF_decoupled``：解耦实时形式（同上仓库内实现）。
  * **离线** ``offline_OPF_efficiency_ipopt``：全时段单次 **IPOPT（Pyomo）**，数学模型与 Gurobi 版 ``offline_OPF_efficiency_org`` 相同。
  * **summary 里的成本**是 ``power_flow_onlineDisp`` 复现后的 **潮流 p_ins × 电价**，不是 OPF 目标函数值。
  * **电压盒**：**离线 OPF** 与 **实时 cplx** 使用 ``Params`` 默认 ``v_tss ∈ [1.2, E]``（与 ``log18_newFunc`` 未改 ``par.v_tss`` 时一致；``soc`` 仍可为便于实验单独设置）；**仅实时 decoupled** 为 ``[1, 2]``。**潮流** 用 ``par_relax``（与 newFunc 脚本中 ``v_tss``/``v_train`` 上界 2 对齐）。
  * **约束检查**（``power_flow_checkOnce``）：各路径传入与其 OPF 相同的 ``Params``（离线 ``par``、cplx ``par_cplx``、dec ``par_dec``），检查牵引/机车电压、电池功率、潮流残差等；与潮流求解用的宽 ``par_relax`` 分离，避免「优化盒」与「检验盒」混用。
  * **成本步长**：三者同一 ``n_cost=min(len(p_ins), …)`` 汇总。
  * **再生能量**：``summary.regen`` **仅含** **离线 OPF** 与 **实时耦合 cplx**——运行图机车 ``P<0`` 总量 + 二者 ``p_bras`` 站侧耗散、再利用、利用率（日前/实时解耦不写入，避免与运行图混账）。
  * 可选 ``--offline-opf-v-tss-max`` **仅覆盖离线** OPF 上界（一般不必用）。

结果根目录结构（--result-dir）::

    <result_dir>/
├── simulation.log          # 若使用 setup_logger
├── PV_Price.csv            # 根目录保留一份总览（可选）
├── dayahead/
├── realtime_cplx/
│   ├── *.csv               # OPF 实时输出
│   └── powerflow/          # 潮流复现
├── realtime_decoupled/
│   ├── *.csv
│   └── powerflow/
├── opf_failure_dumps/     # 实时 cplx/dec 不可行或无可读解时落盘（LP/ILP、PV、DFs、Ys 等）
└── offline/
    ├── *.csv
    ├── checkpoints/     # 仅当 ``--checkpoint-iter-chunk`` >0：latest、best_so_far、seg_*（见 log_reconstruct_offline）
    ├── recordDF.csv      # 约束检查逐时结果（与 OPF 参数 par 一致）
    └── powerflow/

用法示例::

    python log_mixed_ipopt.py --result-dir ./experiments/mixed_ipopt/log_mixed_ipopt_run1
    python log_mixed_ipopt.py --result-dir /path/to/out --horizon-hours 18
    python log_mixed_ipopt.py --offline-time-limit-hours 24 --ipopt-max-iter 500000
    python log_mixed_ipopt.py --no-offline-snapshot-nl   # 超大规模跳过快照内 offline_org.nl
    python log_mixed_ipopt.py --checkpoint-iter-chunk 300 --allow-suboptimal-checkpoint \\
        --offline-weight-p-in 0.0001 --cplx-weight-track 600
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import shutil
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from MyProcess import Process
from Funcs.LD.loadDistribute import loadDistribute
from Funcs.OPF.efficiencyOPF.dayAheadEfficiencyOPF import dayAhead_OPF_efficiency_avg as _da_l1
from Funcs.OPF.efficiencyOPF.dayAheadEfficiencyOPF_binary import dayAhead_OPF_efficiency_avg as _da_bin
from Funcs.OPF.efficiencyOPF.offlineEfficiencyOPF import offline_OPF_efficiency_org
from Funcs.OPF.efficiencyOPF.offlineEfficiencyOPF_ipopt import (
    DEFAULT_IPOPT_MAX_ITER,
    build_offline_ipopt_warm_start_from_realtime_cplx,
    offline_OPF_efficiency_ipopt,
)
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from realTimeEfficiencyOPF_bin import realTime_OPF_efficiency_cplx
from Funcs.OPF.efficiencyOPF.realTimeEfficiencyOPF_decoupled import realTime_OPF_decoupled
from Funcs.PF.power_flow_check import power_flow_checkOnce
from Funcs.PF.power_flow_onlineDisp import power_flow_onlineDisp
from Funcs.controlParams import Params
from Funcs.utils.SOCInterpolate import SOCInterpolate
from Funcs.utils.addPVNoise import add_multiplicative_noise
from Funcs.utils.dataColumnIndexRename import dataColumnIndexRename
from Funcs.utils.setup_logger import setup_logger
from Funcs.utils.repo_paths import REPO_ROOT, repo_path
from log_solve_offline import save_opf_checkpoint_dir

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", lambda x: "%.6f" % x)
np.set_printoptions(
    precision=4, suppress=True, threshold=80, edgeitems=10, linewidth=200
)

# ---------------------------------------------------------------------------
# 路径与常量（相对仓库根目录，见 Funcs.utils.repo_paths
# ---------------------------------------------------------------------------
DEFAULT_TRACTION_CSV = repo_path(
    "Funcs", "TractionDataCreate", "dataset", "oneDay_biStart_4m42s_noised.csv"
)
DEFAULT_LOAD_AVG_CSV = repo_path("Data", "load_avg", "PF_org_load_avg", "PF_18h.csv")
SEED_DEFAULT = 15
PV_NOISE_LEVEL = 0.0
# 历史 newFunc 默认噪声强度是 0.05；当前敏感性默认使用准确实际 PV。
# 与 dayAheadVSoffline10_18h_newFunc.py 中 ``apply(add_multiplicative_noise)`` 不显式传参时默认一致
PV_NOISE_SEED_BASE = 42
DAYAHEAD_SEC = 30


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def ensure_subdirs(root: Path, *names: str) -> dict[str, Path]:
    out = {}
    for n in names:
        p = root / n
        p.mkdir(parents=True, exist_ok=True)
        out[n] = p
    return out


def save_opf_dict(data: dict, out_dir: Path) -> None:
    for key, df in data.items():
        if isinstance(df, pd.DataFrame):
            df.to_csv(out_dir / f"{key}.csv")


def load_dataframe_dict(data_dir: Path) -> dict:
    out: dict = {}
    for csv_path in sorted(data_dir.glob("*.csv")):
        out[csv_path.stem] = pd.read_csv(csv_path, index_col=0)
    return out


def validate_offline_only_realtime_outputs(
    online_cplx: dict,
    online_dec: dict,
    pf_cplx: dict,
    pf_dec: dict,
) -> None:
    """Validate persisted realtime outputs needed before offline-only resumes."""
    required = (
        ("realtime_cplx", online_cplx, "p_ins"),
        ("realtime_decoupled", online_dec, "p_in_up"),
        ("realtime_cplx/powerflow", pf_cplx, "p_ins"),
        ("realtime_decoupled/powerflow", pf_dec, "p_ins"),
    )
    for label, data, key in required:
        if key not in data:
            raise FileNotFoundError(f"offline-only requires existing {label}/{key}.csv")


def _float_or_nan(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _breakthrough_key(info: dict, constr_tol: float, dual_tol: float):
    """与 ``log_reconstruct_offline`` / ``log_solve_offline_ipopt`` 一致：分段 checkpoint 选优键。"""
    inf_pr = _float_or_nan(info.get("inf_pr"))
    inf_du = _float_or_nan(info.get("inf_du"))
    acceptable = bool(info.get("acceptable", False))
    if np.isfinite(inf_pr) and np.isfinite(inf_du):
        feasible_by_tol = (inf_pr <= float(constr_tol)) and (inf_du <= float(dual_tol))
    else:
        feasible_by_tol = False
    tier = 2 if feasible_by_tol else (1 if acceptable else 0)
    if np.isfinite(inf_pr) and np.isfinite(inf_du) and constr_tol > 0 and dual_tol > 0:
        residual_score = -max(inf_pr / constr_tol, inf_du / dual_tol)
    else:
        residual_score = -float("inf")
    obj = _float_or_nan(info.get("objective_value", info.get("objective_from_log")))
    obj_score = -obj if np.isfinite(obj) else -float("inf")
    return (tier, residual_score, obj_score)


def _collect_realtime_weights(par: Params) -> dict:
    keys = (
        "realTime_weight_p_in",
        "realTime_weight_L1",
        "realTime_weight_track",
        "realTime_weight_brake",
        "realTime_weight_pin_quad",
    )
    out = {}
    for k in keys:
        if hasattr(par, k):
            out[k] = float(getattr(par, k))
    return out


def apply_optional_stage_weights(par: Params, args: argparse.Namespace, stage: str) -> None:
    """``stage`` 为 ``cplx`` / ``dec`` / ``offline``，对应 CLI ``--{stage}-weight-*``；仅非 None 时覆盖。"""
    mapping = (
        ("weight_p_in", "realTime_weight_p_in"),
        ("weight_l1", "realTime_weight_L1"),
        ("weight_track", "realTime_weight_track"),
        ("weight_brake", "realTime_weight_brake"),
        ("weight_pin_quad", "realTime_weight_pin_quad"),
    )
    for short, attr in mapping:
        val = getattr(args, f"{stage}_{short}", None)
        if val is not None:
            setattr(par, attr, float(val))


def _register_stage_weight_cli(parser: argparse.ArgumentParser, stage: str, desc: str) -> None:
    parser.add_argument(
        f"--{stage}-weight-p-in",
        type=float,
        default=None,
        metavar="W",
        help=f"{desc} 覆盖 Params.realTime_weight_p_in；缺省为脚本内置",
    )
    parser.add_argument(
        f"--{stage}-weight-l1",
        type=float,
        default=None,
        metavar="W",
        help=f"{desc} 覆盖 Params.realTime_weight_L1",
    )
    parser.add_argument(
        f"--{stage}-weight-track",
        type=float,
        default=None,
        metavar="W",
        help=f"{desc} 覆盖 Params.realTime_weight_track",
    )
    parser.add_argument(
        f"--{stage}-weight-brake",
        type=float,
        default=None,
        metavar="W",
        help=f"{desc} 覆盖 Params.realTime_weight_brake",
    )
    parser.add_argument(
        f"--{stage}-weight-pin-quad",
        type=float,
        default=None,
        metavar="W",
        help=f"{desc} 覆盖 Params.realTime_weight_pin_quad（解耦常用；cplx 一般不改）",
    )


def align_dataframe_format(data_dict: dict, horizon: int) -> None:
    """与 log_decoupled.py 一致：统一索引/列名，并补全 p_bras 长度。"""
    for _key, df in data_dict.items():
        if not isinstance(df, pd.DataFrame):
            continue
        df.index = df.index.astype(str)
        if len(df) > 0 and "H" in str(df.index[0]):
            df.index = df.index.map(
                lambda x: int(x.split("H")[1]) if "H" in x else int(x)
            )
        else:
            df.index = df.index.astype(int)

        new_cols = []
        for c in df.columns:
            c_str = str(c)
            if "_N" in c_str:
                new_cols.append(int(c_str.split("_N")[1]))
            else:
                new_cols.append(c)
        df.columns = new_cols

    if "p_bras" in data_dict and isinstance(data_dict["p_bras"], pd.DataFrame):
        df = data_dict["p_bras"]
        df["oldIndex"] = df.index
        join_by = pd.DataFrame(range(horizon), columns=["joinBy"])
        filled = df.join(join_by, on="oldIndex", how="right")
        filled.index = range(horizon)
        filled = filled.drop(columns=["oldIndex", "joinBy"]).fillna(0)
        data_dict["p_bras"] = filled


def apply_wide_par_relax_for_pf(par_relax: Params) -> None:
    """潮流数值可行域：与 dayAheadVSoffline10_18h_newFunc.py 中 parRelax（v_tss/v_train 上界 2）对齐。"""
    par_relax.p_g_max = 30
    par_relax.p_g_min = -30
    par_relax.p_b_max = 30
    par_relax.p_b_min = -30
    par_relax.p_ch_max = 30
    par_relax.p_ch_min = -30
    par_relax.p_disch_max = 30
    par_relax.p_disch_min = -30
    par_relax.p_in_max = 40
    par_relax.p_in_min = -40
    par_relax.v_tss_max = 2
    par_relax.v_tss_min = 1
    par_relax.v_train_max = 2
    par_relax.v_train_min = 1
    par_relax.p_brake_max = 5
    par_relax.p_brake_min = 0


def cost_compute(p_ins: pd.DataFrame, pv_price_noised: pd.DataFrame, delta_t: float):
    p_nonneg = (
        p_ins.astype("float").reset_index(drop=True).applymap(lambda x: max(x, 0))
    )
    price_s = pv_price_noised["PRICE"].reset_index(drop=True)
    df_cost = delta_t * price_s * p_nonneg.sum(axis=1)
    return float(df_cost.sum()), df_cost


def load_dayahead_pv_forecast_csv(
    path: Path,
    *,
    actual_pv_price: pd.DataFrame,
    params: Params,
    dayahead_sec: int,
) -> pd.DataFrame:
    """Load a one-column PV forecast CSV and shape it like day-ahead PV_Price.

    ``actual_pv_price`` has already been compressed from the full 05:00-23:00
    PV window to the current simulation horizon.  Day-ahead forecast CSVs must
    follow that same compressed time axis; taking the first ``horizon`` rows
    would incorrectly use only the early morning PV for short simulations.
    """
    forecast = pd.read_csv(path, parse_dates=["time"])
    if "Unnamed: 0" in forecast.columns:
        forecast = forecast.drop(columns=["Unnamed: 0"])
    if "time" not in forecast.columns:
        raise ValueError(f"day-ahead PV CSV must contain a time column: {path}")
    if "PV" not in forecast.columns:
        value_cols = [col for col in forecast.columns if col != "time"]
        if len(value_cols) != 1:
            raise ValueError(
                f"day-ahead PV CSV must contain PV or exactly one value column: {path}"
            )
        forecast = forecast.rename(columns={value_cols[0]: "PV"})

    forecast = forecast[["time", "PV"]].copy()
    forecast["time"] = pd.to_datetime(forecast["time"])
    forecast = forecast.sort_values("time").drop_duplicates("time", keep="first")
    forecast = forecast.set_index("time").between_time("5:00", "23:00")
    if forecast.empty:
        raise ValueError(f"day-ahead PV CSV has no rows in 05:00-23:00: {path}")

    if not isinstance(actual_pv_price.index, pd.DatetimeIndex):
        raise ValueError("actual_pv_price must be indexed by compressed datetime")
    compressed_index = actual_pv_price.index
    target_day = compressed_index.min().normalize()
    source_day = forecast.index.min().normalize()
    forecast.index = forecast.index + (target_day - source_day)
    forecast_compressed = (
        forecast.reindex(forecast.index.union(compressed_index))
        .interpolate(method="time")
        .reindex(compressed_index)
    )
    if forecast_compressed["PV"].isna().any():
        raise ValueError(
            f"day-ahead PV forecast cannot cover compressed PV index "
            f"{compressed_index.min()} to {compressed_index.max()}: {path}"
        )
    forecast_resampled = loadDistribute(forecast_compressed, dayahead_sec, params)

    result = pd.DataFrame(index=pd.RangeIndex(len(forecast_resampled)))
    for i in range(1, params.nums_Tss + 1):
        result[i] = forecast_resampled["PV"].to_numpy()
    if "PRICE" in actual_pv_price.columns:
        price_sched = loadDistribute(actual_pv_price[["PRICE"]].copy(), dayahead_sec, params)
        result["PRICE"] = price_sched["PRICE"].to_numpy()
    else:
        result["PRICE"] = 0.0
    return result


def train_regen_total_mwh(dfs: list, delta_t_s: float = 1.0) -> tuple[float, float]:
    """运行图机车再生：``class==0`` 且 ``P<0`` 视为向接触网注入的制动功率 (MW)。

    仅由牵引/运行图 ``DFs`` 决定，与日前/解耦等 OPF 是否含机车无关。
    每步 ``delta_t_s`` 与 ``DFs`` 一致（本流程 1 s）。返回 ``(MWh, MW·s)``。
    """
    e_mws = 0.0
    for df in dfs:
        sub = df[df["class"] == 0]
        if sub.empty:
            continue
        p = sub["P"].astype(float)
        neg = p[p < 0]
        if len(neg) > 0:
            e_mws += float((-neg).sum() * delta_t_s)
    return e_mws / 3600.0, e_mws


def p_bras_dissipated_mwh(
    p_bras_csv: Path,
    delta_t_per_row_s: float,
    *,
    max_rows: int | None = None,
) -> tuple[float, bool]:
    """某次 OPF 的牵引站电阻制动 ``P_brake`` (MW) 按行对站求和并乘步长 → 站侧耗散能量 (MWh)。

    与运行图机车再生是否可比取决于该 OPF 是否与机车潮流同一耦合（见 ``regen_block`` 说明）。
    返回 ``(MWh, 是否读到文件)``；缺文件 ``(nan, False)``。
    """
    if not p_bras_csv.is_file():
        return float("nan"), False
    df = pd.read_csv(p_bras_csv, index_col=0)
    num = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if max_rows is not None:
        num = num.iloc[:max_rows]
    row_tot = num.sum(axis=1).astype(float)
    e_mws = float(row_tot.sum() * delta_t_per_row_s)
    return e_mws / 3600.0, True


def run_power_flow(
    online_data: dict,
    par_relax: Params,
    prcs: Process,
    pv_price_noised: pd.DataFrame,
) -> dict:
    return power_flow_onlineDisp(
        online_data=online_data,
        params=par_relax,
        power_flow_horizon=len(online_data["p_gs"]),
        DFs=prcs.DFs,
        DFs_noStop=prcs.DFs_noStop,
        PV_Price=pv_price_noised,
        Ys=prcs.Ys,
        in_PV=True,
    )


def save_powerflow_csv(pf_dict: dict, pf_dir: Path) -> None:
    pf_dir.mkdir(parents=True, exist_ok=True)
    for k, v in pf_dict.items():
        if isinstance(v, pd.DataFrame):
            v.to_csv(pf_dir / f"{k}.csv")


def constraint_check_loop(
    pf_online: dict,
    prcs: Process,
    par: Params,
    logger: logging.Logger,
) -> tuple[int, pd.DataFrame]:
    """逐时刻约束检查。时刻取各 PF 字典内 DataFrame 索引的交集，避免 p_ins 与 p_gs/SOCs 等行长不一致或索引用错位用 range(len) 导致 KeyError。"""
    check_data = dataColumnIndexRename(pf_online)
    n_df = len(prcs.DFs)
    common: set[int] | None = None
    for v in check_data.values():
        if not isinstance(v, pd.DataFrame) or len(v.index) == 0:
            continue
        try:
            labels = {int(x) for x in v.index}
        except (TypeError, ValueError):
            continue
        common = labels if common is None else (common & labels)
    if not common:
        logger.warning("约束检查: 无可用公共时间索引，跳过")
        return 0, pd.DataFrame()
    times = sorted(t for t in common if 0 <= t < n_df)
    records = []
    error_cnt = 0
    for t in times:
        ok, res_df = power_flow_checkOnce(
            check_data,
            t,
            prcs.DFs,
            prcs.DFs_noStop,
            prcs.Ys,
            par,
            feasibleTol=0.00001,
        )
        records.append(res_df)
        if not ok:
            logger.warning("约束违反: Time Index %s", t)
            error_cnt += 1
    out_df = pd.concat(records) if records else pd.DataFrame()
    return error_cnt, out_df


def export_dayahead_filled(
    dayahead_data: dict,
    soc_int: pd.DataFrame,
    pv_price_sched: pd.DataFrame,
    load_avg_int: pd.DataFrame,
    par: Params,
    filled_dir: Path,
) -> None:
    """log.py 中与日前插值相关的派生功率，写入 dayahead/filled/。"""
    filled_dir.mkdir(parents=True, exist_ok=True)
    idx_cols = list(range(1, par.nums_Tss + 1))
    pv_only = pv_price_sched.drop(columns=["PRICE"])
    pv_only.columns = idx_cols
    load_avg_int.columns = idx_cols
    for df in dayahead_data.values():
        df.columns = idx_cols

    soc_int = soc_int.copy()
    soc_int.columns = idx_cols

    p_bs = (
        soc_int.iloc[1:, :].reset_index(drop=True)
        - soc_int.iloc[0 : len(soc_int) - 1, :].reset_index(drop=True)
    ) * (par.battery_max - par.battery_min) / 100
    p_ch = p_bs[p_bs > 0].fillna(0)
    p_disch = p_bs[p_bs < 0].fillna(0)

    p_bs_adj = p_bs.copy()
    p_bs_adj[p_bs_adj < 0] = p_bs_adj[p_bs_adj < 0] * par.battery_efficiency
    p_bs_adj[p_bs_adj > 0] = p_bs_adj[p_bs_adj > 0] / par.battery_efficiency
    p_gs = pv_only[p_bs.columns] - p_bs_adj

    filled = {
        "p_chs": p_ch,
        "p_dischs": p_disch,
        "p_bs": p_bs_adj,
        "p_gs": p_gs,
        "SOCs": soc_int,
    }
    for key, df in filled.items():
        df.to_csv(filled_dir / f"{key}.csv")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="混合实时：cplx + decoupled + 离线 IPOPT（与 log_mixed 流程一致）。"
    )
    parser.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="结果根目录；默认 <仓库>/experiments/mixed_ipopt/log_mixed_ipopt",
    )
    parser.add_argument(
        "--horizon-hours",
        type=float,
        default=18,
        help="offline_horizon（小时），默认 18",
    )
    parser.add_argument(
        "--battery-capacity-kwh",
        type=float,
        default=None,
        metavar="KWH",
        help="覆盖单站电池容量（kWh）；缺省 500。仅本副本使用。",
    )
    parser.add_argument(
        "--dayahead-mode",
        choices=["l1", "binary"],
        default="l1",
        help="day-ahead 模型：l1（默认）或 binary（互斥、纯成本）。仅本副本使用。",
    )
    parser.add_argument(
        "--dayahead-weight-p-in",
        type=float,
        default=20.0,
        metavar="W",
        help="day-ahead 购电权重（默认 20）。仅本扩展性副本使用。",
    )
    parser.add_argument(
        "--dayahead-weight-l1",
        type=float,
        default=7.0,
        metavar="W",
        help="day-ahead 吞吐(L1)权重（默认 7）。仅本扩展性副本使用。",
    )
    parser.add_argument(
        "--online-horizon",
        type=int,
        default=15,
        metavar="H",
        help="MPC 预测步数（默认 15，与生产一致）；扩展性副本专用。",
    )
    parser.add_argument(
        "--soc-ref-csv",
        default=None,
        help="用外部 CSV 覆盖日前 SOC 参考（行=时间，列=站）。仅本副本使用。",
    )
    parser.add_argument(
        "--rt-time-limit",
        type=float,
        default=1.0,
        help="实时 cplx 每个子问题的时间上限（秒），默认 1.0。仅本副本使用。",
    )
    parser.add_argument(
        "--rt-ch-interlock",
        choices=["soft", "binary"],
        default="soft",
        help="实时层充放互斥方式：soft=仅靠 L1 惩罚（原行为）；binary=0-1 硬约束。仅本副本使用。",
    )
    parser.add_argument(
        "--rt-track-bound",
        type=float,
        default=20.0,
        metavar="PCT",
        help="cplx 非线性段 SOC 跟踪误差界（百分点，默认 20，历史口径）。"
             "设为 200 与线性段一致，避免参考跟不上时模型直接不可行。仅本副本使用。",
    )
    parser.add_argument(
        "--tss-num",
        type=int,
        default=11,
        metavar="N",
        help="牵引站数量（默认 11，与生产脚本一致）；仅本扩展性副本使用。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_DEFAULT,
        help="随机种子：``load_PV_Price_different``、random/np；默认 15（与 log_decoupled / log18_decoupled_* 一致）。",
    )
    parser.add_argument(
        "--traction-csv",
        type=str,
        default=str(DEFAULT_TRACTION_CSV),
        help=(
            "日前预测牵引运行图 CSV，用于 day-ahead 侧 DFs/Ys；默认当前 active dataset。"
            "若未提供 --actual-traction-csv，也兼作 realtime/offline 实际运行图。"
        ),
    )
    parser.add_argument(
        "--actual-traction-csv",
        type=str,
        default=None,
        help=(
            "实际牵引运行图 CSV，用于 realtime/offline/PF 的 DFs/Ys。"
            "不传时沿用 --traction-csv，保持旧行为。"
        ),
    )
    parser.add_argument(
        "--load-avg-csv",
        type=str,
        default=str(DEFAULT_LOAD_AVG_CSV),
        help="日前 load_avg CSV；默认当前 18h 平均负荷输入。",
    )
    parser.add_argument(
        "--dayahead-pv-csv",
        type=str,
        default=None,
        help=(
            "日前 PV forecast CSV（time,PV）。提供后只替换 day-ahead OPF 的 PV，"
            "realtime/offline/PF 仍使用实际 PV。"
        ),
    )
    parser.add_argument(
        "--dayahead-sec",
        type=int,
        default=DAYAHEAD_SEC,
        metavar="S",
        help="日前 OPF 的负荷/PV 聚合步长（秒），默认 30；例如 60 表示 1 分钟。",
    )
    parser.add_argument(
        "--soc-interp",
        choices=["linear", "zoh"],
        default="linear",
        help="日前 SOC/p_in 参考轨迹的插值方式：linear（默认）或 zoh（零阶保持）。",
    )
    parser.add_argument(
        "--pv-noise-seed",
        type=int,
        default=None,
        metavar="S",
        help=(
            "PV 列乘性噪声的 seed_base；默认 42（对齐 newFunc 脚本）。"
            "要与 log_decoupled（如 log18_decoupled_0131）完全一致请设 **15**，并保留 ``--seed 15`` 与 ``--horizon-hours 18``。"
        ),
    )
    parser.add_argument(
        "--pv-noise-level",
        type=float,
        default=PV_NOISE_LEVEL,
        metavar="X",
        help="实际 PV 乘性噪声强度，默认 0；设 0 表示 realtime/offline 使用准确原始 PV。",
    )
    parser.add_argument(
        "--reuse-offline-dir",
        type=str,
        default=None,
        help=(
            "复用已有结果目录下的 offline/ 子目录，跳过本次 offline IPOPT 和 offline PF。"
            "用于实际牵引/PV 固定、只变日前预测的敏感性批量。"
        ),
    )
    parser.add_argument(
        "--stop-after-realtime",
        action="store_true",
        help="完成 day-ahead、realtime cplx/decoupled 及其 PF 后退出，不运行 offline。",
    )
    parser.add_argument(
        "--stop-after-cplx",
        action="store_true",
        help="完成 day-ahead、realtime cplx 及其 PF 后退出；不运行 decoupled/offline。",
    )
    parser.add_argument(
        "--dec-only",
        action="store_true",
        help="跳过 cplx，只跑 day-ahead + decoupled + PF；自动启用 --stop-after-realtime。",
    )
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="读取已落盘 realtime cplx/decoupled 及 PF 结果，只运行 offline 和最终汇总。",
    )
    parser.add_argument(
        "--offline-opf-v-tss-max",
        type=float,
        default=None,
        metavar="VMAX",
        help="覆盖离线 OPF 的 v_tss_max（默认 None 用 Params.E，且与 cplx 一致）。",
    )
    parser.add_argument(
        "--offline-time-limit-hours",
        type=float,
        default=3.0,
        metavar="H",
        help="离线 IPOPT 的 max_cpu_time（小时），默认 3（与 log_mixed 隐式 Gurobi TimeLimit 10800s 一致）。",
    )
    parser.add_argument(
        "--ipopt-max-iter",
        type=int,
        default=DEFAULT_IPOPT_MAX_ITER,
        metavar="N",
        help="IPOPT max_iter，默认 %(default)s；调试可改小。",
    )
    parser.add_argument(
        "--ipopt-tol",
        type=float,
        default=1e-3,
        help="IPOPT tol（终止阈值，默认 1e-3；大规模可适当放宽）。",
    )
    parser.add_argument(
        "--ipopt-acceptable-tol",
        type=float,
        default=1e-2,
        help="IPOPT acceptable_tol（默认 1e-2）。",
    )
    parser.add_argument(
        "--ipopt-constr-viol-tol",
        type=float,
        default=1e-2,
        help="IPOPT constr_viol_tol（默认 1e-2）。",
    )
    parser.add_argument(
        "--ipopt-dual-inf-tol",
        type=float,
        default=1.0,
        help="IPOPT dual_inf_tol（默认 1.0）。",
    )
    parser.add_argument(
        "--no-offline-snapshot-nl",
        action="store_true",
        help="不在 offline_snapshot 内写 offline_org.nl（默认会写，与 Gurobi 写 lp 对应）。",
    )
    parser.add_argument(
        "--offline-snapshot-only",
        action="store_true",
        help=(
            "只构建 offline 模型并写 offline_snapshot/offline_org.nl 与 offline_org.lp，"
            "随后退出；不调用 IPOPT/Gurobi 求解、不做 offline PF/summary。"
        ),
    )
    parser.add_argument(
        "--no-offline-realtime-warm-start",
        action="store_true",
        help="离线 IPOPT 不用 realtime_cplx 轨迹构造初值（默认使用：电压+互斥充放+PV 平衡+p_in+SOC 前推）。",
    )
    parser.add_argument(
        "--checkpoint-iter-chunk",
        type=int,
        default=0,
        metavar="N",
        help=">0 时离线 IPOPT 按每段 N 次迭代分段求解，并在 offline/checkpoints/ 落盘（与 log_reconstruct_offline 一致）。",
    )
    parser.add_argument(
        "--allow-suboptimal-checkpoint",
        action="store_true",
        help="分段模式下允许提取非最优中间点并写 checkpoint",
    )
    parser.add_argument(
        "--checkpoint-save-format",
        type=str,
        choices=("pickle", "csv", "both"),
        default="pickle",
        metavar="FMT",
        help="分段 checkpoint：pickle（默认）/ csv / both",
    )
    _register_stage_weight_cli(parser, "cplx", "实时耦合 cplx：")
    _register_stage_weight_cli(parser, "dec", "实时解耦 decoupled：")
    _register_stage_weight_cli(parser, "offline", "离线 IPOPT：")
    parser.add_argument(
        "--dec-is-penalty",
        action="store_true",
        help="解耦实时启用软约束惩罚模式（允许 p_in_up<0 与 vs>E 并在目标函数惩罚）。",
    )
    parser.add_argument(
        "--dec-penalty-pin-reverse-weight",
        type=float,
        default=None,
        metavar="W",
        help="覆盖 Params.realTime_weight_penalty_pin_reverse；仅 dec penalty 模式使用。",
    )
    parser.add_argument(
        "--dec-penalty-v-over-e-weight",
        type=float,
        default=None,
        metavar="W",
        help="覆盖 Params.realTime_weight_penalty_v_over_e；仅 dec penalty 模式使用。",
    )
    args = parser.parse_args()
    if args.dec_only:
        args.stop_after_realtime = True
    if args.dayahead_sec <= 0:
        parser.error("--dayahead-sec must be a positive integer")
    dayahead_sec = int(args.dayahead_sec)
    pv_noise_seed_base = (
        args.pv_noise_seed
        if args.pv_noise_seed is not None
        else PV_NOISE_SEED_BASE
    )

    result_root = (
        Path(args.result_dir).expanduser().resolve()
        if args.result_dir
        else REPO_ROOT / "experiments" / "mixed_ipopt" / "log_mixed_ipopt"
    )
    result_root.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(str(result_root), log_name="simulation.log")
    logger.info("结果目录: %s", result_root)
    logger.info(
        "种子: seed=%s | PV乘性噪声 level=%s seed_base=%s（--pv-noise-seed 缺省则用 %s）",
        args.seed,
        args.pv_noise_level,
        pv_noise_seed_base,
        PV_NOISE_SEED_BASE,
    )

    random.seed(args.seed)
    np.random.seed(args.seed)

    # --- 参数与 Process ---
    par = Params()
    par.offline_horizon = int(args.horizon_hours * 60 * 60)
    par.online_horizon = int(getattr(args, "online_horizon", 15))
    if int(getattr(args, "tss_num", 11)) != int(par.nums_Tss):
        par.nums_Tss = int(args.tss_num)
        logger.info("牵引站数量覆盖: %d", par.nums_Tss)

    prcs = Process(par)
    prcs.PV_Price = prcs.load_PV_Price_different(different=False, seed=args.seed)
    prcs.PV_Price = prcs.PV_Price.set_index("time").between_time("5:00", "23:00")
    _n_pv = len(prcs.PV_Price)
    _rs_sec = _n_pv // par.offline_horizon
    off_sec = max(1, _rs_sec)
    if _rs_sec < 1:
        logger.warning(
            "PV 重采样: len(PV)=%d < offline_horizon=%d，若仍用 0S 会报错；已改用 1S 重采样",
            _n_pv,
            par.offline_horizon,
        )
    logger.info("PV 重采样步长: %d s（len(PV)=%d, offline_horizon=%d）", off_sec, _n_pv, par.offline_horizon)
    prcs.PV_Price = prcs.PV_Price.resample(f"{off_sec}S").mean()

    traction_csv = Path(args.traction_csv).expanduser().resolve()
    actual_traction_csv = (
        Path(args.actual_traction_csv).expanduser().resolve()
        if args.actual_traction_csv
        else traction_csv
    )
    load_avg_csv = Path(args.load_avg_csv).expanduser().resolve()
    dayahead_pv_csv = (
        Path(args.dayahead_pv_csv).expanduser().resolve()
        if args.dayahead_pv_csv
        else None
    )
    logger.info("日前预测牵引运行图 CSV: %s", traction_csv)
    logger.info("实际 realtime/offline 牵引运行图 CSV: %s", actual_traction_csv)
    logger.info("日前 load_avg CSV: %s", load_avg_csv)
    logger.info("日前 PV forecast CSV: %s", dayahead_pv_csv or "<actual PV aggregate>")
    prcs.params.address_DF = str(traction_csv)
    logger.info("计算 day-ahead DFs / Ys ...")
    prcs.compute_DFs()
    prcs.compute_Ys_cached()

    par.battery_max_kwh = 500
    par.battery_max = par.battery_max_kwh * 3.6
    if getattr(args, "battery_capacity_kwh", None) is not None:
        par.battery_max_kwh = float(args.battery_capacity_kwh)
        par.battery_max = par.battery_max_kwh * 3.6
        logger.info("电池容量覆盖: %.1f kWh/站", par.battery_max_kwh)
    par.battery_min = 0
    par.p_b_max = 10
    par.p_b_min = -10
    par.p_g_max = 10
    par.p_g_min = -10
    par.p_ch_max = 3
    par.p_ch_min = 0
    par.p_disch_max = 0
    par.p_disch_min = -3
    par.p_brake_max = 5
    par.p_brake_min = 0
    par.soc_min = 0
    par.soc_max = 100
    # 日前 / 离线 / cplx：牵引电压用 Params 默认 [v_tss_min, v_tss_max]=[1.2, E]（与 log18_newFunc 未改 par.v_tss 时一致）；
    # decoupled 仍在 par_dec 中放宽到 [1, 2]。

    par_online_tpl = copy.deepcopy(par)
    par_online_tpl.soc_min = 0
    par_online_tpl.soc_max = 100

    par_relax = copy.deepcopy(par)
    par_relax.soc_min = 0
    par_relax.soc_max = 100
    par_relax.p_in_min = -30
    par_relax.p_in_max = 30
    par_relax.v_tss_max = 1.85
    par_relax.v_tss_min = 1.2

    dirs = ensure_subdirs(
        result_root,
        "dayahead",
        "realtime_cplx",
        "realtime_decoupled",
        "offline",
    )
    pf_cplx_dir = dirs["realtime_cplx"] / "powerflow"
    pf_dec_dir = dirs["realtime_decoupled"] / "powerflow"
    pf_off_dir = dirs["offline"] / "powerflow"

    opf_failure_dumps = result_root / "opf_failure_dumps"
    opf_failure_dumps.mkdir(parents=True, exist_ok=True)
    logger.info("实时 OPF 异常现场目录: %s", opf_failure_dumps)

    # --- PV：原始 + 加噪（同一套给两条实时与离线） ---
    ax0 = prcs.PV_Price.plot(figsize=(15, 2), title="PV and Price")
    ax0.figure.savefig(result_root / "PV_Price.pdf")
    plt.close(ax0.figure)
    prcs.PV_Price.to_csv(result_root / "PV_Price.csv")

    pv_noised = copy.deepcopy(prcs.PV_Price)
    cols_noise = list(range(1, prcs.params.nums_Tss + 1))
    pv_noise_level = float(args.pv_noise_level)
    if pv_noise_level > 0:
        pv_noised[cols_noise] = pv_noised[cols_noise].apply(
            lambda s, _sb=pv_noise_seed_base, _nl=pv_noise_level: add_multiplicative_noise(
                s, noise_level=_nl, seed_base=_sb
            )
        )
    else:
        logger.info("PV 乘性噪声关闭：realtime/offline/PF 使用准确实际 PV")
    ax1 = pv_noised.plot(figsize=(15, 2), title="PV and Price Noised")
    ax1.figure.savefig(result_root / "PV_Price_Noised.pdf")
    plt.close(ax1.figure)
    pv_noised.to_csv(result_root / "PV_Price_Noised.csv")

    # --- Stage 1：日前 ---
    logger.info(">>> Stage 1: dayahead <<<")
    logger.info("日前聚合步长 DAYAHEAD_SEC=%s 秒", dayahead_sec)
    par.realTime_weight_brake = 0
    par.realTime_weight_p_in = float(getattr(args, "dayahead_weight_p_in", 20.0))
    par.realTime_weight_L1 = float(getattr(args, "dayahead_weight_l1", 7.0))
    par.realTime_weight_track = 100

    prcs.load_avg = pd.read_csv(load_avg_csv).iloc[
        : prcs.params.offline_horizon, :
    ]
    prcs.load_avg = loadDistribute(prcs.load_avg, dayahead_sec, prcs.params)
    if "Unnamed: 0" in prcs.load_avg.columns:
        prcs.load_avg = prcs.load_avg.drop(columns=["Unnamed: 0"])
    prcs.load_avg.columns = [f"N{i}" for i in range(1, prcs.params.nums_Tss + 1)]
    prcs.load_avg = prcs.load_avg.apply(lambda x: round(x, 6))

    if dayahead_pv_csv is not None:
        prcs_pv_sched = load_dayahead_pv_forecast_csv(
            dayahead_pv_csv,
            actual_pv_price=prcs.PV_Price,
            params=prcs.params,
            dayahead_sec=dayahead_sec,
        )
    else:
        prcs_pv_sched = loadDistribute(prcs.PV_Price.copy(), dayahead_sec, prcs.params)
    prcs_pv_sched.to_csv(result_root / "dayAhead_PV_Price.csv")
    ax_da = prcs_pv_sched.plot(figsize=(15, 2), title="DayAhead PV & Price")
    ax_da.figure.savefig(result_root / "dayAhead_PV_Price.pdf")
    plt.close(ax_da.figure)
    prcs_pv_sched = prcs_pv_sched.reset_index(drop=True)

    _da_fn = _da_bin if getattr(args, 'dayahead_mode', 'l1') == 'binary' else _da_l1
    dayahead_data = _da_fn(
        schedule_start=0,
        schedule_horizon=len(prcs.load_avg),
        load_avg=prcs.load_avg,
        params=par,
        in_PV=True,
        delta_t=dayahead_sec,
        PV_Price=prcs_pv_sched,
        path=str(dirs["dayahead"] / "dayAhead_solve.log"),
    )

    soc_ref = SOCInterpolate(
        dayahead_data["SOCs"],
        dayahead_sec,
        prcs.params.offline_horizon,
        prcs.params.nums_Tss,
        method=args.soc_interp,
    )
    p_in_ref = SOCInterpolate(
        dayahead_data["p_ins"],
        dayahead_sec,
        prcs.params.offline_horizon,
        prcs.params.nums_Tss,
        method=args.soc_interp,
    )
    logger.info("SOC/p_in 参考插值方式: %s", args.soc_interp)

    if getattr(args, "soc_ref_csv", None):
        _ref = pd.read_csv(args.soc_ref_csv)
        _cols = [c for c in _ref.columns
                 if str(c).lower() not in ("index", "unnamed: 0") and not str(c).startswith("Unnamed")]
        _arr = _ref[_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        _n = prcs.params.offline_horizon + 1
        _t0 = np.linspace(0, 1, _arr.shape[0])
        _t1 = np.linspace(0, 1, _n)
        _out = np.stack([np.interp(_t1, _t0, _arr[:, k]) for k in range(_arr.shape[1])], axis=1)
        soc_ref = pd.DataFrame(_out)
        logger.info("SOC 参考被外部 CSV 覆盖: %s (%d 行 -> %d 行)", args.soc_ref_csv, _arr.shape[0], _n)

    ax_soc = dayahead_data["SOCs"].plot(figsize=(15, 2), title="DayAhead SOC")
    ax_soc.figure.savefig(result_root / "dayahead_soc.pdf")
    plt.close(ax_soc.figure)

    save_opf_dict(dayahead_data, dirs["dayahead"])

    export_dayahead_filled(
        dayahead_data,
        soc_ref,
        prcs_pv_sched,
        prcs.load_avg,
        par,
        dirs["dayahead"] / "filled",
    )

    idx_cols = list(range(1, prcs.params.nums_Tss + 1))
    soc_ref.columns = idx_cols
    p_in_ref.columns = idx_cols
    if actual_traction_csv != traction_csv:
        logger.info("切换到实际运行图并重新计算 realtime/offline DFs / Ys ...")
        prcs.params.address_DF = str(actual_traction_csv)
        prcs.compute_DFs()
        prcs.compute_Ys_cached()
    else:
        logger.info("realtime/offline 沿用 day-ahead 运行图 DFs / Ys")
    # 与 log_decoupled 一致：在线阶段使用无索引的 PV 矩阵
    pv_noised = pv_noised.reset_index(drop=True)

    # --- 在线参数：两条算法可保留各自常用权重，输入轨迹相同 ---
    par_cplx = copy.deepcopy(par_online_tpl)
    par_cplx.realTime_track_soc_bound = float(getattr(args, "rt_track_bound", 20.0))
    par_cplx.rt_ch_interlock = str(getattr(args, "rt_ch_interlock", "soft"))
    logger.info("实时充放互斥方式: %s", par_cplx.rt_ch_interlock)
    logger.info("cplx 非线性段 SOC 跟踪误差界: ±%.1f 百分点", par_cplx.realTime_track_soc_bound)
    par_cplx.realTime_weight_p_in = 50
    par_cplx.realTime_weight_L1 = 20
    par_cplx.realTime_weight_track = 40
    par_cplx.realTime_weight_brake = 300
    apply_optional_stage_weights(par_cplx, args, "cplx")
    logger.info("cplx 目标权重(生效): %s", _collect_realtime_weights(par_cplx))
    _rt_tl = float(getattr(args, "rt_time_limit", 1.0))
    par_cplx.onlineLinearGpParams = {
        "OutputFlag": 0,
        "MIPGap": 0.1,
        "TimeLimit": 1,
        "Threads": 1,
    }
    par_cplx.onlineNonlinearGpParams = {
        "OutputFlag": 0,
        "NonConvex": 2,
        "MIPGap": 0.1,
        "TimeLimit": 1,
        "Threads": 1,
    }

    par_cplx.rt_step_budget = _rt_tl
    par_cplx.onlineLinearGpParams["TimeLimit"] = _rt_tl
    par_cplx.onlineNonlinearGpParams["TimeLimit"] = _rt_tl
    logger.info("实时 cplx 求解时间上限: %.2f s", _rt_tl)

    # 解耦在线段与 log_decoupled.py 中 parOnline 对齐：
    # realTime 权重与 pin_quad 见该脚本 215–219 行；v_tss∈[1,2] 继承自其基态 par（103 行）。
    # 注意：log_decoupled 的日前在 v_tss∈[1,2]、L1=2 下求解；本脚本日前与 newFunc 对齐为 v_tss∈[1.2,E]、L1=7，
    # 故 soc_ref/p_in_ref 与单独跑 log_decoupled 时不同。PV 乘性噪声默认 seed_base=42（newFunc）；与 0131 对齐用 --pv-noise-seed 15。
    par_dec = copy.deepcopy(par_online_tpl)
    par_dec.realTime_weight_p_in = 50
    par_dec.realTime_weight_L1 = 20
    par_dec.realTime_weight_track = 40
    par_dec.realTime_weight_brake = 300
    par_dec.realTime_weight_pin_quad = 0
    par_dec.onlineLinearGpParams = dict(par_cplx.onlineLinearGpParams)
    par_dec.onlineNonlinearGpParams = dict(par_cplx.onlineNonlinearGpParams)
    par_dec.v_tss_min = 1
    par_dec.v_tss_max = 2
    par_dec.realTime_decoupled_is_penalty = bool(args.dec_is_penalty)
    if args.dec_penalty_pin_reverse_weight is not None:
        par_dec.realTime_weight_penalty_pin_reverse = float(args.dec_penalty_pin_reverse_weight)
    if args.dec_penalty_v_over_e_weight is not None:
        par_dec.realTime_weight_penalty_v_over_e = float(args.dec_penalty_v_over_e_weight)
    apply_optional_stage_weights(par_dec, args, "dec")
    logger.info(
        "decoupled penalty mode: %s | pin_reverse_weight=%s | v_over_e_weight=%s",
        par_dec.realTime_decoupled_is_penalty,
        getattr(par_dec, "realTime_weight_penalty_pin_reverse", None),
        getattr(par_dec, "realTime_weight_penalty_v_over_e", None),
    )
    logger.info("decoupled 目标权重(生效): %s", _collect_realtime_weights(par_dec))
    logger.info(
        "OPF 电压: cplx/离线 v_tss [%.4f, %.4f]；decoupled v_tss [1, 2]",
        par_cplx.v_tss_min,
        par_cplx.v_tss_max,
    )

    soc_cplx = soc_ref.copy()
    p_in_cplx = p_in_ref.copy()
    soc_dec = soc_ref.copy()
    p_in_dec = p_in_ref.copy()

    if args.offline_only:
        logger.info(">>> Stage 2: load existing realtime outputs (offline-only) <<<")
        online_cplx = load_dataframe_dict(dirs["realtime_cplx"])
        online_dec = load_dataframe_dict(dirs["realtime_decoupled"])
        pf_cplx = load_dataframe_dict(pf_cplx_dir)
        pf_dec = load_dataframe_dict(pf_dec_dir)
        validate_offline_only_realtime_outputs(online_cplx, online_dec, pf_cplx, pf_dec)
        pf_cplx["p_ins"] = pf_cplx["p_ins"].astype("float").reset_index(drop=True)
        pf_dec["p_ins"] = pf_dec["p_ins"].astype("float").reset_index(drop=True)
    else:
        if args.dec_only:
            logger.info(">>> Stage 2a skipped (--dec-only); running decoupled only <<<")
        else:
            # --- Stage 2a：实时 cplx ---
            logger.info(">>> Stage 2a: realtime_cplx <<<")
            online_cplx = realTime_OPF_efficiency_cplx(
                schedule_start=0,
                schedule_horizon=par_cplx.offline_horizon,
                realTime_horizon=par_cplx.online_horizon,
                DFs=prcs.DFs,
                DFs_noStop=prcs.DFs_noStop,
                PV_Price=pv_noised,
                Ys=prcs.Ys,
                SOCs=soc_cplx,
                p_ins=p_in_cplx,
                params=par_cplx,
                in_PV=True,
                failure_dump_root=str(opf_failure_dumps),
            )
            save_opf_dict(online_cplx, dirs["realtime_cplx"])
            ax2 = online_cplx["SOCs"].plot(figsize=(15, 2), title="Online SOC (cplx)")
            ax2.figure.savefig(dirs["realtime_cplx"] / "online_soc.pdf")
            plt.close(ax2.figure)

            logger.info(">>> Stage 2a (powerflow): realtime_cplx <<<")
            apply_wide_par_relax_for_pf(par_relax)
            cplx_pf_in = copy.deepcopy(online_cplx)
            align_dataframe_format(cplx_pf_in, par.offline_horizon)
            pf_cplx = run_power_flow(cplx_pf_in, par_relax, prcs, pv_noised)
            pf_cplx["p_ins"] = pf_cplx["p_ins"].astype("float").reset_index(drop=True)
            save_powerflow_csv(pf_cplx, pf_cplx_dir)
            if args.stop_after_cplx:
                write_json = {
                    "status": "cplx_complete",
                    "forecast_traction_csv": str(traction_csv),
                    "actual_traction_csv": str(actual_traction_csv),
                    "dayahead_load_avg_csv": str(load_avg_csv),
                    "dayahead_pv_csv": None if args.dayahead_pv_csv is None else str(args.dayahead_pv_csv),
                    "offline_horizon": int(par_cplx.offline_horizon),
                    "online_horizon": int(par_cplx.online_horizon),
                    "cplx_weight_track": float(par_cplx.realTime_weight_track),
                }
                (dirs["realtime_cplx"] / "cplx_stage.json").write_text(
                    json.dumps(write_json, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                logger.info("cplx 阶段完成，按 --stop-after-cplx 退出（不跑 decoupled）。")
                return



        # --- Stage 2b：实时 decoupled ---
        logger.info(">>> Stage 2b: realtime_decoupled <<<")
        online_dec = realTime_OPF_decoupled(
            schedule_start=0,
            schedule_horizon=par_dec.offline_horizon,
            realTime_horizon=par_dec.online_horizon,
            DFs=prcs.DFs,
            DFs_noStop=prcs.DFs_noStop,
            PV_Price=pv_noised,
            Ys=prcs.Ys,
            SOCs=soc_dec,
            p_ins=p_in_dec,
            params=par_dec,
            in_PV=True,
            failure_dump_root=str(opf_failure_dumps),
        )
        save_opf_dict(online_dec, dirs["realtime_decoupled"])
        ax3 = online_dec["SOCs"].plot(figsize=(15, 2), title="Online SOC (decoupled)")
        ax3.figure.savefig(dirs["realtime_decoupled"] / "online_soc.pdf")
        plt.close(ax3.figure)

        logger.info(">>> Stage 2b (powerflow): realtime_decoupled <<<")
        dec_pf_in = copy.deepcopy(online_dec)
        align_dataframe_format(dec_pf_in, par.offline_horizon)
        pf_dec = run_power_flow(dec_pf_in, par_relax, prcs, pv_noised)
        pf_dec["p_ins"] = pf_dec["p_ins"].astype("float").reset_index(drop=True)
        save_powerflow_csv(pf_dec, pf_dec_dir)
        if args.stop_after_realtime:
            write_json = {
                "status": "realtime_complete",
                "forecast_traction_csv": str(traction_csv),
                "actual_traction_csv": str(actual_traction_csv),
                "dayahead_load_avg_csv": str(load_avg_csv),
                "dayahead_pv_csv": str(dayahead_pv_csv) if dayahead_pv_csv else None,
                "offline_horizon": par.offline_horizon,
                "online_horizon": par.online_horizon,
            }
            with open(result_root / "realtime_stage.json", "w", encoding="utf-8") as f:
                json.dump(write_json, f, indent=2)
            logger.info("realtime 阶段完成，按 --stop-after-realtime 退出。")
            return

    # --- Stage 3：离线（仅在与两条实时 OPF + 潮流均完成后启动） ---
    logger.info(">>> Stage 3: offline <<<")
    # 离线权重对齐 log18_newFunc（仅改 offline，不影响两条 realtime）：
    # w_pin=20, w_L1=20, w_track=400, w_brake=80
    par.realTime_weight_p_in = 50
    par.realTime_weight_L1 = 20
    par.realTime_weight_brake = 300
    par.realTime_weight_track = 40
    apply_optional_stage_weights(par, args, "offline")
    logger.info("offline 目标权重(生效): %s", _collect_realtime_weights(par))
    if args.offline_opf_v_tss_max is not None:
        par.v_tss_min = 1.0
        par.v_tss_max = float(args.offline_opf_v_tss_max)
        logger.warning(
            "离线 OPF v_tss 覆盖为 [%.4f, %.4f]（cplx 仍为 [%.4f, %.4f]，已跳过二者一致性 assert）",
            par.v_tss_min,
            par.v_tss_max,
            par_cplx.v_tss_min,
            par_cplx.v_tss_max,
        )
    else:
        assert par.v_tss_max == par_cplx.v_tss_max and par.v_tss_min == par_cplx.v_tss_min, (
            "离线 / cplx 电压应保持一致"
        )

    offline_snapshot_dir = dirs["offline"] / "offline_snapshot"
    offline_snapshot_dir.mkdir(parents=True, exist_ok=True)
    _off_tl = max(1, int(round(float(args.offline_time_limit_hours) * 3600.0)))
    logger.info(
        "离线 OPF 快照目录（manifest/PV；可选 NL）: %s | IPOPT max_cpu_time=%ds max_iter=%s",
        offline_snapshot_dir,
        _off_tl,
        args.ipopt_max_iter,
    )

    reuse_offline_dir = (
        Path(args.reuse_offline_dir).expanduser().resolve()
        if args.reuse_offline_dir
        else None
    )
    warm_ipopt: dict | None = None
    ckpt_chunk = int(args.checkpoint_iter_chunk)
    ckpt_dir = dirs["offline"] / "checkpoints"

    if reuse_offline_dir is not None:
        if not reuse_offline_dir.is_dir():
            raise FileNotFoundError(f"reuse offline dir not found: {reuse_offline_dir}")
        src_offline = reuse_offline_dir / "offline" if (reuse_offline_dir / "offline").is_dir() else reuse_offline_dir
        src_pf = src_offline / "powerflow"
        if not (src_offline / "p_ins.csv").is_file():
            raise FileNotFoundError(f"reused offline OPF p_ins.csv not found: {src_offline}")
        if not (src_pf / "p_ins.csv").is_file():
            raise FileNotFoundError(f"reused offline PF p_ins.csv not found: {src_pf}")
        logger.info("复用 offline 结果，跳过本次 offline IPOPT/PF: %s", src_offline)
        shutil.copytree(src_offline, dirs["offline"], dirs_exist_ok=True)
        offline_resolved_by = "reused_offline_dir"
        offline_data = load_dataframe_dict(dirs["offline"])
        pf_off = load_dataframe_dict(pf_off_dir)
        pf_off["p_ins"] = pf_off["p_ins"].astype("float").reset_index(drop=True)
    else:
        warm_ipopt: dict | None = None
        if not args.no_offline_realtime_warm_start:
            warm_ipopt = build_offline_ipopt_warm_start_from_realtime_cplx(
                dirs["realtime_cplx"],
                schedule_start=0,
                horizon=int(par.offline_horizon),
                PV_Price=pv_noised,
                DFs_noStop_window=prcs.DFs_noStop[0 : int(par.offline_horizon)],
                params=par,
                logger=logger,
            )
            if warm_ipopt is None:
                logger.warning("未能从 realtime_cplx 构造 IPOPT 初值，将用求解器默认初值")
        else:
            logger.info("已跳过 realtime 初值（--no-offline-realtime-warm-start）")

        ipopt_opts = {
            "tol": float(args.ipopt_tol),
            "acceptable_tol": float(args.ipopt_acceptable_tol),
            "constr_viol_tol": float(args.ipopt_constr_viol_tol),
            "dual_inf_tol": float(args.ipopt_dual_inf_tol),
        }
        offline_log = str(dirs["offline"] / "offline_solve.log")
        snapshot_nl = not bool(args.no_offline_snapshot_nl)
        ckpt_chunk = int(args.checkpoint_iter_chunk)
        ckpt_dir = dirs["offline"] / "checkpoints"
        if ckpt_chunk > 0:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        ck_fmt = str(args.checkpoint_save_format)

        if args.offline_snapshot_only:
            if not snapshot_nl:
                raise ValueError("--offline-snapshot-only requires writing offline_org.nl; remove --no-offline-snapshot-nl")
            logger.info(">>> Stage 3(snapshot-only): write offline NL and Gurobi LP, skip solve <<<")
            offline_OPF_efficiency_ipopt(
                schedule_start=0,
                schedule_horizon=par.offline_horizon,
                DFs=prcs.DFs,
                DFs_noStop=prcs.DFs_noStop,
                Ys=prcs.Ys,
                params=par,
                in_PV=True,
                PV_Price=pv_noised,
                plot=False,
                path=offline_log,
                snapshot_dir=str(offline_snapshot_dir),
                time_limit_sec=_off_tl,
                warm_start=warm_ipopt,
                ipopt_max_iter=int(args.ipopt_max_iter),
                ipopt_options=ipopt_opts,
                snapshot_write_nl=True,
                snapshot_only=True,
                allow_suboptimal_extract=False,
                solve_logfile_append=False,
            )
            offline_OPF_efficiency_org(
                schedule_start=0,
                schedule_horizon=par.offline_horizon,
                DFs=prcs.DFs,
                DFs_noStop=prcs.DFs_noStop,
                Ys=prcs.Ys,
                params=par,
                in_PV=True,
                PV_Price=pv_noised,
                plot=False,
                path=str(dirs["offline"] / "offline_gurobi_snapshot.log"),
                snapshot_dir=str(offline_snapshot_dir),
                time_limit_sec=_off_tl,
                warm_start=None,
                snapshot_only=True,
            )
            marker = {
                "status": "offline_snapshot_complete",
                "offline_org_nl": str(offline_snapshot_dir / "offline_org.nl"),
                "offline_org_lp": str(offline_snapshot_dir / "offline_org.lp"),
                "forecast_traction_csv": str(traction_csv),
                "actual_traction_csv": str(actual_traction_csv),
                "dayahead_load_avg_csv": str(load_avg_csv),
                "dayahead_pv_csv": str(dayahead_pv_csv) if dayahead_pv_csv else None,
                "offline_horizon": par.offline_horizon,
                "online_horizon": par.online_horizon,
                "offline_snapshot_write_nl": True,
                "offline_realtime_warm_start_built": warm_ipopt is not None,
            }
            with open(result_root / "offline_snapshot_stage.json", "w", encoding="utf-8") as f:
                json.dump(marker, f, indent=2)
            logger.info(
                "offline snapshot 写入完成：NL=%s | LP=%s；按 --offline-snapshot-only 退出。",
                marker["offline_org_nl"],
                marker["offline_org_lp"],
            )
            return

        if ckpt_chunk > 0:
            offline_resolved_by = "ipopt_offline_chunked"
            logger.info(
                "离线分段 checkpoint: chunk_iter=%d total_max_iter=%d allow_suboptimal=%s save_format=%s -> %s",
                ckpt_chunk,
                int(args.ipopt_max_iter),
                bool(args.allow_suboptimal_checkpoint),
                ck_fmt,
                ckpt_dir,
            )
            iter_budget = int(args.ipopt_max_iter)
            done = 0
            seg = 0
            warm_seg = warm_ipopt
            best_info = None
            offline_data = None
            while done < iter_budget:
                seg += 1
                this_iter = min(ckpt_chunk, iter_budget - done)
                logger.info(
                    "离线分段 seg=%d, iter_chunk=%d, iter_done=%d/%d",
                    seg,
                    this_iter,
                    done,
                    iter_budget,
                )
                offline_data = offline_OPF_efficiency_ipopt(
                    schedule_start=0,
                    schedule_horizon=par.offline_horizon,
                    DFs=prcs.DFs,
                    DFs_noStop=prcs.DFs_noStop,
                    Ys=prcs.Ys,
                    params=par,
                    in_PV=True,
                    PV_Price=pv_noised,
                    plot=False,
                    path=offline_log,
                    snapshot_dir=str(offline_snapshot_dir),
                    time_limit_sec=_off_tl,
                    warm_start=warm_seg,
                    ipopt_max_iter=int(this_iter),
                    ipopt_options=ipopt_opts,
                    snapshot_write_nl=snapshot_nl and (seg == 1),
                    allow_suboptimal_extract=bool(args.allow_suboptimal_checkpoint),
                    solve_logfile_append=True,
                )
                done += this_iter
                info = offline_data.get("_solve_info", {}) if isinstance(offline_data, dict) else {}
                seg_path = ckpt_dir / f"seg_{seg:04d}_iter_{done:08d}"
                save_opf_checkpoint_dir(seg_path, offline_data, solve_info=info, fmt=ck_fmt)
                save_opf_checkpoint_dir(
                    ckpt_dir / "latest", offline_data, solve_info=info, fmt=ck_fmt
                )
                k_new = _breakthrough_key(
                    info,
                    constr_tol=float(args.ipopt_constr_viol_tol),
                    dual_tol=float(args.ipopt_dual_inf_tol),
                )
                k_old = (
                    _breakthrough_key(
                        best_info,
                        constr_tol=float(args.ipopt_constr_viol_tol),
                        dual_tol=float(args.ipopt_dual_inf_tol),
                    )
                    if isinstance(best_info, dict)
                    else None
                )
                if (k_old is None) or (k_new > k_old):
                    prev_best = dict(best_info) if isinstance(best_info, dict) else None
                    best_info = dict(info)
                    save_opf_checkpoint_dir(
                        ckpt_dir / "best_so_far",
                        offline_data,
                        solve_info=info,
                        fmt=ck_fmt,
                    )
                    logger.info(
                        "离线突破: seg=%d key=%s, obj=%s, inf_pr=%s, inf_du=%s",
                        seg,
                        k_new,
                        info.get("objective_value", info.get("objective_from_log")),
                        info.get("inf_pr"),
                        info.get("inf_du"),
                    )
                    huge = False
                    if k_old is None:
                        huge = True
                    else:
                        obj_new = _float_or_nan(
                            info.get("objective_value", info.get("objective_from_log"))
                        )
                        obj_old = _float_or_nan(
                            prev_best.get("objective_value", prev_best.get("objective_from_log"))
                        )
                        inf_pr_new = _float_or_nan(info.get("inf_pr"))
                        inf_pr_old = _float_or_nan(prev_best.get("inf_pr"))
                        inf_du_new = _float_or_nan(info.get("inf_du"))
                        inf_du_old = _float_or_nan(prev_best.get("inf_du"))
                        tier_jump = (k_new[0] - k_old[0]) >= 1
                        obj_drop_big = (
                            np.isfinite(obj_new)
                            and np.isfinite(obj_old)
                            and (obj_old - obj_new >= 2e4)
                        )
                        res_big = (
                            np.isfinite(inf_pr_new)
                            and np.isfinite(inf_pr_old)
                            and np.isfinite(inf_du_new)
                            and np.isfinite(inf_du_old)
                            and (inf_pr_new <= 0.6 * inf_pr_old)
                            and (inf_du_new <= 0.6 * inf_du_old)
                        )
                        huge = bool(tier_jump or (obj_drop_big and res_big))
                    if huge:
                        huge_root = ckpt_dir / "huge_breakthroughs"
                        huge_root.mkdir(parents=True, exist_ok=True)
                        huge_dir = huge_root / f"seg_{seg:04d}_iter_{done:08d}"
                        save_opf_checkpoint_dir(
                            huge_dir, offline_data, solve_info=info, fmt=ck_fmt
                        )
                        logger.info("离线巨大突破已留档: %s", huge_dir)
                warm_seg = offline_data
                tc = str(info.get("termination_condition", ""))
                if str(info.get("acceptable", False)).lower() == "true" and tc in (
                    "optimal",
                    "locallyOptimal",
                    "feasible",
                ):
                    logger.info("离线分段提前结束: seg=%d termination=%s", seg, tc)
                    break
        else:
            offline_resolved_by = "ipopt_offline_single"
            offline_data = offline_OPF_efficiency_ipopt(
                schedule_start=0,
                schedule_horizon=par.offline_horizon,
                DFs=prcs.DFs,
                DFs_noStop=prcs.DFs_noStop,
                Ys=prcs.Ys,
                params=par,
                in_PV=True,
                PV_Price=pv_noised,
                plot=False,
                path=offline_log,
                snapshot_dir=str(offline_snapshot_dir),
                time_limit_sec=_off_tl,
                ipopt_max_iter=int(args.ipopt_max_iter),
                ipopt_options=ipopt_opts,
                snapshot_write_nl=snapshot_nl,
                warm_start=warm_ipopt,
                allow_suboptimal_extract=False,
                solve_logfile_append=False,
            )
        save_opf_dict(offline_data, dirs["offline"])
        ax4 = offline_data["SOCs"].plot(figsize=(15, 2), title="Offline SOC")
        ax4.figure.savefig(dirs["offline"] / "offline_soc.pdf")
        plt.close(ax4.figure)

        logger.info(">>> Stage 4: power flow (offline) <<<")
        off_pf_in = copy.deepcopy(offline_data)
        align_dataframe_format(off_pf_in, par.offline_horizon)
        pf_off = run_power_flow(off_pf_in, par_relax, prcs, pv_noised)
        pf_off["p_ins"] = pf_off["p_ins"].astype("float").reset_index(drop=True)
        save_powerflow_csv(pf_off, pf_off_dir)

    # --- 成本（delta_t=1）：三者同一步数，避免 offline 截断 [:H-W] 与实时全长 混比
    n_cost = min(
        len(pf_off["p_ins"]),
        len(pf_cplx["p_ins"]),
        len(pf_dec["p_ins"]),
        len(pv_noised),
    )
    cost_off, _ = cost_compute(pf_off["p_ins"].iloc[:n_cost], pv_noised, 1.0)
    cost_cplx, _ = cost_compute(pf_cplx["p_ins"].iloc[:n_cost], pv_noised, 1.0)
    cost_dec, _ = cost_compute(pf_dec["p_ins"].iloc[:n_cost], pv_noised, 1.0)

    logger.info("成本(潮流 p_ins): offline=%.6f, cplx=%.6f, decoupled=%.6f", cost_off, cost_cplx, cost_dec)

    # --- 再生能量：仅统计「离线 + 实时耦合」（与运行图机车潮流同一耦合形式）---
    n_df = len(prcs.DFs)
    regen_mwh, regen_mws = train_regen_total_mwh(prcs.DFs, 1.0)
    dissip_off_mwh, ok_off = p_bras_dissipated_mwh(
        dirs["offline"] / "p_bras.csv", 1.0, max_rows=n_df
    )
    dissip_c_mwh, ok_c = p_bras_dissipated_mwh(
        dirs["realtime_cplx"] / "p_bras.csv", 1.0, max_rows=n_df
    )

    def _reuse_util(d_mwh: float) -> tuple[float | None, float | None]:
        if regen_mwh <= 1e-15 or not np.isfinite(d_mwh) or np.isnan(d_mwh):
            return None, None
        reused = float(regen_mwh - d_mwh)
        if reused < 0.0:
            reused = 0.0
        return reused, reused / regen_mwh

    ru_off, eta_off = _reuse_util(dissip_off_mwh) if ok_off else (None, None)
    ru_c, eta_c = _reuse_util(dissip_c_mwh) if ok_c else (None, None)

    regen_block: dict = {
        "train_braking_total_MWh": regen_mwh,
        "train_braking_total_MW_second": regen_mws,
        "note": "仅 offline_opf 与 realtime_cplx_opf：运行图机车再生 vs 站侧 p_bras；日前/解耦不纳入 summary.regen。",
        "offline_opf": {
            "p_bras_dissip_MWh": dissip_off_mwh if ok_off else None,
            "delta_t_row_s": 1.0,
            "reused_MWh": ru_off,
            "utilization_ratio": eta_off,
        },
        "realtime_cplx_opf": {
            "p_bras_dissip_MWh": dissip_c_mwh if ok_c else None,
            "delta_t_row_s": 1.0,
            "reused_MWh": ru_c,
            "utilization_ratio": eta_c,
        },
    }

    logger.info(
        "再生(运行图): 机车总 %.6f MWh | p_bras 离线=%s cplx=%s MWh",
        regen_mwh,
        f"{dissip_off_mwh:.6f}" if ok_off else "—",
        f"{dissip_c_mwh:.6f}" if ok_c else "—",
    )
    for label, eta in (("offline_opf", eta_off), ("realtime_cplx_opf", eta_c)):
        if eta is not None:
            logger.info("  %s 再生利用率(相对运行图总量) = %.4f", label, eta)

    # --- 约束检查（潮流用 par_relax 仅为数值可行；此处 params 须与各路径 OPF 一致） ---
    logger.info(">>> Stage 5: 约束检查 <<<")
    err_o, rec_o = constraint_check_loop(pf_off, prcs, par, logger)
    rec_o.to_csv(dirs["offline"] / "recordDF.csv", index=False)

    err_c, rec_c = constraint_check_loop(pf_cplx, prcs, par_cplx, logger)
    rec_c.to_csv(dirs["realtime_cplx"] / "recordDF.csv", index=False)

    err_d, rec_d = constraint_check_loop(pf_dec, prcs, par_dec, logger)
    rec_d.to_csv(dirs["realtime_decoupled"] / "recordDF.csv", index=False)

    summary = {
        "cost_offline_pf": cost_off,
        "cost_realtime_cplx_pf": cost_cplx,
        "cost_realtime_decoupled_pf": cost_dec,
        "cost_compare_horizon_steps": n_cost,
        "constraint_violations_offline_pf": err_o,
        "constraint_violations_realtime_cplx_pf": err_c,
        "constraint_violations_realtime_decoupled_pf": err_d,
        "offline_opf_solver": "ipopt_pyomo",
        "offline_ipopt_resolved_by": offline_resolved_by,
        "offline_ipopt_max_cpu_time_sec": _off_tl,
        "offline_ipopt_max_iter": int(args.ipopt_max_iter),
        "offline_ipopt_tol": float(args.ipopt_tol),
        "offline_ipopt_acceptable_tol": float(args.ipopt_acceptable_tol),
        "offline_ipopt_constr_viol_tol": float(args.ipopt_constr_viol_tol),
        "offline_ipopt_dual_inf_tol": float(args.ipopt_dual_inf_tol),
        "offline_checkpoint_iter_chunk": int(args.checkpoint_iter_chunk),
        "offline_checkpoint_allow_suboptimal": bool(args.allow_suboptimal_checkpoint),
        "offline_checkpoint_save_format": str(args.checkpoint_save_format),
        "offline_checkpoint_dir": str(ckpt_dir) if ckpt_chunk > 0 else None,
        "offline_reused": reuse_offline_dir is not None,
        "offline_reuse_dir": str(reuse_offline_dir) if reuse_offline_dir else None,
        "opf_objective_weights_cplx": _collect_realtime_weights(par_cplx),
        "opf_objective_weights_decoupled": _collect_realtime_weights(par_dec),
        "opf_objective_weights_offline": _collect_realtime_weights(par),
        "offline_snapshot_write_nl": not bool(args.no_offline_snapshot_nl),
        "offline_ipopt_realtime_warm_start_enabled": not bool(
            args.no_offline_realtime_warm_start
        ),
        "offline_ipopt_realtime_warm_start_built": warm_ipopt is not None,
        "offline_opf_v_tss_max": par.v_tss_max,
        "offline_opf_v_tss_min": par.v_tss_min,
        "cplx_opf_v_tss_max": par_cplx.v_tss_max,
        "cplx_opf_v_tss_min": par_cplx.v_tss_min,
        "decoupled_opf_v_tss_max": par_dec.v_tss_max,
        "decoupled_opf_v_tss_min": par_dec.v_tss_min,
        "seed": args.seed,
        "forecast_traction_csv": str(traction_csv),
        "actual_traction_csv": str(actual_traction_csv),
        "dayahead_load_avg_csv": str(load_avg_csv),
        "dayahead_pv_csv": str(dayahead_pv_csv) if dayahead_pv_csv else None,
        "offline_horizon": par.offline_horizon,
        "online_horizon": par.online_horizon,
        "regen": regen_block,
    }
    with open(result_root / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if err_o == 0:
        logger.info("offline: 无约束违反")
    else:
        logger.warning("offline: %d 个时刻违反约束", err_o)
    if err_c == 0:
        logger.info("realtime_cplx: 无约束违反")
    else:
        logger.warning("realtime_cplx: %d 个时刻违反约束", err_c)
    if err_d == 0:
        logger.info("realtime_decoupled: 无约束违反")
    else:
        logger.warning("realtime_decoupled: %d 个时刻违反约束", err_d)

    logger.info("全部完成。")


if __name__ == "__main__":
    main()
