#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   power_flow_org.py
@Time    :   2025/02/20 20:26:54
@Author  :   勾子瑭
'''

# here put the import lib
import time
import re
import numpy as np
import gurobipy as gp
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import clear_output
import copy


def _join_pf_state(checkData, checkTime, DFs, DFs_noStop, Y):
    """将 checkData 在 checkTime 上的断面 join 到拓扑 DataFrame（与 power_flow_checkOnce 一致）。"""
    tempData = copy.deepcopy(checkData)
    df = DFs[checkTime][
        ['name', 'class', 'P', 'location', 'stopping', 'upStop', 'downStop']
    ].copy()
    df_noStop = DFs_noStop[checkTime][
        ['name', 'class', 'P', 'location', 'stopping', 'upStop', 'downStop']
    ].copy()
    yMatrix = Y[checkTime]
    df['name'] = pd.to_numeric(df['name'], errors='coerce').astype(int)
    df_noStop['name'] = pd.to_numeric(df_noStop['name'], errors='coerce').astype(int)
    for key, value in tempData.items():
        value = value.loc[checkTime,:]
        # 统一 join 键类型，避免 int64(name) vs object(index) 报错
        idx = pd.to_numeric(pd.Index(value.index), errors='coerce')
        value.index = idx
        value = value[value.index.notna()]
        value.index = value.index.astype(int)
        value = value[~value.index.duplicated(keep='last')]
        value.name = key
        df = df.join(value, on='name')
        df_noStop = df_noStop.join(value, on='name')
    # 某些历史/精简日志未落全量列；对检查会访问到的列补默认值，避免 KeyError
    defaults = {
        'p_chs': 0.0,
        'p_dischs': 0.0,
        'p_bs': 0.0,
        'p_gs': 0.0,
        'p_bras': 0.0,
    }
    for col, dv in defaults.items():
        if col not in df.columns:
            df[col] = dv
        if col not in df_noStop.columns:
            df_noStop[col] = dv
    return df, df_noStop, yMatrix


def _p_adj_from_stop_trains(df_full: pd.DataFrame, row_tss: pd.Series) -> float:
    """牵引站 KCL 中停站车项：与 ``solve_single_PF`` / ``solve_single_PF_subs`` 的 ``p_adj`` 一致。"""
    p_adj = 0.0
    up_stop = row_tss["upStop"] if "upStop" in row_tss.index else 0
    down_stop = row_tss["downStop"] if "downStop" in row_tss.index else 0
    try:
        up = int(up_stop) if pd.notna(up_stop) else 0
    except (TypeError, ValueError):
        up = 0
    try:
        down = int(down_stop) if pd.notna(down_stop) else 0
    except (TypeError, ValueError):
        down = 0
    if up > 0:
        m = df_full.loc[df_full["name"] == up, "P"]
        if not m.empty:
            p_adj -= float(m.values[0])
    if down > 0 and down != up:
        m = df_full.loc[df_full["name"] == down, "P"]
        if not m.empty:
            p_adj -= float(m.values[0])
    return p_adj


def _train_pf_target_power(row: pd.Series) -> float:
    """机车潮流右侧：``P + p_bras`` 与 ``solve_single_PF_subs`` 中 ``q == P + p_brake`` 一致（无列则退化为 ``P``）。"""
    p_load = float(row["P"])
    if "p_bras" in row.index:
        val = row["p_bras"]
        if pd.notna(val):
            p_load += float(val)
    return p_load


def power_flow_violation_metrics_once(checkData, checkTime, DFs, DFs_noStop, Y, params, feasibleTol=0.1):
    """
    与 power_flow_checkOnce 同一套 join 与判据；各约束类在本时刻取「最严重节点」上的违反量。
    不等式：相对放宽盒边界的超出量（0 表示在盒内）；等式：绝对残差 |r|。
    """
    df, df_noStop, yMatrix = _join_pf_state(checkData, checkTime, DFs, DFs_noStop, Y)
    tol = feasibleTol
    vio = {}

    def vmax(idxs, fn_margin):
        ms = [fn_margin(i) for i in idxs]
        return float(max(ms)) if ms else 0.0

    tss_idx = [i for i in df.index if df.loc[i, 'class'] == 1]
    tr_idx = [i for i in df.index if df.loc[i, 'class'] == 0]

    vio['牵引站电压限值'] = vmax(
        tss_idx,
        lambda i: max(
            max(0.0, (params.v_tss_min - tol) - float(df.loc[i, 'vs'])),
            max(0.0, float(df.loc[i, 'vs']) - (params.v_tss_max + tol)),
        ),
    )
    vio['机车电压限值'] = vmax(
        tr_idx,
        lambda i: max(
            max(0.0, (params.v_train_min - tol) - float(df.loc[i, 'vs'])),
            max(0.0, float(df.loc[i, 'vs']) - (params.v_train_max + tol)),
        ),
    )
    vio['牵引站反向潮流'] = vmax(
        tss_idx,
        lambda i: max(0.0, -tol - float(df.loc[i, 'p_ins'])),
    )
    vio['电池充电限值'] = vmax(
        tss_idx,
        lambda i: max(
            max(0.0, -tol - float(df.loc[i, 'p_chs'])),
            max(0.0, float(df.loc[i, 'p_chs']) - (params.p_b_max + tol)),
        ),
    )
    vio['电池放电限值'] = vmax(
        tss_idx,
        lambda i: max(
            max(0.0, (params.p_b_min - tol) - float(df.loc[i, 'p_dischs'])),
            max(0.0, float(df.loc[i, 'p_dischs']) - tol),
        ),
    )
    vio['光伏->电池限值'] = vmax(
        tss_idx,
        lambda i: max(
            max(0.0, (params.p_b_min - tol) - float(df.loc[i, 'p_bs'])),
            max(0.0, float(df.loc[i, 'p_bs']) - (params.p_b_max + tol)),
        ),
    )
    vio['牵引站输出功率方程'] = vmax(
        tss_idx,
        lambda i: abs(
            params.E * (params.E - float(df.loc[i, 'vs'])) / params.Rs
            - float(df.loc[i, 'p_ins'])
        ),
    )

    def tss_pf_abs(i):
        lhs = -sum(
            yMatrix[i, j]
            * float(df_noStop.loc[i, 'vs'])
            * float(df_noStop.loc[j, 'vs'])
            for j in df_noStop.index
        )
        row = df_noStop.loc[i]
        rhs = (
            float(row['vs'])
            * (params.E - float(row['vs']))
            / params.Rs
            + float(row['p_gs'])
            + _p_adj_from_stop_trains(df, row)
        )
        return abs(lhs - rhs)

    tss_ns = [i for i in df_noStop.index if df_noStop.loc[i, 'class'] == 1]
    tr_ns = [i for i in df_noStop.index if df_noStop.loc[i, 'class'] == 0]

    vio['牵引站潮流'] = vmax(tss_ns, tss_pf_abs)
    vio['机车潮流'] = vmax(
        tr_ns,
        lambda i: abs(
            sum(
                yMatrix[i, j]
                * float(df_noStop.loc[i, 'vs'])
                * float(df_noStop.loc[j, 'vs'])
                for j in df_noStop.index
            )
            - _train_pf_target_power(df_noStop.loc[i])
        ),
    )
    return pd.Series(vio, name=checkTime)


def constraint_violation_metrics_loop(
    pf_online: dict,
    prcs,
    params,
    feasibleTol: float = 0.00001,
    *,
    show_progress: bool = False,
    progress_desc: str = "constraint_violation_metrics",
):
    """
    与 log_mixed.constraint_check_loop 相同的时间索引对齐；返回逐时刻违反量级（列名与 recordDF 一致）。
    """
    from Funcs.utils.dataColumnIndexRename import dataColumnIndexRename

    check_data = dataColumnIndexRename(pf_online)
    n_df = len(prcs.DFs)
    ys = getattr(prcs, "Ys", None) or []
    n_y = len(ys)
    if n_y == 0:
        raise ValueError(
            "Process.Ys 为空：潮流残差需要导纳矩阵，请先调用 prcs.compute_Ys()（与 log_mixed 主流程在约束检查前一致）。"
        )
    n_cap = min(n_df, n_y)
    common = None
    for v in check_data.values():
        if not isinstance(v, pd.DataFrame) or len(v.index) == 0:
            continue
        try:
            labels = {int(x) for x in v.index}
        except (TypeError, ValueError):
            continue
        common = labels if common is None else (common & labels)
    if not common:
        return pd.DataFrame()
    times = sorted(t for t in common if 0 <= t < n_cap)
    iterator = times
    if show_progress:
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(times, desc=progress_desc, unit="step")
        except Exception:
            iterator = times
    rows = []
    for t in iterator:
        rows.append(
            power_flow_violation_metrics_once(
                check_data,
                t,
                prcs.DFs,
                prcs.DFs_noStop,
                prcs.Ys,
                params,
                feasibleTol=feasibleTol,
            )
        )
    return pd.concat(rows, axis=1).T


def power_flow_checkOnce(checkData, checkTime, DFs, DFs_noStop, Y, params, feasibleTol = 0.1):
    """
    太精确的话，等式约束貌似没有办法严格成立，所以下面我们考虑偏差小雨0.001(0.1%)就算成立
    """
    df, df_noStop, yMatrix = _join_pf_state(checkData, checkTime, DFs, DFs_noStop, Y)

    checkMap = dict()
    #-------- 电压限值检测
    isFeasibleTssVoltage = all((params.v_tss_min-feasibleTol<=df.loc[idx, 'vs'] and df.loc[idx, 'vs']<=params.v_tss_max+feasibleTol) for idx in df.index if df.loc[idx,'class']==1)
    isFeasibleTrainVoltage = all((params.v_train_min-feasibleTol<=df.loc[idx, 'vs'] and df.loc[idx, 'vs'] <= params.v_train_max+feasibleTol) for idx in df.index if df.loc[idx,'class']==0)
    checkMap['牵引站电压限值'] = list((idx, df.loc[idx, 'vs']) for idx in df.index if df.loc[idx,'class']==1)
    checkMap['机车电压限值'] = list((idx, df.loc[idx, 'vs']) for idx in df.index if df.loc[idx,'class']==0)

    #-------- 功率限值检测
    # 牵引站反向潮流检测
    isFeasibleTssP = all((df.loc[idx, 'p_ins']>=-feasibleTol) for idx in df.index if df.loc[idx,'class']==1)
    checkMap['牵引站反向潮流'] = list((idx, df.loc[idx, 'p_ins']) for idx in df.index if df.loc[idx,'class']==1)

    #-------- 电池充放电功率限值检测
    isFeasibleBatteryCharge = all((df.loc[idx, 'p_chs']>=-feasibleTol and df.loc[idx, 'p_chs'] <= params.p_b_max+feasibleTol) for idx in df.index if df.loc[idx,'class']==1)
    isFeasibleBatteryDisCharge = all((df.loc[idx, 'p_dischs']>=params.p_b_min-feasibleTol and df.loc[idx, 'p_dischs'] <= feasibleTol) for idx in df.index if df.loc[idx,'class']==1)
    isFeasibleToBattery = all((df.loc[idx, 'p_bs']>=params.p_b_min-feasibleTol and df.loc[idx, 'p_bs'] <= params.p_b_max+feasibleTol) for idx in df.index if df.loc[idx,'class']==1)
    checkMap['电池充电限值'] = list((idx, df.loc[idx, 'p_chs']) for idx in df.index if df.loc[idx,'class']==1)
    checkMap['电池放电限值'] = list((idx, df.loc[idx, 'p_dischs']) for idx in df.index if df.loc[idx,'class']==1)
    checkMap['光伏->电池限值'] = list((idx, df.loc[idx, 'p_bs']) for idx in df.index if df.loc[idx,'class']==1)

    #-------- 潮流方程检测（重要
    # 功率电压检测 p_in = E*(E-V)/R
    # isFeasiblePinAndVoltage = all(abs(params.E*(params.E-df.loc[idx,'vs'])/params.Rs-df.loc[idx,'p_ins'])/df.loc[idx,'p_ins'] <= 0.001 for idx in df.index if df.loc[idx,'class']==1)
    isFeasiblePinAndVoltage = all(
        (abs(params.E*(params.E-df.loc[idx,'vs'])/params.Rs - df.loc[idx,'p_ins']) <= feasibleTol)
        for idx in df.index if df.loc[idx,'class'] == 1)
    checkMap['牵引站输出功率方程'] = list(
        (params.E*(params.E-df.loc[idx,'vs'])/params.Rs)
        for idx in df.index if df.loc[idx,'class'] == 1)

    ## 牵引站潮流（与 solve_single_PF_subs：-q = E/Rs·v + p_g + p_adj）
    isFeasibleTssPowerFlow = all(
        abs(
            -sum(
                yMatrix[idx, j]
                * df_noStop.loc[idx, 'vs']
                * df_noStop.loc[j, 'vs']
                for j in df_noStop.index
            )
            - (
                df_noStop.loc[idx, 'vs']
                * (params.E - df_noStop.loc[idx, 'vs'])
                / params.Rs
                + df_noStop.loc[idx, 'p_gs']
                + _p_adj_from_stop_trains(df, df_noStop.loc[idx])
            )
        )
        < feasibleTol
        for idx in df_noStop.index
        if df_noStop.loc[idx, 'class'] == 1
    )
    checkMap['牵引站潮流'] = list(
        abs(
            -sum(
                yMatrix[idx, j]
                * df_noStop.loc[idx, 'vs']
                * df_noStop.loc[j, 'vs']
                for j in df_noStop.index
            )
            - (
                df_noStop.loc[idx, 'vs']
                * (params.E - df_noStop.loc[idx, 'vs'])
                / params.Rs
                + df_noStop.loc[idx, 'p_gs']
                + _p_adj_from_stop_trains(df, df_noStop.loc[idx])
            )
        )
        for idx in df_noStop.index
        if df_noStop.loc[idx, 'class'] == 1
    )

    ## 机车潮流（与 solve_single_PF_subs：q = P + p_brake；无 p_bras 列时退化为 P，对齐 solve_single_PF）
    isFeasibleTrainPowerFlow = all(
        abs(
            sum(
                yMatrix[idx, j]
                * df_noStop.loc[idx, 'vs']
                * df_noStop.loc[j, 'vs']
                for j in df_noStop.index
            )
            - _train_pf_target_power(df_noStop.loc[idx])
        )
        <= feasibleTol
        for idx in df_noStop.index
        if df_noStop.loc[idx, 'class'] == 0
    )
    checkMap['机车潮流'] = list(
        abs(
            sum(
                yMatrix[idx, j]
                * df_noStop.loc[idx, 'vs']
                * df_noStop.loc[j, 'vs']
                for j in df_noStop.index
            )
            - _train_pf_target_power(df_noStop.loc[idx])
        )
        for idx in df_noStop.index
        if df_noStop.loc[idx, 'class'] == 0
    )

    res = isFeasibleTssVoltage and isFeasibleTrainVoltage
    res = res and isFeasibleTssP
    res = res and isFeasibleBatteryCharge and isFeasibleBatteryDisCharge and isFeasibleToBattery
    res = res and isFeasiblePinAndVoltage
    res = res and isFeasibleTssPowerFlow and isFeasibleTrainPowerFlow

    isFeasibleMap = {'牵引站电压限值':isFeasibleTssVoltage
                     ,'机车电压限值':isFeasibleTrainVoltage
                     ,'牵引站反向潮流':isFeasibleTssP
                     ,'电池充电限值':isFeasibleBatteryCharge
                     ,'电池放电限值':isFeasibleBatteryDisCharge
                     ,'光伏->电池限值':isFeasibleToBattery
                     ,'牵引站输出功率方程':isFeasiblePinAndVoltage
                     ,'牵引站潮流':isFeasibleTssPowerFlow
                     ,'机车潮流':isFeasibleTrainPowerFlow}
    resDF = pd.DataFrame(isFeasibleMap, index = [checkTime])
    # return res, isFeasibleMap, df
    if res:
        return res, resDF
    else:
        print(isFeasibleMap)
        for k,v in isFeasibleMap.items():
            if not v:
                print(checkMap[k])
        return res, resDF
