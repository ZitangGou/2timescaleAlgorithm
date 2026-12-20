#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   power_flow_org.py
@Time    :   2025/02/20 20:26:54
@Author  :   勾子瑭 (Refactored)
'''

import time
import re
import numpy as np
import gurobipy as gp
import pandas as pd
from IPython.display import clear_output

V_MIN = 0.75
V_MAX = 2.25
P_IN_MIN = -10
P_IN_MAX = 10


def solve_single_PF(df_noStop, df_full, Y_matrix, pv_series, params):
    """
    无状态 PF 求解器（修复版 + 返回网侧负荷/输出功率）
    Returns:
        (status_str, results_dict)
        status_str: "OPTIMAL" / "INFEASIBLE" / "ERROR"
        results_dict:
            {
              'vs': {node_id: v},
              'p_ins': {node_id: p_in_up},        # 上级电网 -> TSS 购电功率  E(E-V)/Rs
              'p_in_grid': {node_id: p_out_grid}, # TSS -> 牵引网输出功率 V(E-V)/Rs
              'loads_grid': {node_id: load_grid}  # 同 p_in_grid（命名更直观：牵引网侧负荷/供给）
            }
    """

    # --- 保护性拷贝 ---
    df_noStop = df_noStop.copy()
    df_full = df_full.copy()

    # --- 强制连续位置索引 0..N-1 ---
    df_noStop = df_noStop.reset_index(drop=True)

    n = len(df_noStop)
    if not (isinstance(Y_matrix, np.ndarray) and Y_matrix.shape == (n, n)):
        raise RuntimeError(f"Y_matrix shape {getattr(Y_matrix, 'shape', None)} not match df_noStop len={n}.")

    model = gp.Model()
    model.setParam('OutputFlag', 0)
    model.setParam('NonConvex', 2)
    model.setParam('FeasibilityTol', 1e-6)
    model.params.MIPGap = 1e-4

    # 你原代码里用到 V_MIN/V_MAX/P_IN_MIN/P_IN_MAX，但没在函数内定义
    # 这里保持“最小修改”：优先从 params 取；取不到就给一个兜底（避免 NameError）
    V_MIN = float(getattr(params, "v_tss_min", 0.0))
    V_MAX = float(getattr(params, "v_tss_max", 1e9))
    P_IN_MIN = float(getattr(params, "p_in_min", -1e9))
    P_IN_MAX = float(getattr(params, "p_in_max", 1e9))

    v_vars = {}
    pin_vars = {}

    # --- 1) 定义变量（按位置 k）---
    for k in range(n):
        node_id = int(df_noStop.loc[k, 'name'])
        node_class = int(df_noStop.loc[k, 'class'])

        if node_class == 1:  # TSS
            v_vars[k] = model.addVar(lb=V_MIN, ub=V_MAX, name=f'Volt_N{node_id}')
            pin_vars[k] = model.addVar(lb=P_IN_MIN, ub=P_IN_MAX, vtype=gp.GRB.CONTINUOUS,
                                       name=f'P_from_Source_N{node_id}')
        elif node_class == 0:  # Train
            v_vars[k] = model.addVar(lb=V_MIN, ub=V_MAX, name=f'Volt_N{node_id}')

    # --- PV 取值函数：优先按 node_id 取，否则按位置取 ---
    def _get_pv(node_id: int, k_pos: int) -> float:
        if pv_series is None:
            return 0.0
        if isinstance(pv_series, pd.Series):
            if node_id in pv_series.index:
                try:
                    return float(pv_series.loc[node_id])
                except Exception:
                    pass
            if hasattr(pv_series, "iloc") and len(pv_series) == n:
                return float(pv_series.iloc[k_pos])
        try:
            if len(pv_series) == n:
                return float(pv_series[k_pos])
        except Exception:
            pass
        return 0.0

    # --- 2) 约束 ---
    for k in range(n):
        node_id = int(df_noStop.loc[k, 'name'])
        node_class = int(df_noStop.loc[k, 'class'])

        if node_class == 1:
            # (1) 源侧方程：Rs*Pin + E*V = E^2
            l1 = gp.LinExpr()
            l1.addTerms(float(params.Rs), pin_vars[k])
            l1.addTerms(float(params.E), v_vars[k])
            model.addConstr(l1 == float(params.E) * float(params.E), name=f'Source_Eq_N{node_id}')

            # (2) 潮流平衡：- (Σ Ykj Vk Vj  - Vk^2/Rs ) = (E/Rs)*Vk + p_sum
            q = gp.QuadExpr()
            for j in range(n):
                ykj = float(Y_matrix[k, j])
                if abs(ykj) > 1e-12:
                    q.addTerms(ykj, v_vars[k], v_vars[j])
            q.addTerms(-1.0 / float(params.Rs), v_vars[k], v_vars[k])

            l2 = gp.LinExpr()
            l2.addTerms(float(params.E) / float(params.Rs), v_vars[k])

            # p_sum：上下行停站车功率 + PV
            p_sum = 0.0
            upStop = float(df_noStop.loc[k, 'upStop']) if 'upStop' in df_noStop.columns else 0.0
            downStop = float(df_noStop.loc[k, 'downStop']) if 'downStop' in df_noStop.columns else 0.0

            if upStop > 0:
                m = df_full.loc[df_full['name'] == int(upStop), 'P']
                if not m.empty:
                    p_sum -= float(m.values[0])
            if downStop > 0 and int(downStop) != int(upStop):
                m = df_full.loc[df_full['name'] == int(downStop), 'P']
                if not m.empty:
                    p_sum -= float(m.values[0])

            # PV 注入
            p_sum += _get_pv(node_id, k)

            l2.addConstant(float(p_sum))
            model.addQConstr(-q == l2, name=f'PF_TSS_N{node_id}')

        elif node_class == 0:
            # Train：Σ Ykj Vk Vj = P_load
            q = gp.QuadExpr()
            for j in range(n):
                ykj = float(Y_matrix[k, j])
                if abs(ykj) > 1e-12:
                    q.addTerms(ykj, v_vars[k], v_vars[j])

            target_P = float(df_noStop.loc[k, 'P'])
            model.addQConstr(q == target_P, name=f'PF_Train_N{node_id}')

    model.setObjective(1.0, sense=gp.GRB.MINIMIZE)
    model.optimize()

    results = {
        'vs': {},
        'p_ins': {},       # 源端取电功率（上级电网->牵引站）
        'p_in_grid': {},   # 网侧输出功率（牵引站->牵引网）
        'loads_grid': {}   # 牵引网侧“负荷/供给”，这里与 p_in_grid 等价
    }

    if model.Status == gp.GRB.OPTIMAL:
        for k in range(n):
            node_id = int(df_noStop.loc[k, 'name'])
            node_class = int(df_noStop.loc[k, 'class'])

            if k in v_vars:
                V = float(v_vars[k].X)
                results['vs'][node_id] = V

            # 只对 TSS 计算功率量
            if node_class == 1 and k in v_vars:
                V = float(v_vars[k].X)
                E = float(params.E)
                Rs = float(params.Rs)

                # ✅ 源端取电功率（原 pin 变量也应等价，但用公式保证一致）
                p_in_up = E * (E - V) / Rs

                # ✅ 网侧输出功率（你实时 OPF 的 p_in_grid / traction-net load）
                p_out_grid = V * (E - V) / Rs

                results['p_ins'][node_id] = float(p_in_up)
                results['p_in_grid'][node_id] = float(p_out_grid)
                results['loads_grid'][node_id] = float(p_out_grid)

        return "OPTIMAL", results

    if model.Status == gp.GRB.INFEASIBLE:
        return "INFEASIBLE", results

    return "ERROR", results



def power_flow_org(power_flow_start, power_flow_horizon, DFs, DFs_noStop, PV_Price, Ys, params, in_PV=False):
    """
    主仿真循环：负责数据切片、时间循环、结果存储
    """
    current_t = power_flow_start
    horizon = power_flow_horizon

    # DF and Y computing time
    time_DF_read = time.time()

    # 1. 数据切片 (Slicing)
    dfs_full = DFs[current_t : current_t + horizon]
    dfs_noStop = DFs_noStop[current_t : current_t + horizon]
    ys = Ys[current_t : current_t + horizon]

    # PV 数据处理
    pv_data_slice = PV_Price.iloc[current_t : current_t + horizon, :]
    if "PRICE" in pv_data_slice.columns:
        pv_matrix = pv_data_slice.drop(columns=["PRICE"])
    else:
        pv_matrix = pv_data_slice

    # 初始化结果 DataFrame
    # 预先定义好 TSS 的列，机车列会在循环中动态添加
    nums_Tss = dfs_full[0]['class'].sum()
    PF_vs_org = pd.DataFrame(index=range(horizon), columns=[f'Volt_N{i}' for i in range(1, nums_Tss+1)])
    PF_p_ins = pd.DataFrame(index=range(horizon), columns=[f'P_from_Source_N{i}' for i in range(1, nums_Tss+1)])

    print(f'开始潮流仿真 Loop: Start={current_t}, Horizon={horizon}')

    # --- 主循环 ---
    for t in range(horizon):
        clear_output(wait=True)
        print(f'正在求解: t = {t} / {horizon}')

        # 调用无状态求解器
        # [修改] 接收两个返回值
        status, res = solve_single_PF(
            df_noStop=dfs_noStop[t],
            df_full=dfs_full[t],
            Y_matrix=ys[t],
            pv_series=pv_matrix.iloc[t, :],
            params=params
        )

        # 结果回填
        if status == "OPTIMAL":
            # 填入电压
            for node_id, val in res['vs'].items():
                col_name = f'Volt_N{node_id}'
                if col_name not in PF_vs_org.columns:
                    PF_vs_org[col_name] = np.nan # 动态添加新出现的机车列
                PF_vs_org.at[t, col_name] = val

            # 填入 Pin
            for node_id, val in res['p_ins'].items():
                col_name = f'P_from_Source_N{node_id}'
                PF_p_ins.at[t, col_name] = val
        else:
            print(f"Warning: Infeasible at t={t}")

    # --- 后处理：停车列车电压恢复 ---
    print("Post-processing: Recovering stopping train voltages...")
    for col in PF_vs_org.columns:
        # 只处理电压列
        if 'Volt_N' not in col: continue

        # 提取节点 ID
        match = re.match(r'Volt_N(\d+)', col)
        if not match: continue
        node_id = int(match.group(1))

        # 优化：只检查有 NaN 的行
        if PF_vs_org[col].isna().any():
            nan_indices = PF_vs_org.index[PF_vs_org[col].isna()]
            for t_idx in nan_indices:
                current_df = dfs_full[t_idx]
                # 检查该节点是否在当前时刻且处于停车状态
                if node_id in current_df['name'].values:
                    stopping_tss = current_df.loc[current_df['name']==node_id, 'stopping'].values[0]
                    if stopping_tss > 0:
                        tss_col = f'Volt_N{int(stopping_tss)}'
                        if tss_col in PF_vs_org.columns:
                            PF_vs_org.at[t_idx, col] = PF_vs_org.at[t_idx, tss_col]

    PF_data = {
        'vs': PF_vs_org.astype('float'),
        'p_ins': PF_p_ins.astype('float')
    }
    return PF_data
