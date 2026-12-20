#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   power_flow_onlineDisp.py
@Time    :   2025/02/20 20:26:54 (Refactored)
@Author  :   Refactored by Assistant
'''

import time
import re
import numpy as np
import gurobipy as gp
import pandas as pd
from IPython.display import clear_output

V_TSS_MIN, V_TSS_MAX = 1, 2
P_IN_MIN, P_IN_MAX = -10, 10
P_G_MIN, P_G_MAX = -10, 10
V_TRAIN_MIN, V_TRAIN_MAX = 1, 2
P_BRAKE_MIN, P_BRAKE_MAX = 0, 5


def solve_single_PF_subs(df_active, df_full, Y_matrix, pgs_dict, p_brakes_dict, params):
    """
    最小必要修复版：
      - FIX: df_active reset_index(drop=True)，用位置索引访问 Y_matrix
      - FIX: i/j 循环改为 0..N-1
      - 保留你原方程结构不变
    """
    model = gp.Model()
    model.setParam('OutputFlag', 0)
    model.setParam('NonConvex', 2)
    model.setParam('FeasibilityTol', 1e-6)
    model.params.MIPGap = params.grb_gap

    # ===== 关键：确保 Y_matrix 行列与 df_active 位置一致 =====
    df_active = df_active.copy().reset_index(drop=True)

    E = params.E
    Rs = params.Rs
    num_nodes = len(df_active)

    v = {}
    p_in = {}
    p_g = {}
    p_brake = {}

    # 1) variables
    for k in range(num_nodes):
        node_id = int(df_active.loc[k, 'name'])
        node_class = int(df_active.loc[k, 'class'])

        if node_class == 1:
            v[k] = model.addVar(lb=V_TSS_MIN, ub=V_TSS_MAX, name=f'Volt_N{node_id}')
            p_in[k] = model.addVar(lb=P_IN_MIN, ub=P_IN_MAX, vtype=gp.GRB.CONTINUOUS, name=f'Pin_N{node_id}')
            p_g[k] = model.addVar(lb=P_G_MIN, ub=P_G_MAX, vtype=gp.GRB.CONTINUOUS, name=f'Pg_N{node_id}')
        else:
            v[k] = model.addVar(lb=V_TRAIN_MIN, ub=V_TRAIN_MAX, name=f'Volt_N{node_id}')
            p_brake[k] = model.addVar(lb=P_BRAKE_MIN, ub=P_BRAKE_MAX, vtype=gp.GRB.CONTINUOUS, name=f'Pbrake_N{node_id}')

    # 2) constraints
    for k in range(num_nodes):
        node_id = int(df_active.loc[k, 'name'])
        node_class = int(df_active.loc[k, 'class'])

        q_pf = gp.QuadExpr()
        for j in range(num_nodes):
            ykj = float(Y_matrix[k, j])
            if abs(ykj) > 1e-9:
                q_pf.addTerms(ykj, v[k], v[j])

        if node_class == 1:
            model.addConstr(Rs * p_in[k] + E * v[k] == E * E, name=f'Eq_Source_N{node_id}')

            pgs_val = float(pgs_dict.get(node_id, 0.0))
            model.addConstr(p_g[k] == pgs_val, name=f'Fix_Pg_N{node_id}')

            q_pf.addTerms(-1.0 / Rs, v[k], v[k])

            p_adj = 0.0
            upStop = df_active.loc[k, 'upStop']
            downStop = df_active.loc[k, 'downStop']

            if upStop > 0:
                match = df_full.loc[df_full['name'] == upStop, 'P']
                if not match.empty:
                    p_adj -= float(match.values[0])
            if downStop > 0 and downStop != upStop:
                match = df_full.loc[df_full['name'] == downStop, 'P']
                if not match.empty:
                    p_adj -= float(match.values[0])

            l_rhs = gp.LinExpr()
            l_rhs.addTerms(E / Rs, v[k])
            l_rhs.addTerms(1.0, p_g[k])
            l_rhs.addConstant(p_adj)

            model.addQConstr(-q_pf == l_rhs, name=f'PF_N{node_id}')

        else:
            brake_val = float(p_brakes_dict.get(node_id, 0.0))
            model.addConstr(p_brake[k] == brake_val, name=f'Fix_Brake_N{node_id}')

            p_load = float(df_active.loc[k, 'P'])
            model.addQConstr(q_pf == p_load + p_brake[k], name=f'PF_N{node_id}')

    model.setObjective(1, sense=gp.GRB.MINIMIZE)
    model.optimize()

    if model.Status == gp.GRB.OPTIMAL:
        res = {'v': {}, 'p_in': {}, 'p_g': {}}
        for k in range(num_nodes):
            nid = int(df_active.loc[k, 'name'])
            if k in v:
                res['v'][nid] = v[k].X
            if k in p_in:
                res['p_in'][nid] = p_in[k].X
            if k in p_g:
                res['p_g'][nid] = p_g[k].X
        print("\n[PF_SUBS DEBUG] E=", E, "Rs=", Rs, "num_nodes=", num_nodes, "Y_shape=", np.shape(Y_matrix))
        print("[PF_SUBS DEBUG] active first10 names:", df_active['name'].head(10).tolist())

        for k in range(num_nodes):
            if int(df_active.loc[k,'class']) != 1:
                continue
            nid = int(df_active.loc[k,'name'])
            vk = float(v[k].X)
            pink = float(p_in[k].X)
            pin_eq = (E*E - E*vk) / Rs
            print(f"[PF_SUBS DEBUG] TSS nid={nid} v={vk:.6g} p_in={pink:.6g} pin_eq={pin_eq:.6g} diff={pink-pin_eq:.6g}")

        return "OPTIMAL", res

    elif model.Status == gp.GRB.INFEASIBLE:
        try:
            model.computeIIS()
            model.write("model_conflict_report.ilp")
        except Exception:
            pass
        return "INFEASIBLE", None

    else:
        return "ERROR", None





# ==============================================================================
# 2. 主控流程 (数据管理与循环)
# ==============================================================================
def power_flow_onlineDisp(power_flow_horizon, DFs, DFs_noStop, PV_Price, Ys, online_data, params, in_PV=False, power_flow_start=0, plot=False):

    # --- 辅助函数：清洗 DataFrame 的索引和列名 ---
    def clean_df_indices(df):
        if df is None: return pd.DataFrame()
        df = df.copy()
        # 清洗列名: "P_gs_N1" -> 1
        if isinstance(df.columns[0], str) and '_N' in df.columns[0]:
            df.columns = df.columns.map(lambda x: int(x.split('N')[1]))
        else:
            df.columns = df.columns.astype(int)

        # 清洗索引: "H0" -> 0
        if isinstance(df.index[0], str) and 'H' in df.index[0]:
            df.index = df.index.map(lambda x: int(x.split('H')[1]))
        else:
            df.index = df.index.astype(int)
        return df

    # --- 1. 数据准备 ---
    nums_Tss = params.nums_Tss
    current_t = power_flow_start
    horizon = power_flow_horizon

    print('开始进行潮流方程代回求解\n')
    time_start = time.time()

    # 预处理 online_data
    pbs = clean_df_indices(online_data.get('p_bs'))
    pgs = clean_df_indices(online_data.get('p_gs'))
    p_brakes = clean_df_indices(online_data.get('p_bras'))
    p_brakes.fillna(0, inplace=True)

    # 初始化结果 DataFrame
    # 保持原代码的 'H' 开头索引格式
    result_index = [f'H{t}' for t in range(current_t, current_t + horizon)]

    PF_vs = pd.DataFrame(index=result_index, columns=[f'Volt_N{i}' for i in range(1, nums_Tss+1)])
    PF_p_ins = pd.DataFrame(index=result_index, columns=[f'P_from_Source_N{i}' for i in range(1, nums_Tss+1)])
    PF_p_gs = pd.DataFrame(index=result_index, columns=[f'P_to_Grid_N{i}' for i in range(1, nums_Tss+1)])

    solve_durations = []

    # --- 2. 时间步循环 ---
    for step in range(horizon):
        abs_t = current_t + step        # 绝对时间 (用于查表)
        row_idx = result_index[step]    # 结果行索引 (H0, H1...)

        clear_output(wait=True)
        print(f'正在求解: 绝对时刻 {abs_t} (Step {step}/{horizon})')

        # 2.1 获取当前断面的数据
        try:
            curr_df_active = DFs_noStop[abs_t] # 必须包含 name, class, P, upStop, downStop
            curr_df_full = DFs[abs_t]
            curr_Y = Ys[abs_t]
        except IndexError:
            print(f"Error: 索引 {abs_t} 超出 DFs/Ys 范围")
            break

        # 2.2 提取当前时刻的边界条件 (转为Dict以传入求解器)
        # 使用 .get(abs_t) 避免 Key Error，若无数据则为空字典
        curr_pgs = pgs.loc[abs_t].to_dict() if abs_t in pgs.index else {}
        curr_brakes = p_brakes.loc[abs_t].to_dict() if abs_t in p_brakes.index else {}

        # 2.3 调用无状态求解器
        t0 = time.time()
        status, res = solve_single_PF_subs(
            curr_df_active, curr_df_full, curr_Y,
            curr_pgs, curr_brakes, params
        )
        solve_durations.append(time.time() - t0)

        # 2.4 保存结果
        if status == "OPTIMAL" and res:
            # 保存电压
            for nid, val in res['v'].items():
                col = f'Volt_N{nid}'
                # 动态扩展列 (如果列车节点不在初始列中)
                if col not in PF_vs.columns:
                    PF_vs[col] = np.nan
                PF_vs.at[row_idx, col] = val

            # 保存功率
            for nid, val in res['p_in'].items():
                col = f'P_from_Source_N{nid}'
                if col in PF_p_ins.columns: PF_p_ins.at[row_idx, col] = val

            for nid, val in res['p_g'].items():
                col = f'P_to_Grid_N{nid}'
                if col in PF_p_gs.columns: PF_p_gs.at[row_idx, col] = val
        else:
            print(f"Warning: 时刻 {abs_t} 求解不可行 (Infeasible)")
            # 这里可以选择 raise Exception 或者留空

    # --- 3. 后处理：停站列车电压恢复 ---
    # 逻辑：对于不在 df_active 中但处于 stopping 状态的列车，其电压 = 所在变电站电压
    print("正在处理停站电压恢复...")

    # 找到所有列车电压列 (假设 N > nums_Tss 为列车，或者简单的正则匹配)
    train_cols = [c for c in PF_vs.columns if re.match(r'Volt_N(\d+)', c)]

    for col in train_cols:
        nid = int(col.split('N')[1])
        if nid <= nums_Tss: continue # 跳过变电站

        # 仅处理该列值为 NaN 的行
        nan_indices = PF_vs.index[PF_vs[col].isna()]

        for idx in nan_indices:
            # 解析时间
            try:
                # 假设索引是 "H10"，取出 10
                t_val = int(idx.replace('H', ''))
            except ValueError:
                continue

            # 检查该时刻该车是否停站
            if t_val < len(DFs):
                full_df = DFs[t_val]
                # 查找该车信息
                train_row = full_df[full_df['name'] == nid]

                if not train_row.empty:
                    stopping_node = train_row['stopping'].values[0]
                    if stopping_node > 0:
                        # 获取对应 TSS 的电压
                        tss_col = f'Volt_N{int(stopping_node)}'
                        if tss_col in PF_vs.columns:
                            val = PF_vs.at[idx, tss_col]
                            if pd.notna(val):
                                PF_vs.at[idx, col] = val

    # --- 4. 组装输出 ---
    time_total = time.time() - time_start
    print(f'建模平均耗时: {np.mean(solve_durations):.4f} s')
    print(f'总流程耗时: {time_total:.4f} s')

    PF_data = {
        'vs': PF_vs.astype('float'),
        'p_gs': online_data['p_gs'], # 返回原始输入引用
        'SOCs': online_data.get('SOCs'),
        'p_ins': PF_p_ins.astype('float')
    }

    # 动态添加存在的其他数据
    for k in ['p_bs', 'p_chs', 'p_dischs', 'p_bras']:
        if k in online_data:
            PF_data[k] = online_data[k]

    print(f'共求解 {power_flow_horizon} 时刻的潮流')
    return PF_data
