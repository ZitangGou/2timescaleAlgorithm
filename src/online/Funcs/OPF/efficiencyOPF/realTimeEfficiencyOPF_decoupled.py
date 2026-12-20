#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   realTime_OPF_decoupled.py
@Time    :   2025/03/06
@Author  :   勾子瑭 (Refactored + PV-BESS fixed)
@Note    :
             - 仍无全网潮流 Y·v（解耦）；PF 算 predicted_pins（落盘 PredPin）；QP RHS 用 predicted_load_unconstrained（PredLoad / loads_grid 口径）。
             - 源端电气与耦合版一致：Rs*p_in + E*v = E²，j_in = p_in/E，p_in / j_in 取 Params 上下界（默认正向）。
             - params.realTime_decoupled_strict_pv=True 时强制不弃光（p_g+p_b=PV），与耦合线性段一致。
             - params.realTime_decoupled_is_penalty=True 时启用软约束：允许 p_in_up<0 / vs>E，并在目标函数惩罚。
             - 站级分摊：p_in_up + p_g == 基线 p_ins（PF，无节点 PV；p_ins 见 PF 定义）。
'''

import os
import copy
import gurobipy as gp
import pandas as pd
import numpy as np
import time
import logging
from tqdm.auto import tqdm

try:
    from ...PF.power_flow_org import solve_single_PF
except ImportError:
    pass

from Funcs.utils.repo_paths import repo_path
from Funcs.OPF.efficiencyOPF.opf_failure_dump import safe_dump_rt_failure_pack


def realTime_OPF_decoupled(
    schedule_start,
    schedule_horizon,
    realTime_horizon,
    DFs,
    DFs_noStop,
    PV_Price,
    Ys,
    SOCs,
    p_ins,
    params,
    in_PV=False,
    plot=False,
    failure_dump_root=None,
):
    """
    解耦版实时优化算法（不做 PF 回带）
    - 含 PV–BESS
    - 牵引网剥离：无 Y·v；PF 仅提供各站 p_ins 预测为 RHS。
    - 源端：与耦合相同 Rs*p_in_up + E*vs = E²，j_in 及 p_in/j_in 界（见 Params）。
    - SOC 跟踪：2-范数（GenConstrNorm）。
    - 站级：p_in_up + p_g = predicted_load_unconstrained（默认放开 pin 界 + 含 PV 的 PF loads_grid；关闭诊断时与 predicted_pins 相同）。
    - 返回 ``predicted_p_ins``：每步基线 PF 的 ``predicted_pins`` 宽表（列 ``PredPin_h{h}_s{站}``），供落盘对照；QP 约束 RHS 见 ``predicted_load_unconstrained`` / PredLoad。
    - realTime_decoupled_strict_pv：为 True 时不弃光。
    - realTime_decoupled_is_penalty：为 True 时启用软约束惩罚（负 p_in_up 与 vs>E），缓解硬约束不可行。
    - QP infeasible 时写 IIS。
    """

    logger = logging.getLogger("SimLogger")
    nums_Tss = int(params.nums_Tss)

    # =========================
    # IIS 输出目录（用户指定）
    # =========================
    iis_dir = str(repo_path("log", "online_decouple"))
    try:
        os.makedirs(iis_dir, exist_ok=True)
    except Exception as e:
        logger.error(f"Cannot create IIS dir: {iis_dir}, err={e}")

    # =========================
    # 结果容器
    # =========================
    res_status_list = []
    res_socs_list = []
    res_p_in_up_list = []       # 上级电网取电功率（决策变量）
    res_j_ins_list = []         # 与耦合一致：J_from_Source
    res_p_bs_list = []
    res_p_chs_list = []
    res_p_dischs_list = []
    res_p_gs_list = []
    res_p_bras_list = []
    res_p_curt_list = []
    res_predicted_p_ins_list = []
    res_predicted_load_unconstrained_list = []

    df_time = pd.DataFrame(columns=['solve_time', 'sum_time'],
                           index=range(schedule_start, schedule_start + schedule_horizon))

    # =========================
    # 初始 SOC
    # =========================
    if isinstance(SOCs, pd.DataFrame):
        current_soc = SOCs.iloc[schedule_start, :].values.astype(float)
    else:
        current_soc = np.ones(nums_Tss) * 50.0

    print(f"开始解耦算法仿真(含 PV-BESS, 不回带 PF): Start={schedule_start}, Horizon={schedule_horizon}")

    # baseline PF 主口径（用于 QP RHS）：
    # - 默认按用户意图：带 PV、并可放开 p_in box 以允许负净负载；
    # - is_penalty=True 时强制放开 p_in box，避免严格 baseline PF 先行不可行。
    pf_unconstrained_enabled = bool(
        getattr(params, "decoupled_baseline_pf_unconstrained_pin", True)
    )
    pf_unconstrained_lb = float(
        getattr(params, "decoupled_baseline_pf_pin_lb", -1e6)
    )
    pf_unconstrained_ub = float(
        getattr(params, "decoupled_baseline_pf_pin_ub", 1e6)
    )
    baseline_pf_with_pv = bool(
        getattr(params, "decoupled_baseline_pf_with_pv", True)
    )
    is_penalty_mode = bool(getattr(params, "realTime_decoupled_is_penalty", False))

    def list_to_df(l):
        if not l:
            return pd.DataFrame()
        df = pd.DataFrame(l)
        if 'index' in df.columns:
            df.set_index('index', inplace=True)
        return df

    def _extract_pv_row(abs_t: int) -> np.ndarray:
        """从 PV_Price 中提取 abs_t 时刻各站 PV（长度 nums_Tss），自动 drop PRICE/time."""
        if PV_Price is None:
            return np.zeros(nums_Tss, dtype=float)

        row = PV_Price.iloc[abs_t, :] if hasattr(PV_Price, 'iloc') else PV_Price[abs_t]
        if isinstance(row, pd.Series):
            s = row.copy()
            for col in ["PRICE", "time", "Time", "timestamp"]:
                if col in s.index:
                    s = s.drop(col)
            vals = s.values.astype(float)
        elif isinstance(row, dict):
            d = dict(row)
            for k in ["PRICE", "time", "Time", "timestamp"]:
                d.pop(k, None)
            vals = np.array(list(d.values()), dtype=float)
        else:
            vals = np.array(row, dtype=float).reshape(-1)

        if vals.size < nums_Tss:
            vals = np.pad(vals, (0, nums_Tss - vals.size), mode='constant', constant_values=0.0)
        elif vals.size > nums_Tss:
            vals = vals[:nums_Tss]

        return np.maximum(vals, 0.0)

    # =========================
    # 主循环
    # =========================
    loop_range = range(schedule_start, schedule_start + schedule_horizon)
    pbar_sim = tqdm(loop_range, desc="[Decoupled QP]", unit="step")

    for t_now in pbar_sim:
        step_start_time = time.time()
        current_horizon = min(realTime_horizon, schedule_start + schedule_horizon - t_now)

        # =====================================================
        # Step 1: baseline PF（用于预测 RHS）
        #   predicted_pins：baseline PF 返回 p_ins（源端口径，落盘对照）
        #   predicted_load_unconstrained：baseline PF 返回 loads_grid（网侧口径，进入主 QP RHS）
        # =====================================================
        predicted_pins = []
        predicted_load_unconstrained = []

        # warm start dicts: 已剥离牵引网，本版本不再使用
        pf_vs0 = None
        pf_pins0 = None
        pf_loads_grid0 = None

        for h in range(current_horizon):
            future_t = t_now + h

            df_noStop = DFs_noStop[future_t]
            df_full = DFs[future_t]
            Y_matrix = Ys[future_t]

            # baseline PF：默认显式带 PV；在 is_penalty 或开关启用时放开 p_in box。
            # 返回的 p_ins = P_from_Source（源侧），loads_grid = 网侧负载/供给口径。
            pf_params_rhs = copy.deepcopy(params)
            if pf_unconstrained_enabled or is_penalty_mode:
                pf_params_rhs.p_in_min = pf_unconstrained_lb
                pf_params_rhs.p_in_max = pf_unconstrained_ub

            if baseline_pf_with_pv:
                pv_row_rhs = _extract_pv_row(future_t)
                pv_series_rhs = pd.Series(
                    {int(i + 1): float(pv_row_rhs[i]) for i in range(nums_Tss)}
                )
            else:
                pv_series_rhs = None

            pf_status, pf_res = solve_single_PF(
                df_noStop, df_full, Y_matrix, pv_series_rhs, pf_params_rhs
            )

            if pf_status != "OPTIMAL":
                raise RuntimeError(
                    f"decoupled baseline PF（RHS 口径）未得到 OPTIMAL：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"status={pf_status!r}（禁止用全 0 掩盖失败）"
                )
            if not isinstance(pf_res, dict):
                raise RuntimeError(
                    f"decoupled baseline PF 返回非 dict：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"type={type(pf_res).__name__}"
                )
            pvals = pf_res.get("p_ins", {})
            if not isinstance(pvals, dict) or len(pvals) == 0:
                raise RuntimeError(
                    f"decoupled baseline PF（RHS 口径）缺少有效 p_ins：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"p_ins={pvals!r}"
                )

            sid_keys = set()
            for nid in pvals.keys():
                try:
                    sid_keys.add(int(nid))
                except Exception:
                    pass
            missing = [s for s in range(1, nums_Tss + 1) if s not in sid_keys]
            if missing:
                raise RuntimeError(
                    f"decoupled baseline PF（RHS 口径）p_ins 缺少牵引站：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"missing={missing}, keys_sample={list(pvals.keys())[:20]}"
                )

            pin_vec = np.zeros(nums_Tss, dtype=float)
            for nid, val in pvals.items():
                try:
                    nid_int = int(nid)
                except Exception:
                    continue
                if 1 <= nid_int <= nums_Tss:
                    pin_vec[nid_int - 1] = float(val)

            for i in range(nums_Tss):
                if not np.isfinite(pin_vec[i]):
                    raise RuntimeError(
                        f"decoupled baseline PF（RHS 口径）p_ins 非有限值：t_now={t_now}, h={h}, station={i + 1}, "
                        f"pin_vec[i]={pin_vec[i]}"
                    )

            # 仍保留 pf_pins0 以防你后续想做 warm start（但本文件不再用）
            if h == 0:
                pf_pins0 = pvals

            predicted_pins.append(pin_vec)

            pvals_u = pf_res.get("loads_grid", {})
            if not isinstance(pvals_u, dict) or len(pvals_u) == 0:
                raise RuntimeError(
                    f"decoupled baseline PF（RHS 口径）缺少有效 loads_grid：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"loads_grid={pvals_u!r}"
                )
            sid_keys_u = set()
            for nid in pvals_u.keys():
                try:
                    sid_keys_u.add(int(nid))
                except Exception:
                    pass
            missing_u = [s for s in range(1, nums_Tss + 1) if s not in sid_keys_u]
            if missing_u:
                raise RuntimeError(
                    f"decoupled baseline PF（RHS 口径）loads_grid 缺少牵引站：t_now={t_now}, h={h}, future_t={future_t}, "
                    f"missing={missing_u}, keys_sample={list(pvals_u.keys())[:20]}"
                )
            pin_vec_u = np.zeros(nums_Tss, dtype=float)
            for nid, val in pvals_u.items():
                try:
                    nid_int = int(nid)
                except Exception:
                    continue
                if 1 <= nid_int <= nums_Tss:
                    pin_vec_u[nid_int - 1] = float(val)
            for i in range(nums_Tss):
                if not np.isfinite(pin_vec_u[i]):
                    raise RuntimeError(
                        f"decoupled baseline PF（RHS 口径）loads_grid 非有限值：t_now={t_now}, h={h}, "
                        f"station={i + 1}, val={pin_vec_u[i]}"
                    )
            predicted_load_unconstrained.append(pin_vec_u)

        predicted_pins = np.array(predicted_pins, dtype=float)
        predicted_load_unconstrained = np.array(predicted_load_unconstrained, dtype=float)

        # 基线 PF 预测的源端取电（PredPin；QP RHS 为 predicted_load_unconstrained），落盘供对照
        max_h_pad = int(realTime_horizon)
        pred_row = {"index": f"H{t_now}"}
        # 列名避免 ``_N`` 子串：``log_mixed_ipopt.align_dataframe_format`` 会把 ``*_N{k}`` 改成整数列
        for h in range(max_h_pad):
            for i in range(nums_Tss):
                pred_row[f"PredPin_h{h}_s{i + 1}"] = (
                    float(predicted_pins[h, i])
                    if h < predicted_pins.shape[0]
                    else float("nan")
                )
        res_predicted_p_ins_list.append(pred_row)

        # 可负净负载估计（PredLoad；进入主 QP 约束 RHS）
        pred_u_row = {"index": f"H{t_now}"}
        for h in range(max_h_pad):
            for i in range(nums_Tss):
                pred_u_row[f"PredLoad_h{h}_s{i + 1}"] = (
                    float(predicted_load_unconstrained[h, i])
                    if h < predicted_load_unconstrained.shape[0]
                    else float("nan")
                )
        res_predicted_load_unconstrained_list.append(pred_u_row)

        # =====================================================
        # Step 2: QP（含 PV-BESS；✅ 剥离牵引网 => 不再 NonConvex）
        # =====================================================
        model = gp.Model()
        model.setParam('OutputFlag', 0)

        # ✅ 不再有 v*j 之类的非凸二次等式，不需要 NonConvex=2
        # model.setParam("NonConvex", 2)

        # 你说“放松精度”：这里保留最小改动，可按需打开
        model.setParam("MIPGap", 0.10)          # 若无整数变量，等同无效，保留不影响
        model.setParam("OptimalityTol", 1e-4)

        # -------------------------
        # 决策变量
        # -------------------------
        # 软约束模式：允许反向潮流/过压，但通过目标函数惩罚拉回
        is_penalty = bool(getattr(params, "realTime_decoupled_is_penalty", False))
        pin_soft_lb = float(
            getattr(params, "realTime_decoupled_penalty_pin_lb", -float(params.p_in_max))
        )
        jin_soft_lb = float(
            getattr(params, "realTime_decoupled_penalty_jin_lb", -float(params.j_in_max))
        )
        vs_soft_ub = float(
            getattr(params, "realTime_decoupled_penalty_vs_ub", float(params.E) + 0.20)
        )

        pin_lb_use = pin_soft_lb if is_penalty else float(params.p_in_min)
        jin_lb_use = jin_soft_lb if is_penalty else float(params.j_in_min)
        vs_ub_use = max(float(params.v_tss_max), vs_soft_ub) if is_penalty else float(params.v_tss_max)
        p_b = model.addVars(current_horizon, nums_Tss,
                            lb=params.p_b_min, ub=params.p_b_max, name="Pb")
        p_ch = model.addVars(current_horizon, nums_Tss,
                             lb=0, ub=params.p_ch_max, name="Pch")
        p_disch = model.addVars(current_horizon, nums_Tss,
                                lb=0, ub=-float(params.p_disch_min), name="Pdis")  # >=0
        soc_var = model.addVars(current_horizon, nums_Tss,
                                lb=params.soc_min, ub=params.soc_max, name="SOC")

        p_g = model.addVars(current_horizon, nums_Tss,
                            lb=params.p_g_min, ub=params.p_g_max, name="Pg")

        p_curt = model.addVars(current_horizon, nums_Tss, lb=0, name="Pcurt")

        # 上级取电：界与耦合 realTime_OPF_efficiency_cplx 一致（默认 p_in_min=0 → 不允许电源侧反向）
        p_in_up = model.addVars(
            current_horizon,
            nums_Tss,
            lb=pin_lb_use,
            ub=params.p_in_max,
            name="PinUp",
        )
        j_in = model.addVars(
            current_horizon,
            nums_Tss,
            lb=jin_lb_use,
            ub=params.j_in_max,
            name="Jin",
        )
        vs = model.addVars(
            current_horizon,
            nums_Tss,
            lb=params.v_tss_min,
            ub=vs_ub_use,
            name="Volt_tss",
        )

        # -------------------------
        # 参数窗口
        # -------------------------
        soc_ref_window = SOCs.iloc[t_now: t_now + current_horizon, :].values
        price_window = PV_Price['PRICE'].iloc[t_now: t_now + current_horizon].values

        # PV 常量表（drop PRICE）
        pv_table = np.zeros((current_horizon, nums_Tss), dtype=float)
        for h in range(current_horizon):
            pv_table[h, :] = _extract_pv_row(t_now + h)

        # -------------------------
        # SOC 跟踪：2-范数
        # -------------------------
        soc_err = {}
        for h in range(current_horizon):
            for i in range(nums_Tss):
                soc_err[h, i] = model.addVar(lb=-gp.GRB.INFINITY, name=f"soc_err_{h}_{i}")
                model.addConstr(
                    soc_err[h, i] == soc_var[h, i] - float(soc_ref_window[h, i]),
                    name=f"soc_err_def_{h}_{i}"
                )
        # new: squared SOC tracking, no L2 norm constraint

        # -------------------------
        # 目标函数项
        # -------------------------
        obj_cost = gp.LinExpr()
        obj_bat_loss = gp.LinExpr()
        obj_curt = gp.LinExpr()
        obj_pin_quad = gp.QuadExpr()
        obj_soft_penalty = gp.LinExpr()

        # 软约束松弛量（仅 is_penalty=True 时激活）
        pin_reverse = {}
        v_over_e = {}
        if is_penalty:
            for h in range(current_horizon):
                for i in range(nums_Tss):
                    pin_reverse[h, i] = model.addVar(lb=0.0, name=f"pin_reverse_{h}_{i}")
                    v_over_e[h, i] = model.addVar(lb=0.0, name=f"v_over_e_{h}_{i}")

        # -------------------------
        # 约束
        # -------------------------
        for h in range(current_horizon):
            for i in range(nums_Tss):
                # 1) 电池功率（效率）
                model.addConstr(
                    p_b[h, i] == p_ch[h, i] / params.battery_efficiency
                               - p_disch[h, i] * params.battery_efficiency,
                    name=f"bat_power_{h}_{i}"
                )

                # 2) SOC 动态
                prev = current_soc[i] if h == 0 else soc_var[h - 1, i]
                model.addConstr(
                    soc_var[h, i] == prev +
                    100.0 * (p_ch[h, i] - p_disch[h, i]) * params.delta_t /
                    (params.battery_max - params.battery_min),
                    name=f"soc_dyn_{h}_{i}"
                )

                # 3) PV–BESS：弃光 + 可行域
                model.addConstr(
                    p_g[h, i] + p_b[h, i] + p_curt[h, i] == float(pv_table[h, i]),
                    name=f"pv_balance_{h}_{i}"
                )
                model.addConstr(
                    p_b[h, i] + p_g[h, i] >= min(0.0, float(pv_table[h, i])),
                    name=f"pv_feasible_{h}_{i}"
                )

                # 4) 站级功率分摊：RHS = predicted_load_unconstrained（诊断 PF 的 loads_grid；关闭诊断时等于 p_ins 口径）
                # 并网 PV p_g 与电网购电 p_in_up 共同满足该 RHS；p_g 增大时可减小 p_in_up。
                model.addConstr(
                    p_in_up[h, i] + p_g[h, i] == float(predicted_load_unconstrained[h, i]),
                    name=f"up_balance_{h}_{i}",
                )
                # 与耦合线性段相同：Rs*p_in + E*v = E^2；j_in = p_in/E
                model.addConstr(
                    float(params.Rs) * p_in_up[h, i]
                    + float(params.E) * vs[h, i]
                    == float(params.E) * float(params.E),
                    name=f"rs_pin_volt_{h}_{i}",
                )
                model.addConstr(
                    float(params.E) * j_in[h, i] == p_in_up[h, i],
                    name=f"jin_def_{h}_{i}",
                )
                if is_penalty:
                    # pin_reverse = max(0, -p_in_up), v_over_e = max(0, vs-E)
                    model.addConstr(
                        pin_reverse[h, i] >= -p_in_up[h, i],
                        name=f"pin_reverse_def_{h}_{i}",
                    )
                    model.addConstr(
                        v_over_e[h, i] >= vs[h, i] - float(params.E),
                        name=f"v_over_e_def_{h}_{i}",
                    )
                # 目标项累加
                obj_cost += p_in_up[h, i] * float(price_window[h]) * float(params.delta_t)
                obj_bat_loss += (p_ch[h, i] + p_disch[h, i]) * float(params.delta_t)

                if hasattr(params, "realTime_weight_curt"):
                    obj_curt += float(params.realTime_weight_curt) * p_curt[h, i] * float(params.delta_t)
                else:
                    obj_curt += 1e-6 * p_curt[h, i] * float(params.delta_t)

                # ✅ p_in_up 的二次罚项（建议乘 delta_t 保持尺度一致）
                obj_pin_quad += p_in_up[h, i] * p_in_up[h, i] * float(params.delta_t)
                if is_penalty:
                    w_pin_rev = float(
                        getattr(params, "realTime_weight_penalty_pin_reverse", 500)
                    )
                    w_v_over = float(
                        getattr(params, "realTime_weight_penalty_v_over_e", 500)
                    )
                    obj_soft_penalty += (
                        w_pin_rev * pin_reverse[h, i] * float(params.delta_t)
                        + w_v_over * v_over_e[h, i] * float(params.delta_t)
                    )

        if bool(getattr(params, "realTime_decoupled_strict_pv", False)):
            for h in range(current_horizon):
                for i in range(nums_Tss):
                    model.addConstr(p_curt[h, i] == 0, name=f"no_curt_{h}_{i}")

        # -------------------------
        # 设置目标
        # -------------------------
        w_pin = float(getattr(params, "realTime_weight_pin_quad", 0.0))
        model.setObjective(
            float(params.realTime_weight_p_in) * obj_cost +
            float(params.realTime_weight_track) * gp.quicksum(e * e for e in soc_err.values()) +
            float(params.realTime_weight_L1) * obj_bat_loss +
            obj_curt +
            obj_soft_penalty +
            w_pin * obj_pin_quad,
            gp.GRB.MINIMIZE
        )

        model.optimize()

        idx = f'H{t_now}'
        if model.Status == gp.GRB.OPTIMAL:
            act_pb = np.array([p_b[0, i].X for i in range(nums_Tss)], dtype=float)
            act_pg = np.array([p_g[0, i].X for i in range(nums_Tss)], dtype=float)
            act_pch = np.array([p_ch[0, i].X for i in range(nums_Tss)], dtype=float)
            act_pdisch = np.array([p_disch[0, i].X for i in range(nums_Tss)], dtype=float)
            act_pin_up = np.array([p_in_up[0, i].X for i in range(nums_Tss)], dtype=float)
            act_curt = np.array([p_curt[0, i].X for i in range(nums_Tss)], dtype=float)
            next_soc = np.array([soc_var[0, i].X for i in range(nums_Tss)], dtype=float)

            current_soc = next_soc

            res_status_list.append({'index': idx, 'status': 'OPTIMAL'})
            res_socs_list.append({'index': idx, **{f'SOC_N{i+1}': next_soc[i] for i in range(nums_Tss)}})
            res_p_gs_list.append({'index': idx, **{f'P_to_Grid_N{i+1}': act_pg[i] for i in range(nums_Tss)}})
            res_p_bs_list.append({'index': idx, **{f'P_Battery_N{i+1}': act_pb[i] for i in range(nums_Tss)}})
            res_p_chs_list.append({'index': idx, **{f'P_Battery_Charge_N{i+1}': act_pch[i] for i in range(nums_Tss)}})
            res_p_dischs_list.append({'index': idx, **{f'P_Battery_DisCharge_N{i+1}': act_pdisch[i] for i in range(nums_Tss)}})

            res_p_in_up_list.append({'index': idx, **{f'P_from_Upstream_N{i+1}': act_pin_up[i] for i in range(nums_Tss)}})
            act_j_in = np.array([j_in[0, i].X for i in range(nums_Tss)], dtype=float)
            res_j_ins_list.append(
                {'index': idx, **{f'J_from_Source_N{i+1}': act_j_in[i] for i in range(nums_Tss)}}
            )
            res_p_curt_list.append({'index': idx, **{f'P_curt_N{i+1}': act_curt[i] for i in range(nums_Tss)}})
            res_p_bras_list.append({'index': idx, **{f'P_brake_N{i+1}': 0.0 for i in range(nums_Tss)}})

        else:
            msg = f"QP Failed at t={t_now}, status={model.Status}"
            tqdm.write(msg)
            logger.error(msg)

            if failure_dump_root:
                try:
                    dfs_w = [DFs[t_now + h] for h in range(current_horizon)]
                    dfsns_w = [DFs_noStop[t_now + h] for h in range(current_horizon)]
                    ys_w = [Ys[t_now + h] for h in range(current_horizon)]
                    ptr = (
                        p_ins.iloc[
                            t_now : t_now + current_horizon, :
                        ]
                        if hasattr(p_ins, "iloc")
                        else None
                    )
                    n_pv = len(PV_Price) if PV_Price is not None else 0
                    safe_dump_rt_failure_pack(
                        failure_dump_root,
                        "realtime_decoupled",
                        reason=f"qp_non_optimal_status_{model.Status}",
                        current_t=int(t_now),
                        stage="qp",
                        model=model,
                        PV_Price=PV_Price,
                        pv_row_slice=(
                            int(t_now),
                            min(int(t_now + current_horizon), n_pv),
                        ),
                        DFs_window=dfs_w,
                        DFs_noStop_window=dfsns_w,
                        Ys_window=ys_w,
                        soc_tracked=SOCs.iloc[
                            t_now : t_now + current_horizon, :
                        ],
                        p_ins_track=ptr,
                        soc_0=np.asarray(current_soc),
                        params=params,
                        extra_meta={"current_horizon": int(current_horizon)},
                        aux_arrays={
                            "predicted_pins": predicted_pins,
                            "predicted_load_unconstrained": predicted_load_unconstrained,
                        },
                    )
                except Exception as e:
                    tqdm.write(f"[opf_failure_dump] decoupled 落盘失败: {e}")
                    logger.error(f"[opf_failure_dump] decoupled 落盘失败: {e}")

            # ✅ IIS 诊断（只对 INFEASIBLE）
            if model.Status == gp.GRB.INFEASIBLE:
                try:
                    model.computeIIS()
                    ts = time.strftime("%Y%m%d-%H%M%S")
                    base = os.path.join(iis_dir, f"iis_t{t_now}_{ts}")

                    model.write(base + ".ilp")
                    model.write(base + ".lp")

                    hit_lin = []
                    for c in model.getConstrs():
                        if c.IISConstr:
                            hit_lin.append(c.ConstrName)

                    tqdm.write(f"[IIS] dumped to: {base}.ilp")
                    if hit_lin:
                        tqdm.write(f"[IIS] linear constr hits (top20): {hit_lin[:20]}")

                    logger.error(f"[IIS] dumped to: {base}.ilp")
                    if hit_lin:
                        logger.error(f"[IIS] linear hits (top50): {hit_lin[:50]}")
                except Exception as e:
                    tqdm.write(f"[IIS] compute/write failed: {e}")
                    logger.error(f"[IIS] compute/write failed: {e}")

            res_status_list.append({'index': idx, 'status': f'FAIL_{model.Status}'})

        df_time.loc[t_now, 'solve_time'] = time.time() - step_start_time
        df_time.loc[t_now, 'sum_time'] = time.time() - step_start_time

        try:
            model.dispose()
        except Exception:
            pass

    return {
        'status': list_to_df(res_status_list),
        'p_in_up': list_to_df(res_p_in_up_list),
        'j_ins': list_to_df(res_j_ins_list),
        'SOCs': list_to_df(res_socs_list),
        'p_gs': list_to_df(res_p_gs_list),
        'p_bs': list_to_df(res_p_bs_list),
        'p_chs': list_to_df(res_p_chs_list),
        'p_dischs': list_to_df(res_p_dischs_list),
        'p_curt': list_to_df(res_p_curt_list),
        'p_bras': list_to_df(res_p_bras_list),
        'predicted_p_ins': list_to_df(res_predicted_p_ins_list),
        'predicted_load_unconstrained': list_to_df(res_predicted_load_unconstrained_list),
        'df_time': df_time
    }
