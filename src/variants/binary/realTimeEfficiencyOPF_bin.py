#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   realTime_OPF_org.py
@Time    :   2025/02/18 22:07:39
@Author  :   勾子瑭
'''

# here put the import lib
import gurobipy as gp
import re
import pandas as pd
import time
import numpy as np

from Funcs.utils.repo_paths import repo_path
from Funcs.OPF.efficiencyOPF.opf_failure_dump import safe_dump_rt_failure_pack

_CPLX_GRB_DIR = repo_path("Funcs", "OPF", "efficiencyOPF", "log")
_CPLX_GRB_DIR.mkdir(parents=True, exist_ok=True)


def _gurobi_primal_X_readable(model: gp.Model) -> bool:
    """optimize 之后是否存在至少一个可读取的 ``Var.X``。

    第一阶段虽叫「线性」；本 new 版本已改为 SOC 误差平方和（无 ``addGenConstrNorm``），
    因此是 QP 而不是 SOCP；不应再按旧 L2 范数理解。
    ``SolCount`` 判断**（连续模型与 MIP 对 ``SolCount`` 的语义不同）。若 ``TIME_LIMIT`` 等状态下
    尚未写入 primal，则所有 ``X`` 访问会失败——这是「未得到可导出解」而非必然「数学不可行」。
    """
    st = model.status
    if st in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD, gp.GRB.UNBOUNDED):
        return False
    if st in (gp.GRB.OPTIMAL, gp.GRB.SUBOPTIMAL):
        return True
    for v in model.getVars():
        try:
            float(v.X)
            return True
        except (AttributeError, TypeError, ValueError):
            continue
    return False


def _try_cplx_failure_dump(
    failure_dump_root,
    stage: str,
    reason: str,
    current_t: int,
    realTime_horizon: int,
    model,
    PV_Price,
    dfs,
    dfs_noStop,
    ys,
    soc_tracked,
    p_in_tracked,
    soc_0,
    params,
) -> None:
    if failure_dump_root is None:
        return
    try:
        n_pv = len(PV_Price) if PV_Price is not None and hasattr(PV_Price, "__len__") else 0
        hi = min(current_t + realTime_horizon, n_pv) if n_pv else current_t + realTime_horizon
        safe_dump_rt_failure_pack(
            failure_dump_root,
            "realtime_cplx",
            reason=reason,
            current_t=int(current_t),
            stage=stage,
            model=model,
            PV_Price=PV_Price,
            pv_row_slice=(int(current_t), int(hi)),
            DFs_window=list(dfs) if dfs is not None else None,
            DFs_noStop_window=list(dfs_noStop) if dfs_noStop is not None else None,
            Ys_window=list(ys) if ys is not None else None,
            soc_tracked=soc_tracked,
            p_ins_track=p_in_tracked,
            soc_0=np.asarray(soc_0).ravel() if soc_0 is not None else None,
            params=params,
            extra_meta={"realTime_horizon": int(realTime_horizon)},
        )
    except Exception as e:
        print(f"[opf_failure_dump] realtime_cplx 落盘异常: {e}")


def realTime_OPF_efficiency_cplx(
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
    current_t = schedule_start

    # 单步墙钟预算（秒）：默认 1.0，保持原行为；设为 2.0 则允许非线性子问题用 2 秒
    _step_budget = float(getattr(params, "rt_step_budget", 1.0))

    # 非线性段 SOC 跟踪误差界：默认 20（历史口径，与线性段的 ±200 不同）
    _track_soc_bound = float(getattr(params, "realTime_track_soc_bound", 20))

    # 改为使用list存储结果
    real_vs_list = []
    real_socs_list = []
    real_p_ins_list = []
    real_p_bs_list = []
    real_p_chs_list = []
    real_p_dischs_list = []
    real_p_gs_list = []
    real_p_brakes_list = []
    real_j_ins_list = []

    # 初始SOC
    soc_0 = SOCs.loc[0,:]
    # 需要track的SOC
    SOCs = SOCs.loc[1:,:]
    SOCs.reset_index(drop=True, inplace = True)
    df_time = pd.DataFrame(columns=['linearModel_time', 'linearSolve_time', 'linearSum_time', 'nonlinearModel_time', 'nonlinearSolve_time'])
    real_vs = pd.DataFrame(columns=['Volt_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_socs = pd.DataFrame(columns=['SOC_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_p_ins = pd.DataFrame(columns=['P_from_Source_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_p_bs = pd.DataFrame(columns=['P_Battery_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_p_chs = pd.DataFrame(columns=['P_Battery_Charge_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_p_dischs = pd.DataFrame(columns=['P_Battery_DisCharge_N{}'.format(i) for i in range(1,params.nums_Tss+1)])

    real_p_gs = pd.DataFrame(columns=['P_to_Grid_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_p_brakes = pd.DataFrame(columns=['P_brake_N{}'.format(i) for i in range(1,params.nums_Tss+1)])
    real_j_ins = pd.DataFrame(columns=['J_from_Source_N{}'.format(i) for i in range(1,params.nums_Tss+1)])

    gaps = pd.DataFrame(columns=["linear", "nonlinear"], index=range(schedule_start, schedule_horizon-realTime_horizon))

    out_realTime_horizon = realTime_horizon
    for current_t in range(schedule_horizon):
        print("schedule_horizon=",schedule_horizon)
        current_t += schedule_start

        # 动态调整 realTime horizon
        realTime_horizon = max(min(out_realTime_horizon, schedule_horizon-current_t), 1)

        print('这是第 {} 次求解\n'.format(current_t))
        # DF and Y computing time
        time_DF_read = time.time() # DF and Y computing time

        # realTime_horizon list
        dfs = DFs[current_t:current_t+realTime_horizon]
        # dfs_pv = PV_Price.loc[current_t:current_t+realTime_horizon-1, 'PV'].values # convert to unit MW
        dfs_pv = PV_Price.loc[current_t:current_t+realTime_horizon-1,:]
        if "PRICE" in dfs_pv.columns:
            dfs_pv.drop(columns=["PRICE"], inplace = True)
        if "time" in dfs_pv.columns:
            dfs_pv.drop(columns=["time"], inplace = True)
        df_price = PV_Price.loc[current_t:current_t+realTime_horizon-1, 'PRICE'].values
        dfs_noStop = DFs_noStop[current_t:current_t+realTime_horizon]
        ys = Ys[current_t:current_t+realTime_horizon]
        time_df_read = time.time() # dfs time

        soc_tracked = SOCs.iloc[current_t:current_t+realTime_horizon+1, :]
        p_in_tracked = p_ins.to_numpy()[current_t:current_t+realTime_horizon+1, :]

        ####### GUROBI #######
        scaleNum = 1000
        nums_noStop = np.zeros(shape=realTime_horizon,dtype='int64')
        params.nums_Tss = dfs[0]['class'].sum()

        P = {}
        if current_t==schedule_start:
            soc_0 = np.ones(params.nums_Tss)*50
        else:
            # soc_0 = [value for key,value in socs_entry.items() if ("SOC" in key)]
            # soc_0 = real_socs.iloc[current_t-1,:].values
            pass

        for t in range(realTime_horizon):
            dfs[t].reset_index(drop=True, inplace = True)
            dfs_noStop[t].reset_index(drop=True, inplace = True)
            nums_noStop[t] = len(dfs_noStop[t].name)
            P[t] = dfs_noStop[t]['P'].values # convert to unit MW

    # 首先进行 linear opf

        # model
        model = gp.Model()
        # var [[[] for i in range(nums_noStop[t])] for t in range(realTime_horizon)]
        v = {}
        soc = {}
        p_b = {}
        p_ch = {}
        u_bin = {}
        p_disch = {}
        p_g = {}
        p_in = {}
        p_brake = {}
        SOC_tracked_error = {}
        p_in_tracked_error = {}
        j_in = {}

        obj_expr = gp.LinExpr()
        obj_L1_expr = gp.LinExpr()
        YV_expr = gp.LinExpr()
        l_expr = gp.LinExpr()
        obj_bra_expr = gp.LinExpr()
        # new: squared SOC tracking, no L2 norm variable
        p_ins_track_norm = model.addVar(lb=0,ub=400, vtype=gp.GRB.CONTINUOUS, name = '2_norm_pin')

        for t in range(realTime_horizon):
            # variables
            for i in dfs_noStop[t].index:
                if dfs_noStop[t].loc[i,'class']==1:
                    soc[t,i] = model.addVar(lb=params.soc_min, ub=params.soc_max, vtype=gp.GRB.CONTINUOUS, name='SOC_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_b[t,i] = model.addVar(lb=params.p_b_min, ub=params.p_b_max, vtype=gp.GRB.CONTINUOUS, name='P_Battery_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_ch[t,i] = model.addVar(lb=params.p_ch_min, ub=params.p_ch_max, vtype=gp.GRB.CONTINUOUS, name='P_Battery_Charge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_disch[t,i] = model.addVar(lb=0, ub=-float(params.p_disch_min), vtype=gp.GRB.CONTINUOUS, name='P_Battery_DisCharge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    if getattr(params, "rt_ch_interlock", "soft") == "binary":
                        _u = model.addVar(vtype=gp.GRB.BINARY, name='U_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))
                        u_bin[t, i] = _u
                        model.addConstr(p_ch[t,i] <= float(params.p_ch_max) * _u, name='U_ch_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))
                        model.addConstr(p_disch[t,i] <= (-float(params.p_disch_min)) * (1 - _u), name='U_dis_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))

                    p_g[t,i] = model.addVar(lb=params.p_g_min, ub=params.p_g_max, vtype=gp.GRB.CONTINUOUS, name='P_to_Grid_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_in[t,i] = model.addVar(lb=params.p_in_min, ub=params.p_in_max, vtype=gp.GRB.CONTINUOUS, name='P_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    j_in[t,i] = model.addVar(lb=params.j_in_min, ub=params.j_in_max, vtype=gp.GRB.CONTINUOUS, name='J_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    v[t,i] = model.addVar(lb=params.v_tss_min, ub=params.v_tss_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                    ## objective function expr
                    obj_expr.addTerms(df_price[t]*params.delta_t,p_in[t,i])
                    ## objective L1 expr
                    obj_L1_expr.addTerms(params.delta_t,p_ch[t,i])
                    obj_L1_expr.addTerms(params.delta_t,p_disch[t,i])
                    ## track_error
                    SOC_tracked_error[t,i] = model.addVar(lb=-200, ub=200, vtype=gp.GRB.CONTINUOUS,name='Track_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_in_tracked_error[t,i] = model.addVar(lb=-200, ub=200, vtype=gp.GRB.CONTINUOUS,name='Track_p_in_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                elif dfs_noStop[t].loc[i,'class']==0:
                    v[t,i] = model.addVar(lb=params.v_train_min, ub=params.v_train_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                    p_brake[t,i] = model.addVar(lb=params.p_brake_min, ub=min(float(params.p_brake_max), max(0.0, -float(P[t][i]))), vtype=gp.GRB.CONTINUOUS,name='P_brake_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                    ## train braking obj
                    obj_bra_expr.addTerms(1, p_brake[t,i])
                    pass

            # constraints
            for i in dfs_noStop[t].index:

                if dfs_noStop[t].loc[i,'class'] == 1:
                    ### 光伏发电和电池充放电效率损失
                    # p_b = p_ch/e - p_disch*e
                    model.addConstr(p_b[t,i] == p_ch[t,i]/params.battery_efficiency - p_disch[t,i]*params.battery_efficiency, name='PB_charge_discharge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    ### soc
                    if t == 0:
                        model.addConstr(scaleNum*soc[t,i] == scaleNum*soc_0[i] + scaleNum*100*((p_ch[t,i]-p_disch[t,i])*params.delta_t)/(params.battery_max-params.battery_min), name='SOC_change_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    elif t >= 1:
                        model.addConstr(scaleNum*soc[t,i] == scaleNum*soc[t-1,i] + scaleNum*100*((p_ch[t,i]-p_disch[t,i])*params.delta_t)/(params.battery_max-params.battery_min), name='SOC_change_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                    ### track error
                    model.addConstr(SOC_tracked_error[t,i] == soc_tracked.iloc[t,i] - soc[t,i],name='track_error_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    # model.addConstr(p_in_tracked_error[t,i] == p_in_tracked[t,i] - p_in[t,i],name='track_error_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                    ### pv >= p + g
                    l_expr.addTerms(-1, p_b[t,i])
                    l_expr.addTerms(-1, p_g[t,i])
                    l_expr.addConstant(dfs_pv.iloc[t,i])
                    model.addConstr(scaleNum*l_expr == 0, name='PV_Balance_N{}_H{}'.format(i,t))
                    l_expr.clear()

                    ### b + g >= 0
                    model.addConstr(scaleNum*p_b[t,i] + scaleNum*p_g[t,i] >= scaleNum*min(0, dfs_pv.iloc[t,i]), name='BESS_Feasible_{}_H{}'.format(i,t))

                    ### p_in
                    l_expr.addTerms(params.Rs,p_in[t,i])
                    l_expr.addTerms(params.E,v[t,i])
                    model.addConstr(scaleNum*l_expr == scaleNum*params.E*params.E, name='P_IN_N{}_H{}'.format(i,t))
                    l_expr.clear()

                    ### j_in = p_in / rated_volt
                    model.addConstr(scaleNum*j_in[t,i] == scaleNum*p_in[t,i]/params.E)

                    ### power flow of station
                    for j in range(nums_noStop[t]):
                        # print(t,i,j)
                        YV_expr.addTerms(ys[t][i,j],v[t,j])

                    #### stopping train load
                    p_sum = 0 # PV 算重复了
                    if dfs_noStop[t].loc[i,'upStop'] > 0:
                        p_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'upStop'],'P'].values[0]
                    if dfs_noStop[t].loc[i,'downStop'] > 0 and dfs_noStop[t].loc[i,'downStop'] != dfs_noStop[t].loc[i,'upStop']:
                        p_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'downStop'],'P'].values[0]
                    j_sum = p_sum/params.E# change 25.3.8 for PV(之前遗漏了PV)
                    #### volt source current
                    l_expr.addTerms(1, j_in[t,i])
                    #### for TSS is 0
                    l_expr.addConstant(j_sum)
                    #### PV_BESS current
                    l_expr.addTerms(1/params.E, p_g[t,i])

                    model.addConstr(-YV_expr == l_expr, name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    YV_expr.clear()
                    l_expr.clear()

                elif dfs_noStop[t].loc[i,'class'] == 0:
                    ### train braking power balance

                    ### power flow of train
                    for j in range(nums_noStop[t]):
                        YV_expr.addTerms(ys[t][i,j], v[t,j])
                    l_expr.addTerms(-1,p_brake[t,i])
                    model.addConstr(YV_expr == (P[t][i]+p_brake[t,i])/params.E_train, name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    YV_expr.clear()
                    l_expr.clear()


        # objective function
        # new: no addGenConstrNorm; squared errors are in the objective
        # model.addGenConstrNorm(p_ins_track_norm, p_in_tracked_error.values(), 2.0, name = 'p_in_track_norm_constr')

        model.setObjective(
            params.realTime_weight_track * gp.quicksum(err * err for err in SOC_tracked_error.values())
            + params.realTime_weight_brake*obj_bra_expr
            + params.realTime_weight_p_in*obj_expr
            + params.realTime_weight_L1*obj_L1_expr,
            sense=gp.GRB.MINIMIZE,
        )

        model.write(str(_CPLX_GRB_DIR / "realTime_cplx_linear.LP"))
        time_linearModel = time.time()

        for k, v in params.onlineLinearGpParams.items():
            model.setParam(k, v)
        model
        model.optimize()
        try:
            gaps.loc[current_t, "linear"] = model.MIPGap
        except Exception:
            gaps.loc[current_t, "linear"] = float("nan")

        if model.status == gp.GRB.INFEASIBLE:
            model.computeIIS()
            model.write(str(_CPLX_GRB_DIR / "infeasible_cplxLin.ilp"))
            _try_cplx_failure_dump(
                failure_dump_root,
                "linear",
                "infeasible",
                current_t,
                realTime_horizon,
                model,
                PV_Price,
                dfs,
                dfs_noStop,
                ys,
                soc_tracked,
                p_in_tracked,
                soc_0,
                params,
            )
            raise Exception("Model is infeasible")

        time_linearSlove = time.time()

        vs_entry = {"index": f"H{current_t}"}
        socs_entry = {"index": f"H{current_t}"}
        p_gs_entry = {"index": f"H{current_t}"}
        p_ins_entry = {"index": f"H{current_t}"}
        j_ins_entry = {"index": f"H{current_t}"}
        p_bs_entry = {"index": f"H{current_t}"}
        p_chs_entry = {"index": f"H{current_t}"}
        p_dischs_entry = {"index": f"H{current_t}"}
        p_brakes_entry = {"index": f"H{current_t}"}
        linear_solution: dict = {}

        if not _gurobi_primal_X_readable(model):
            _try_cplx_failure_dump(
                failure_dump_root,
                "linear",
                f"no_readable_primal_gurobi_status_{model.status}",
                current_t,
                realTime_horizon,
                model,
                PV_Price,
                dfs,
                dfs_noStop,
                ys,
                soc_tracked,
                p_in_tracked,
                soc_0,
                params,
            )
            print(
                f"WARN realTime cplx 线性 t={current_t}: 无可读 X "
                f"(status={model.status}, IsMIP={getattr(model, 'IsMIP', '?')}, "
                f"SolCount={model.SolCount}, wall={time_linearSlove - time_linearModel:.3f}s)；沿用上一时刻 OPF。"
            )
            model.dispose()
            if not real_vs_list:
                raise RuntimeError(
                    f"realTime_OPF_efficiency_cplx：线性在 t={current_t} 无候选解且无上一时刻可沿用。"
                )
            vs_entry = {**real_vs_list[-1], "index": f"H{current_t}"}
            socs_entry = {**real_socs_list[-1], "index": f"H{current_t}"}
            p_gs_entry = {**real_p_gs_list[-1], "index": f"H{current_t}"}
            p_ins_entry = {**real_p_ins_list[-1], "index": f"H{current_t}"}
            p_bs_entry = {**real_p_bs_list[-1], "index": f"H{current_t}"}
            p_chs_entry = {**real_p_chs_list[-1], "index": f"H{current_t}"}
            p_dischs_entry = {**real_p_dischs_list[-1], "index": f"H{current_t}"}
            p_brakes_entry = {**real_p_brakes_list[-1], "index": f"H{current_t}"}
            if real_j_ins_list:
                j_ins_entry = {**real_j_ins_list[-1], "index": f"H{current_t}"}
        else:
            linear_solution = {}
            for x in model.getVars():
                if ('Volt' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'Volt_N(\d+)_H(\d+)',x.VarName)
                    vs_entry[f'Volt_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

                elif ('SOC' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'SOC_N(\d+)_H(\d+)',x.VarName)
                    socs_entry[f'SOC_N{match.group(1)}'] = x.X

                elif ('P_to_Grid' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'P_to_Grid_N(\d+)_H(\d+)',x.VarName)
                    p_gs_entry[f'P_to_Grid_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

                elif ('P_from_Source' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'P_from_Source_N(\d+)_H(\d+)',x.VarName)
                    p_ins_entry[f'P_from_Source_N{match.group(1)}'] = x.X

                elif ('J_from_Source' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'J_from_Source_N(\d+)_H(\d+)',x.VarName)
                    j_ins_entry[f'J_from_Source_N{match.group(1)}'] = x.X

                elif ('P_Battery_N' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'P_Battery_N(\d+)_H(\d+)',x.VarName)
                    p_bs_entry[f'P_Battery_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

                elif 'P_Battery_Charge' in x.VarName and ('H0' in x.VarName):
                    match = re.match(r'P_Battery_Charge_N(\d+)_H(\d+)',x.VarName)
                    p_chs_entry[f'P_Battery_Charge_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

                elif 'P_Battery_DisCharge' in x.VarName and ('H0' in x.VarName):
                    match = re.match(r'P_Battery_DisCharge_N(\d+)_H(\d+)', x.VarName)
                    p_dischs_entry[f'P_Battery_DisCharge_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

                elif ('P_brake' in x.VarName) and ('H0' in x.VarName):
                    match = re.match(r'P_brake_N(\d+)_H(\d+)',x.VarName)
                    p_brakes_entry[f'P_brake_N{match.group(1)}'] = x.X
                    linear_solution[x.VarName] = x.X

            model.dispose()

        time_list = [ time_df_read-time_DF_read
                    , time_linearModel-time_df_read
                    , time_linearSlove-time_linearModel]
        # print('读取 DFs 耗时: {} s\n计算 dfs 和 Y 耗时: {} s\n建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[0],time_list[1],time_list[2],time_list[3]))
        print('建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[1],time_list[2]))
        # 写入 linear 求解用时
        df_time.loc[current_t,['linearModel_time', 'linearSolve_time']] = [time_list[1], time_list[2]]
        df_time.loc[current_t,['linearSum_time']] = df_time.loc[current_t,'linearModel_time'] + df_time.loc[current_t,'linearSolve_time']

        # 如果时间充裕，则进行 nonlinear OPF
        time_linearEnd = time.time()
        if time_linearEnd - time_DF_read > 0.8 * _step_budget:
            # 添加到list中
            real_vs_list.append(vs_entry)
            real_socs_list.append(socs_entry)
            real_p_gs_list.append(p_gs_entry)
            real_p_ins_list.append(p_ins_entry)
            real_p_bs_list.append(p_bs_entry)
            real_p_chs_list.append(p_chs_entry)
            real_p_dischs_list.append(p_dischs_entry)
            real_p_brakes_list.append(p_brakes_entry)
            # 维护上一个时刻的 SOC
            soc_0 = [socs_entry[f"SOC_N{i}"] for i in range(1,params.nums_Tss+1)]
            continue
        else:
            print(f'进入 nonlinear OPF, 剩余时间{_step_budget - time_linearEnd + time_DF_read} s\n')

        nonlinearTime = _step_budget - time_linearEnd + time_DF_read
        time_nonlinearStart = time.time()

        # model
        scaleNum = 1000
        model = gp.Model()

        # var [[[] for i in range(nums_noStop[t])] for t in range(realTime_horizon)]
        v = {}
        soc = {}
        p_b = {}
        p_ch = {}
        u_bin = {}
        p_disch = {}
        p_g = {}
        p_in = {}
        p_brake = {}
        SOC_tracked_error = {}

        obj_expr = gp.LinExpr()
        obj_L1_expr = gp.LinExpr()
        q_expr = gp.QuadExpr()
        l_expr = gp.LinExpr()
        tracked_expr = gp.QuadExpr()
        obj_bra_expr = gp.LinExpr()

        # new: squared SOC tracking, no L2 norm variable
        for t in range(realTime_horizon):
            # variables
            for i in dfs_noStop[t].index:
                if dfs_noStop[t].loc[i,'class']==1:
                    soc[t,i] = model.addVar(lb=params.soc_min, ub=params.soc_max, vtype=gp.GRB.CONTINUOUS, name='SOC_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_b[t,i] = model.addVar(lb=params.p_b_min, ub=params.p_b_max, vtype=gp.GRB.CONTINUOUS, name='P_Battery_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_ch[t,i] = model.addVar(lb=params.p_ch_min, ub=params.p_ch_max, vtype=gp.GRB.CONTINUOUS, name='P_Battery_Charge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_disch[t,i] = model.addVar(lb=0, ub=-float(params.p_disch_min), vtype=gp.GRB.CONTINUOUS, name='P_Battery_DisCharge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    if getattr(params, "rt_ch_interlock", "soft") == "binary":
                        _u = model.addVar(vtype=gp.GRB.BINARY, name='U_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))
                        u_bin[t, i] = _u
                        model.addConstr(p_ch[t,i] <= float(params.p_ch_max) * _u, name='U_ch_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))
                        model.addConstr(p_disch[t,i] <= (-float(params.p_disch_min)) * (1 - _u), name='U_dis_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'], t))

                    p_g[t,i] = model.addVar(lb=params.p_g_min, ub=params.p_g_max, vtype=gp.GRB.CONTINUOUS, name='P_to_Grid_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_in[t,i] = model.addVar(lb=params.p_in_min, ub=params.p_in_max, vtype=gp.GRB.CONTINUOUS, name='P_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    v[t,i] = model.addVar(lb=params.v_tss_min, ub=params.v_tss_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                    ## objective function expr
                    obj_expr.addTerms(df_price[t]*params.delta_t, p_in[t,i])
                    ## objective L1 expr
                    obj_L1_expr.addTerms(params.delta_t,p_ch[t,i])
                    obj_L1_expr.addTerms(params.delta_t,p_disch[t,i])
                    ## track_error
                    SOC_tracked_error[t,i] = model.addVar(lb=-_track_soc_bound, ub=_track_soc_bound, vtype=gp.GRB.CONTINUOUS,name='Track_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    p_in_tracked_error[t,i] = model.addVar(lb=-200, ub=200, vtype=gp.GRB.CONTINUOUS,name='Track_p_in_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                elif dfs_noStop[t].loc[i,'class']==0:
                    v[t,i] = model.addVar(lb=params.v_train_min, ub=params.v_train_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                    p_brake[t,i] = model.addVar(lb=params.p_brake_min, ub=min(float(params.p_brake_max), max(0.0, -float(P[t][i]))), vtype=gp.GRB.CONTINUOUS,name='P_brake_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    obj_bra_expr.addTerms(1,p_brake[t,i])
                    pass

            # constraints
            for i in dfs_noStop[t].index:

                if dfs_noStop[t].loc[i,'class'] == 1:
                    ### 光伏发电和电池充放电效率损失
                    # p_b = p_ch/e - p_disch*e
                    model.addConstr(p_b[t,i] == p_ch[t,i]/params.battery_efficiency - p_disch[t,i]*params.battery_efficiency, name='PB_charge_discharge_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    ### soc
                    if t == 0:
                        model.addConstr(scaleNum*soc[t,i] == scaleNum*soc_0[i] + scaleNum*100*((p_ch[t,i]-p_disch[t,i])*params.delta_t)/(params.battery_max-params.battery_min))
                    elif t >= 1:
                        model.addConstr(scaleNum*soc[t,i] == scaleNum*soc[t-1,i] + scaleNum*100*((p_ch[t,i]-p_disch[t,i])*params.delta_t)/(params.battery_max-params.battery_min))

                    ### pv >= p + g
                    l_expr.addTerms(-1, p_b[t,i])
                    l_expr.addTerms(-1, p_g[t,i])
                    l_expr.addConstant(dfs_pv.iloc[t,i])
                    model.addConstr(scaleNum*l_expr == 0, name='PV_Balance_N{}_H{}'.format(i,t))
                    l_expr.clear()

                    ### b + g >= 0
                    model.addConstr(scaleNum*p_b[t,i] + scaleNum*p_g[t,i] >= scaleNum*min(0, dfs_pv.iloc[t,i]), name='BESS_Feasible_{}_H{}'.format(i,t))

                    ### p_in
                    l_expr.addTerms(params.Rs,p_in[t,i])
                    l_expr.addTerms(params.E,v[t,i])
                    model.addConstr(scaleNum*l_expr == scaleNum*params.E*params.E, name='P_IN_N{}_H{}'.format(i,t))
                    l_expr.clear()

                    ### power flow of station
                    #### q_expr = YVV - V_i^2/params.Rs
                    q_expr.addTerms(-1/params.Rs,v[t,i],v[t,i])
                    for j in range(nums_noStop[t]):
                        q_expr.addTerms(ys[t][i,j],v[t,i],v[t,j])

                    p_sum = 0 # PV 算重复了
                    if dfs_noStop[t].loc[i,'upStop'] > 0:
                        p_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'upStop'],'P'].values[0]
                    if dfs_noStop[t].loc[i,'downStop'] > 0 and dfs_noStop[t].loc[i,'downStop'] != dfs_noStop[t].loc[i,'upStop']:
                        p_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'downStop'],'P'].values[0]

                    l_expr.addTerms(params.E/params.Rs,v[t,i])
                    l_expr.addTerms(1,p_g[t,i])
                    # print(p_sum)
                    l_expr.addConstant(p_sum)

                    model.addQConstr(-q_expr == l_expr, name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    q_expr.clear()
                    l_expr.clear()

                    # tracked error
                    model.addConstr(SOC_tracked_error[t,i]==soc[t,i]-soc_tracked.iloc[t,i],name='track_error_N{}H{}'.format(dfs_noStop[t].loc[i,'name'],t))

                elif dfs_noStop[t].loc[i,'class'] == 0:
                    ### train braking power balance

                    ### power flow of train
                    for j in range(nums_noStop[t]):
                        q_expr.addTerms(ys[t][i,j],v[t,i],v[t,j])
                    l_expr.addTerms(-1,p_brake[t,i])
                    model.addQConstr((q_expr+l_expr) == P[t][i], name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                    q_expr.clear()
                    l_expr.clear()
        # new: no addGenConstrNorm; squared errors are in the objective
        # objective function
        model.setObjective(
            params.realTime_weight_track * gp.quicksum(err * err for err in SOC_tracked_error.values())
            + params.realTime_weight_brake*obj_bra_expr
            + params.realTime_weight_p_in*obj_expr
            + params.realTime_weight_L1*obj_L1_expr,
            sense=gp.GRB.MINIMIZE,
        )

        time_nonlinearModel = time.time()

        for k, v in params.onlineNonlinearGpParams.items():
            model.setParam(k, v)

        time_sloveLeft = nonlinearTime - (time.time() - time_linearEnd)

        if time_sloveLeft < 0.2:
            # 添加到list中
            real_vs_list.append(vs_entry)
            real_socs_list.append(socs_entry)
            real_p_gs_list.append(p_gs_entry)
            real_p_ins_list.append(p_ins_entry)
            real_p_bs_list.append(p_bs_entry)
            real_p_chs_list.append(p_chs_entry)
            real_p_dischs_list.append(p_dischs_entry)
            real_p_brakes_list.append(p_brakes_entry)
            # 维护上一个时刻的 SOC
            soc_0 = [socs_entry[f"SOC_N{i}"] for i in range(1,params.nums_Tss+1)]
            continue

        model.setParam('TimeLimit', time_sloveLeft)
        model.setParam("MIPGap", 0.1)
        model.write(str(_CPLX_GRB_DIR / "realTime_cplx_nonlinear.LP"))

        #--- 热启动
        # 第二阶段初始化时加载起始点
        for x in model.getVars():
            if x.VarName in linear_solution:
                x.Start = linear_solution[x.VarName]  # 关键热启动语句

        model.optimize()
        time_nonlinearSlove = time.time()
        try:
            gaps.loc[current_t, "nonlinear"] = model.MIPGap
        except Exception:
            gaps.loc[current_t, "nonlinear"] = float("nan")

        # 与线性段相同：用 X 可读性判断，不单靠 SolCount
        if not _gurobi_primal_X_readable(model):
            _try_cplx_failure_dump(
                failure_dump_root,
                "nonlinear",
                f"no_readable_primal_gurobi_status_{model.status}",
                current_t,
                realTime_horizon,
                model,
                PV_Price,
                dfs,
                dfs_noStop,
                ys,
                soc_tracked,
                p_in_tracked,
                soc_0,
                params,
            )
            real_vs_list.append(vs_entry)
            real_socs_list.append(socs_entry)
            real_p_gs_list.append(p_gs_entry)
            real_p_ins_list.append(p_ins_entry)
            real_p_bs_list.append(p_bs_entry)
            real_p_chs_list.append(p_chs_entry)
            real_p_dischs_list.append(p_dischs_entry)
            real_p_brakes_list.append(p_brakes_entry)
            soc_0 = [socs_entry[f"SOC_N{i}"] for i in range(1, params.nums_Tss + 1)]
            model.dispose()
            continue



        # # 获取求解信息
        for x in model.getVars():
            if ('Volt' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'Volt_N(\d+)_H(\d+)',x.VarName)
                # real_vs.loc['H'+str(current_t),'Volt_N'+match.group(1)] = x.X
                vs_entry[f'Volt_N{match.group(1)}'] = x.X


            elif ('SOC' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'SOC_N(\d+)_H(\d+)',x.VarName)
                # real_socs.loc['H'+str(current_t),'SOC_N'+match.group(1)] = x.X
                socs_entry[f'SOC_N{match.group(1)}'] = x.X

            elif ('P_to_Grid' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'P_to_Grid_N(\d+)_H(\d+)',x.VarName)
                # real_p_gs.loc['H'+str(current_t),'P_to_Grid_N'+match.group(1)] = x.X
                p_gs_entry[f'P_to_Grid_N{match.group(1)}'] = x.X

            elif ('P_from_Source' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'P_from_Source_N(\d+)_H(\d+)',x.VarName)
                # real_p_ins.loc['H'+str(current_t),'P_from_Source_N'+match.group(1)] = x.X
                p_ins_entry[f'P_from_Source_N{match.group(1)}'] = x.X

            elif ('J_from_Source' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'J_from_Source_N(\d+)_H(\d+)',x.VarName)
                # real_j_ins.loc['H'+str(current_t),'J_from_Source_N'+match.group(1)] = x.X
                j_ins_entry[f'J_from_Source_N{match.group(1)}'] = x.X

            elif ('P_Battery_N' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'P_Battery_N(\d+)_H(\d+)',x.VarName)
                # real_p_bs.loc['H'+str(current_t),'P_Battery_N'+match.group(1)] = x.X
                p_bs_entry[f'P_Battery_N{match.group(1)}'] = x.X

            elif 'P_Battery_Charge' in x.VarName and ('H0' in x.VarName):
                match = re.match(r'P_Battery_Charge_N(\d+)_H(\d+)',x.VarName)
                # real_p_chs.loc['H'+str(current_t),'P_Battery_Charge_N'+match.group(1)] = x.X
                p_chs_entry[f'P_Battery_Charge_N{match.group(1)}'] = x.X

            elif 'P_Battery_DisCharge' in x.VarName and ('H0' in x.VarName):
                match = re.match(r'P_Battery_DisCharge_N(\d+)_H(\d+)',x.VarName)
                # real_p_dischs.loc['H'+str(current_t),'P_Battery_DisCharge_N'+match.group(1)] = x.X
                p_dischs_entry[f'P_Battery_DisCharge_N{match.group(1)}'] = x.X

            elif ('P_brake' in x.VarName) and ('H0' in x.VarName):
                match = re.match(r'P_brake_N(\d+)_H(\d+)',x.VarName)
                # real_p_brakes.loc['H'+str(current_t),'P_brake_N'+match.group(1)] = x.X
                p_brakes_entry[f'P_brake_N{match.group(1)}'] = x.X

            else:
                pass

        # 添加到list中
        real_vs_list.append(vs_entry)
        real_socs_list.append(socs_entry)
        real_p_gs_list.append(p_gs_entry)
        real_p_ins_list.append(p_ins_entry)
        real_p_bs_list.append(p_bs_entry)
        real_p_chs_list.append(p_chs_entry)
        real_p_dischs_list.append(p_dischs_entry)
        real_p_brakes_list.append(p_brakes_entry)
        # 维护上一个时刻的 SOC
        soc_0 = [socs_entry[f"SOC_N{i}"] for i in range(1,params.nums_Tss+1)]

        time_list = [time_nonlinearModel-time_nonlinearStart
                    , time_nonlinearSlove-time_linearModel]
        # print('读取 DFs 耗时: {} s\n计算 dfs 和 Y 耗时: {} s\n建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[0],time_list[1],time_list[2],time_list[3]))
        print('建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[0],time_list[1]))
        df_time.loc[current_t,['nonlinearModel_time', 'nonlinearSolve_time']] = [time_list[0], time_list[1]]
        model.dispose()

    # 转换list为DataFrame
    def list_to_df(data_list):
        if not data_list:
            return pd.DataFrame()
        df = pd.DataFrame(data_list)
        df.set_index('index', inplace=True)
        return df

    real_vs = list_to_df(real_vs_list)
    real_socs = list_to_df(real_socs_list)
    real_p_ins = list_to_df(real_p_ins_list)
    real_p_gs = list_to_df(real_p_gs_list)
    real_p_bs = list_to_df(real_p_bs_list)
    real_p_chs = list_to_df(real_p_chs_list)
    real_p_dischs = list_to_df(real_p_dischs_list)
    real_p_brakes = list_to_df(real_p_brakes_list)
    real_j_ins = list_to_df(real_j_ins_list)


    # stopping train voltage recover
    for col in real_vs.columns[11:]:
        match = re.match(r'Volt_N(\d+)',col)
        num_train = int(match.group(1))
        for idx in real_vs[col].index:
            if pd.isna(real_vs.loc[idx,col]):
                match = re.match(r'H(\d+)',idx)
                num_horizon = int(match.group(1))
                current_DF = DFs[num_horizon]
                if num_train in current_DF['name'].values:
                    stoppingTss = current_DF.loc[current_DF['name']==num_train,'stopping'].values[0]
                    if stoppingTss > 0 :
                        # print(stoppingTss)
                        real_vs.loc[idx,col] = real_vs.loc[idx,'Volt_N'+str(stoppingTss)]
            else: pass
    # real_socs.reset_index(drop=True, inplace=True)
    # real_socs.index = list(i+1 for i in real_socs.index.values)
    # real_socs.loc[0,:] = soc_0
    return {'vs':real_vs
            ,'p_ins': real_p_ins
            ,'SOCs': real_socs
            ,'p_gs': real_p_gs
            ,'p_bs': real_p_bs
            ,'p_chs':real_p_chs
            ,'p_dischs':real_p_dischs
            ,'p_bras': real_p_brakes
            ,'df_time':df_time}
