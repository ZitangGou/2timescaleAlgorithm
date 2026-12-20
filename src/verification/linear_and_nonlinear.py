import gurobipy as gp
import numpy as np
def build_linear(window, params, env):
    dfs = window['dfs']
    dfs_noStop = window['active']
    ys = window['ys']
    dfs_pv = window['pv'].drop(columns=['PRICE', 'time'], errors='ignore')
    df_price = window['pv']['PRICE'].to_numpy()
    soc_tracked = window['reference'].iloc[1:].reset_index(drop=True)
    soc_0 = window['initial_soc']
    realTime_horizon = 15
    scaleNum = 1000
    nums_noStop = np.array([len(d) for d in dfs_noStop], dtype=int)
    P = {t: d['P'].to_numpy() for t, d in enumerate(dfs_noStop)}
    p_in_tracked_error = {}

    # model
    model = gp.Model(env=env)
    # var [[[] for i in range(nums_noStop[t])] for t in range(realTime_horizon)]
    v = {}
    soc = {}
    p_b = {}
    p_ch = {}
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


    return model

def build_nonlinear(window, params, env):
    dfs = window['dfs']
    dfs_noStop = window['active']
    ys = window['ys']
    dfs_pv = window['pv'].drop(columns=['PRICE', 'time'], errors='ignore')
    df_price = window['pv']['PRICE'].to_numpy()
    soc_tracked = window['reference'].iloc[1:].reset_index(drop=True)
    soc_0 = window['initial_soc']
    realTime_horizon = 15
    scaleNum = 1000
    nums_noStop = np.array([len(d) for d in dfs_noStop], dtype=int)
    P = {t: d['P'].to_numpy() for t, d in enumerate(dfs_noStop)}
    p_in_tracked_error = {}

    # model
    scaleNum = 1000
    model = gp.Model(env=env)

    # var [[[] for i in range(nums_noStop[t])] for t in range(realTime_horizon)]
    v = {}
    soc = {}
    p_b = {}
    p_ch = {}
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

                p_g[t,i] = model.addVar(lb=params.p_g_min, ub=params.p_g_max, vtype=gp.GRB.CONTINUOUS, name='P_to_Grid_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                p_in[t,i] = model.addVar(lb=params.p_in_min, ub=params.p_in_max, vtype=gp.GRB.CONTINUOUS, name='P_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                v[t,i] = model.addVar(lb=params.v_tss_min, ub=params.v_tss_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                ## objective function expr
                obj_expr.addTerms(df_price[t]*params.delta_t, p_in[t,i])
                ## objective L1 expr
                obj_L1_expr.addTerms(params.delta_t,p_ch[t,i])
                obj_L1_expr.addTerms(params.delta_t,p_disch[t,i])
                ## track_error
                SOC_tracked_error[t,i] = model.addVar(lb=-20, ub=20, vtype=gp.GRB.CONTINUOUS,name='Track_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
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


    return model
