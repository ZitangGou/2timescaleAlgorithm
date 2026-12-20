#!/usr/bin/env python
# -*- encoding: utf-8 -*-
'''
@File    :   power_flow_lin.py
@Time    :   2025/02/20 20:28:21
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

def power_flow_lin(power_flow_start, power_flow_horizon, DFs, DFs_noStop, PV_Price, Ys, params, in_PV = False):
    ### simulation
    current_t = power_flow_start
    horizon = power_flow_horizon
    current_t += 0

    # DF and Y computing time
    time_DF_read = time.time() # DF and Y computing time

    # horizon list
    dfs = DFs[current_t:current_t+horizon]
    dfs_noStop = DFs_noStop[current_t:current_t+horizon]
    dfs_pv = PV_Price.loc[current_t:current_t+horizon-1, 'PV'].values # convert to unit MW
    ys = Ys[current_t:current_t+horizon]
    time_df_read = time.time() # dfs time

    ####### GUROBI #######
    nums_noStop = np.zeros(shape=horizon,dtype='int64')
    nums_Tss = dfs[0]['class'].sum()

    I_rated = {}
    for t in range(horizon):
        nums_noStop[t] = len(dfs_noStop[t].index.values)
        I_rated[t] = dfs_noStop[t]['I_rated'].values # convert to unit MW

    # var [[[] for i in range(nums_noStop[t])] for t in range(horizon)]
    v = {}
    p_in = {}
    j_in = {}

    PF_vs_lin = pd.DataFrame(columns=['Volt_N{}'.format(i) for i in range(1,nums_Tss+1)])
    PF_p_ins_lin = pd.DataFrame(columns=['P_from_Source_N{}'.format(i) for i in range(1,nums_Tss+1)])
    PF_j_ins_lin = pd.DataFrame(columns=['J_from_Source_N{}'.format(i) for i in range(1,nums_Tss+1)])
    for t in range(horizon):
        clear_output(wait=True)
        print('这是第 {} 次求解\n'.format(t))
        # model
        model = gp.Model()

        # variables
        for i in dfs_noStop[t].index:
            if dfs_noStop[t].loc[i,'class']==1:
                p_in[t,i] = model.addVar(lb=params.p_in_min, ub=params.p_in_max, vtype=gp.GRB.CONTINUOUS, name='P_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                j_in[t,i] = model.addVar(lb=params.j_in_min, ub=params.j_in_max, vtype=gp.GRB.CONTINUOUS, name='J_from_Source_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                v[t,i] = model.addVar(lb=params.v_tss_min, ub=params.v_tss_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
            elif dfs_noStop[t].loc[i,'class']==0:
                v[t,i] = model.addVar(lb=params.v_tss_min, ub=params.v_tss_max, name='Volt_N{}_H{}'.format(str(dfs_noStop[t].loc[i,'name']),t))
                pass

        # constraints
        for i in dfs_noStop[t].index:
            if dfs_noStop[t].loc[i,'class'] == 1:
                l_expr = gp.LinExpr()
                ### j_in
                l_expr.addConstant(1/params.Rs,params.E)
                l_expr.addTerms(-1/params.Rs,v[t,i])
                model.addConstr(l_expr == j_in[t,i], name='I_IN_N{}_H{}'.format(i,t))
                l_expr.clear()

                ### power flow of station
                YV_expr = gp.LinExpr()
                for j in range(nums_noStop[t]):
                    YV_expr.addTerms(ys[t][i,j],v[t,j])

                j_sum = I_rated[t][i]
                if in_PV:
                    p_sum = dfs_pv[t]
                else:
                    p_sum = 0
                p_sum = 0
                j_sum += p_sum/params.E
                if dfs_noStop[t].loc[i,'upStop'] > 0:
                    j_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'upStop'],'I_rated'].values[0]
                if dfs_noStop[t].loc[i,'downStop'] > 0 and dfs_noStop[t].loc[i,'downStop'] != dfs_noStop[t].loc[i,'upStop']:
                    j_sum -= dfs[t].loc[dfs[t]['name']==dfs_noStop[t].loc[i,'downStop'],'I_rated'].values[0]

                l_expr.addTerms(1, j_in[t,i])
                # print(j_sum)
                l_expr.addConstant(j_sum)

                model.addConstr(-YV_expr == l_expr, name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                YV_expr.clear()
                l_expr.clear()
                j_sum = 0

            elif dfs_noStop[t].loc[i,'class'] == 0:
                ### power flow of train
                for j in range(nums_noStop[t]):
                    YV_expr.addTerms(ys[t][i,j], v[t,j])
                model.addConstr(-YV_expr== -I_rated[t][i], name='PF_N{}_H{}'.format(dfs_noStop[t].loc[i,'name'],t))
                YV_expr.clear()
                l_expr.clear()

        # objective function
        model.setObjective(1, sense=gp.GRB.MINIMIZE)

        model.setParam('OutputFlag',0)
        model.setParam('PreSolve',1)
        model.setParam('NumericFocus',0)
        model.setParam('FeasibilityTol',1e-9)
        model.params.MIPGap = 0.001
        time_model = time.time()

        model.optimize()
        time_slove = time.time()

        # 获取求解信息
        for x in model.getVars():
            if 'Volt' in x.VarName:
                match = re.match(r'Volt_N(\d+)_H(\d+)',x.VarName)
                PF_vs_lin.loc['H'+match.group(2),'Volt_N'+match.group(1)] = x.X
                # PF_vs_lin.append(x.X)
            elif 'P_from_Source' in x.VarName:
                match = re.match(r'P_from_Source_N(\d+)_H(\d+)',x.VarName)
                PF_p_ins_lin.loc['H'+match.group(2),'P_from_Source_N'+match.group(1)] = x.X
                # PF_p_ins_lin.append(x.X)
            elif 'J_from_Source' in x.VarName:
                match = re.match(r'J_from_Source_N(\d+)_H(\d+)',x.VarName)
                PF_j_ins_lin.loc['H'+match.group(2),'P_from_Source_N'+match.group(1)] = x.X
            else:
                print('遗漏了变量')

        # stopping train voltage recover
        for col in PF_vs_lin.columns[11:]:
            match = re.match(r'Volt_N(\d+)',col)
            num_train = int(match.group(1))
            for idx in PF_vs_lin[col].index:
                if pd.isna(PF_vs_lin.loc[idx,col]):
                    match = re.match(r'H(\d+)',idx)
                    num_horizon = int(match.group(1))
                    current_DF = DFs[num_horizon]
                    if num_train in current_DF['name'].values:
                        stoppingTss = current_DF.loc[current_DF['name']==num_train,'stopping'].values[0]
                        if stoppingTss > 0 :
                            # print(stoppingTss)
                            PF_vs_lin.loc[idx,col] = PF_vs_lin.loc[idx,'Volt_N'+str(stoppingTss)]
                else: pass

        time_list = [ time_df_read-time_DF_read
                    , time_model-time_df_read
                    , time_slove-time_model]
        # print('读取 DFs 耗时: {} s\n计算 dfs 和 Y 耗时: {} s\n建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[0],time_list[1],time_list[2],time_list[3]))
        model.dispose()
        print('建模耗时: {} s\n求解耗时: {} s\n'.format(time_list[1],time_list[2]))

    PF_data_lin = {'vs':PF_vs_lin.astype('float')
                   , 'p_ins':PF_p_ins_lin.astype('float')
                   , 'j_ins':PF_j_ins_lin.astype('float')}
    return PF_data_lin
