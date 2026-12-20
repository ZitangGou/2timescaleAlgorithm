"""Reference-conditioned convex throughput shape; scalar L1 stays unchanged.

Planned directional net transfer has a capped allowance. Adding the same
delta to charge and discharge always costs 2*L1*delta, as in the original
regularizer. Opposite-direction net power is penalized more strongly.
"""
import gurobipy as gp
import numpy as np


def planned_power(reference,params):
    r=np.asarray(reference,dtype=float)
    if r.ndim!=2 or len(r)==0:raise ValueError('Nonempty 2D SOC reference required')
    # At the physical day's final second there is no next reference sample.
    # That stage has a neutral allowance, preserving the standard L1 term.
    a=np.diff(r,axis=0,append=r[-1:])*(params.battery_max-params.battery_min)/(100*params.delta_t)
    return np.clip(a,params.p_disch_min,params.p_ch_max)


def throughput_penalty(model,p_ch,p_dis,reference,params,mode,legacy_expression):
    if mode not in ['standard','planned_direction','planned_direction_aligned','planned_horizon_aligned']:raise ValueError(mode)
    if mode=='standard' or params.realTime_weight_track==0:
        return params.realTime_weight_L1*legacy_expression
    a=planned_power(reference,params)
    if mode=='planned_horizon_aligned':
        expression=gp.LinExpr()
        h=1+max(t for t,i in p_ch)
        if len(reference)<h+1:raise ValueError('Pooled allowance requires predecessor and allH targets')
        for i in sorted({i for t,i in p_ch}):
            C=gp.quicksum(params.delta_t*ch for (t,j),ch in p_ch.items() if j==i)
            D=gp.quicksum(params.delta_t*dis for (t,j),dis in p_dis.items() if j==i)
            # Same original per-step hardware clipping, then sum only within
            # the existing H<=15 horizon. No additional control time scale.
            target=float(np.sum(a[:h,i])*params.delta_t)
            if abs(target)<1e-9:
                expression+=C+D
            else:
                excess=model.addVar(lb=0,name=f'planned_horizon_excess_{i}')
                if target>0:
                    model.addConstr(excess>=C-D-target)
                    expression+=2*D+excess
                else:
                    model.addConstr(excess>=D-C+target)
                    expression+=2*C+excess
        return params.realTime_weight_L1*expression
    expression=gp.LinExpr()
    for (t,i),ch in p_ch.items():
        dis=p_dis[t,i]
        target=float(a[t,i])
        if abs(target)<1e-9:
            expression+=ch+dis
        else:
            excess=model.addVar(lb=0,name=f'planned_excess_{t}_{i}')
            if target>0:
                model.addConstr(excess>=ch-dis-target)
                expression+=2*dis+excess
            else:
                model.addConstr(excess>=dis-ch+target)
                expression+=2*ch+excess
    return params.realTime_weight_L1*params.delta_t*expression
