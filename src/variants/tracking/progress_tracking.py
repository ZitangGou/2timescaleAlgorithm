"""Allow getting ahead of a moving SOC plan; flat targets remain two-sided."""
import numpy as np
import gurobipy as gp


def reference_directions(reference):
    r=np.asarray(reference,dtype=float)
    if r.ndim!=2 or len(r)<2:raise ValueError('Initial state and at least one target required')
    delta=np.diff(r,axis=0)
    return np.where(delta>1e-9,1,np.where(delta< -1e-9,-1,0))


def progress_penalty(model,errors,weight,directions,shortfall_sign):
    if shortfall_sign not in [-1,1]:raise ValueError('Invalid error orientation')
    if weight==0:return gp.QuadExpr()
    e=list(errors);d=np.asarray(directions).ravel()
    if len(e)!=len(d):raise ValueError('Reference direction/stage variable mismatch')
    expression=gp.QuadExpr()
    for j,(err,direction) in enumerate(zip(e,d)):
        if direction==0:
            expression+=weight*err*err
        elif direction in [-1,1]:
            lag=model.addVar(lb=0,name=f'progress_lag_{j}')
            # rising: penalize SOC below ref; falling: penalize SOC above ref
            model.addConstr(lag>=int(direction)*shortfall_sign*err)
            expression+=weight*lag*lag
        else:raise ValueError('Direction must be -1, 0 or 1')
    return expression
