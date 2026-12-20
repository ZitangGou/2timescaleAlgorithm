"""Convex squared distance to an offline lower/upper SOC reference corridor."""
import numpy as np
import pandas as pd
import gurobipy as gp


def load_widths(reference,path):
    upper=np.asarray(reference,float)
    d=pd.read_csv(path)
    lower=d[[c for c in d if not c.startswith('Unnamed') and c!='index']].to_numpy(float)
    if lower.shape!=upper.shape or not np.isfinite(lower).all():
        raise ValueError('Corridor lower reference must match full upper reference')
    if lower.min()< -1e-7 or lower.max()>100+1e-7:
        raise ValueError('Corridor outside physical SOC range')
    width=upper-lower
    if width.min()< -1e-7:
        raise ValueError('Lower reference exceeds upper reference')
    return np.maximum(width,0)


def corridor_penalty(model,errors,weight,widths,shortfall_sign):
    if shortfall_sign not in [-1,1]:
        raise ValueError('Invalid tracking-error orientation')
    if weight==0:
        return gp.QuadExpr()
    errors=list(errors);widths=np.asarray(widths,float).ravel()
    if len(errors)!=len(widths) or not np.isfinite(widths).all() or (widths<0).any():
        raise ValueError('Corridor width/error ordering mismatch')
    expression=gp.QuadExpr()
    for j,(error,width) in enumerate(zip(errors,widths)):
        if width<=1e-10:
            expression+=weight*error*error
        else:
            # For shortfall e=upper-SOC, minimizing (e-offset)^2 over
            # offset in [0,width] gives distance(SOC,[lower,upper])^2.
            offset=model.addVar(lb=0,ub=float(width),name=f'corridor_offset_{j}')
            residual=shortfall_sign*error-offset
            expression+=weight*residual*residual
    return expression
