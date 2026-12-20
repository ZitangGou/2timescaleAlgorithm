"""Offline phase labels for existing H15 tracking; no extra control time scale."""
import numpy as np
import gurobipy as gp


def charge_phase_mask(reference, capacity_kwh, block_seconds=3600,
                      horizon_seconds=15, discharge_power_mw=3.):
    r=np.asarray(reference,float)
    if r.ndim!=2 or len(r)<2 or not np.isfinite(r).all():
        raise ValueError('Finite two-dimensional full SOC reference required')
    if not isinstance(block_seconds,int) or block_seconds<1:
        raise ValueError('Positive integer phase block required')
    if capacity_kwh<=0 or horizon_seconds<=0 or discharge_power_mw<=0:
        raise ValueError('Positive original battery/horizon parameters required')
    # A net movement smaller than one existing-H15 discharge packet is a hold
    # phase, not a reason to disable tracking for a whole hour. This avoids
    # classifying tiny endpoint differences as a macro inventory-release plan.
    packet_pp=100*discharge_power_mw*horizon_seconds/(3.6*capacity_kwh)
    n=len(r)-1;mask=np.ones((n,r.shape[1]),bool)
    for start in range(0,n,block_seconds):
        end=min(n,start+block_seconds)
        # Labels are computed offline once. The extra1e-6pp is numerical zero.
        mask[start:end]=r[end]-r[start]>=-packet_pp-1e-6
    return mask


def charge_phase_penalty(model,errors,weight,mask):
    if weight==0:
        return gp.QuadExpr()
    errors=list(errors);mask=np.asarray(mask,bool).ravel()
    if len(errors)!=len(mask):
        raise ValueError('Charge-phase mask/error ordering mismatch')
    return weight*gp.quicksum(error*error for error,active in zip(errors,mask) if active)
