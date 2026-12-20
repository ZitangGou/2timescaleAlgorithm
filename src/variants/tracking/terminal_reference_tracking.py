"""Move the existing SOC-error penalty to the unchanged MPC horizon endpoint.

The sum of temporal weights remains H. This is a reference-tracking loss,
not a future economic value estimate or an additional horizon/optimizer.
"""
import gurobipy as gp


def terminal_reference_penalty(errors, weight, horizon, stations):
    errors=list(errors)
    if horizon<1 or stations<1 or len(errors)!=horizon*stations:
        raise ValueError('Tracking errors must follow the original time-major station order')
    if weight==0:
        return gp.QuadExpr()
    return weight*horizon*gp.quicksum(e*e for e in errors[-stations:])
