"""Release only the upper SOC tracking penalty during forecast regeneration."""
import numpy as np
import pandas as pd
import gurobipy as gp


def load_regen_mask(path, shape):
    frame = pd.read_csv(path)
    net = frame[[c for c in frame if not c.startswith('Unnamed') and c != 'index']].to_numpy(float)
    if net.shape != shape or not np.isfinite(net).all():
        raise ValueError('Regeneration forecast must match the full action timeline/stations')
    # Numerical zero tolerance, not a tuned decision threshold or free-energy
    # certificate. The original network equations remain in both MPC stages.
    return net < -1e-6


def regen_gated_penalty(model, errors, weight, mask, shortfall_sign):
    if shortfall_sign not in [-1, 1]:
        raise ValueError('Invalid tracking-error orientation')
    if weight == 0:
        return gp.QuadExpr()
    errors = list(errors)
    mask = np.asarray(mask, bool).ravel()
    if len(errors) != len(mask):
        raise ValueError('Regeneration mask/error ordering mismatch')
    expression = gp.QuadExpr()
    for j, (error, release_upper) in enumerate(zip(errors, mask)):
        if release_upper:
            shortfall = model.addVar(lb=0, name=f'regen_shortfall_{j}')
            model.addConstr(shortfall >= shortfall_sign * error)
            expression += weight * shortfall * shortfall
        else:
            expression += weight * error * error
    return expression
