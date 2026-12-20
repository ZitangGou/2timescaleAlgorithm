"""Offline reference-conditioned operating bounds, below unchanged hardware3MW."""
import numpy as np
import pandas as pd
from charge_phase_tracking import charge_phase_mask


def make_charge_caps(reference, capacity_kwh, nominal_net_load, pv,
                     power_limit=3., efficiency=.9):
    r = np.asarray(reference, float)
    net, pv = np.asarray(nominal_net_load, float), np.asarray(pv, float)
    shape = (len(r)-1, r.shape[1])
    if net.shape != shape or pv.shape != shape or not np.isfinite(net).all() or not np.isfinite(pv).all():
        raise ValueError('Finite full-horizon net/PV arrays required')
    if power_limit <= 0 or not 0 < efficiency <= 1:
        raise ValueError('Physical power/efficiency required')
    release = ~charge_phase_mask(r, capacity_kwh, discharge_power_mw=power_limit)
    # Keep enough nominal battery charging capability to absorb positive local
    # PV, which this controller cannot curtail. Historical small negative PV
    # readings stay unchanged in net load/model inputs; they need no absorption.
    # This allowance is not network feasibility proof.
    allowance = np.minimum(power_limit, efficiency*np.maximum(np.maximum(-net, 0), pv))
    return np.where(release, allowance, power_limit)


def load_charge_caps(path, shape, power_limit=3.):
    frame = pd.read_csv(path)
    caps = frame[[c for c in frame if not c.startswith('Unnamed') and c != 'index']].to_numpy(float)
    if caps.shape != shape or not np.isfinite(caps).all():
        raise ValueError('Charge cap must match the full action timeline/stations')
    if caps.min() < 0 or caps.max() > power_limit+1e-9:
        raise ValueError('Charge cap exceeds original nonnegative hardware bounds')
    return caps


def charge_upper(caps, step, station, power_limit, tracking_weight):
    if caps is None or tracking_weight == 0:
        return power_limit
    return min(power_limit, float(caps[step, station]))
