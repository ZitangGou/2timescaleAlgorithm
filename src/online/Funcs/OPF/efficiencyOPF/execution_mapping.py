"""Execution mapping: net p_b -> physical charge/discharge with power/SOC clamps."""
from dataclasses import dataclass

@dataclass
class Battery:
    p_ch_max_mw: float = 3.0
    p_dis_max_mw: float = 3.0
    eta: float = 0.9
    capacity_mwh: float = 0.5
    soc_min: float = 0.0
    soc_max: float = 100.0

@dataclass
class ExecResult:
    p_b_req: float
    p_b_exec: float
    p_ch_exec: float
    p_dis_exec: float
    soc_next: float
    charge_limited: bool
    discharge_limited: bool
    soc_limited: bool

def map_pb(p_b_req: float, soc: float, dt: float, b: Battery) -> ExecResult:
    """Map requested net battery power (MW, >0 charge) to physical action.

    p_b = p_ch/eta - p_dis*eta, SOC uses p_ch - p_dis.
    Clamp by converter power and SOC headroom. Never allows simultaneous
    charge/discharge because p_ch and p_dis are derived from positive/negative
    parts of the clamped p_b.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    soc = min(max(soc, b.soc_min), b.soc_max)
    # p_b bounds from converter limits
    pb_hi_conv = b.p_ch_max_mw / b.eta
    pb_lo_conv = -b.p_dis_max_mw * b.eta
    # p_b bounds from SOC headroom over one step
    e_cap = b.capacity_mwh
    pb_hi_soc = max(0.0, (b.soc_max - soc) / 100.0 * e_cap * 3600.0 / dt) / b.eta
    pb_lo_soc = -max(0.0, (soc - b.soc_min) / 100.0 * e_cap * 3600.0 / dt) * b.eta
    pb_hi = min(pb_hi_conv, pb_hi_soc)
    pb_lo = max(pb_lo_conv, pb_lo_soc)
    p_b_exec = min(max(p_b_req, pb_lo), pb_hi)
    p_ch = b.eta * max(p_b_exec, 0.0)
    p_dis = max(-p_b_exec, 0.0) / b.eta
    soc_next = soc + 100.0 * (p_ch - p_dis) * dt / 3600.0 / e_cap
    return ExecResult(p_b_req=p_b_req, p_b_exec=p_b_exec, p_ch_exec=p_ch,
                      p_dis_exec=p_dis, soc_next=soc_next,
                      charge_limited=p_b_req > pb_hi + 1e-12,
                      discharge_limited=p_b_req < pb_lo - 1e-12,
                      soc_limited=(pb_hi_soc < pb_hi_conv - 1e-12) or (pb_lo_soc > pb_lo_conv + 1e-12))
