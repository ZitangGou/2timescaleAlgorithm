"""Optional complete linear-model initial values for the unchanged NL problem."""
MODES=('legacy_h0','full_linear_start','full_linear_pstart')


def capture_linear_values(model):
    values={}
    for x in model.getVars():
        # Linear tracking error is ref-SOC; nonlinear is SOC-ref.
        values[x.VarName]=-float(x.X) if x.VarName.startswith('Track_N') else float(x.X)
    return values


def apply_initial_values(model,legacy,complete,mode):
    if mode not in MODES:raise ValueError(mode)
    counts=dict(warm_start_mode=mode,warm_start_vars=0,warm_pstart_vars=0)
    for x in model.getVars():
        starts=complete if mode=='full_linear_start' else legacy
        if x.VarName in starts:
            x.Start=starts[x.VarName];counts['warm_start_vars']+=1
        if mode=='full_linear_pstart' and x.VarName in complete:
            x.PStart=complete[x.VarName];counts['warm_pstart_vars']+=1
    return counts
