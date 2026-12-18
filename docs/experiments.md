# Model and experiments

## Two timescales

The preliminary power flow fixes the train timetable, sets PV, battery power and braking dissipation to zero, and grounds the return rail at each substation. The planner averages source imports over each scheduling interval. At each substation it balances assigned load against source imports plus the net PV and battery injection. The initial and terminal SOC are 50%. The planner reserves 10% of the 3 MW charge and discharge ratings. Linear interpolation provides one-second SOC references.

Real-time dispatch uses the actual train and PV inputs over the prediction window. The controller solves a quadratic program with linearized network constraints. It supplies first-step voltage, battery, injection and braking variables as initial values for nonlinear refinement. Only the first second of the selected plan is executed. Its battery powers advance SOC for the next window.

| Parameter | Default |
| --- | --- |
| Battery capacity and one-way efficiency | 500 kWh per station and 0.9 in each direction |
| SOC limits | 0–100% |
| Source voltage and resistance | 1.593 kV and 0.02 Ω |
| Station and train voltage bounds | 1.2–1.593 kV and 1.2–1.75 kV |
| Train voltage for the linear approximation | 1.585 kV |
| Catenary and rail resistances | 0.03 and 0.02 Ω/km |
| Day-ahead purchase and throughput coefficients | 20 and 7 |
| Online purchase, throughput, braking and squared SOC error coefficients | 50, 20, 300 and 1 |
| Prediction horizon | 15 seconds for normal runs and 4 for the demo |

For a battery with capacity B in kWh, the one-second SOC increment in percentage points is `100 (charge − discharge)/(3.6 B)`. Both powers are nonnegative battery-side MW in the output. Net network draw is `charge/0.9 − 0.9 discharge`. A positive value means charging. The continuous formulation penalizes throughput and can exhibit overlap. Binary mode enforces mutually exclusive operation and sets the corresponding throughput coefficient to zero.

## Selecting a study

* `run --scheme coupled` uses continuous variables, a one-second budget and a nonlinear tracking error limit of 20 percentage points. The linear phase uses 200 points. Use `--bound 200` to make the nonlinear bound inactive for bounded SOC references.
* `run --scheme binary` uses binary mode in both stages, a two-second budget and a 200-point tracking bound. Override the planning formulation with `--planner continuous` or `--planner binary`.
* `run --scheme station` computes station-side supplies with PV and no BESS, then fixes them for the local balances. It allows curtailment and penalizes reverse imports and excess voltage with weights of 500 each. This benchmark uses the SOC reference at the start of each interval and clips net PV inputs to nonnegative values when scheduling. The coupled approaches track the end of the interval.
* `run --one-way` converts the continuous nonlinear net battery power to one direction, with power and SOC clipping. Fallback steps keep the linear command.
* `ablation` switches the tracking weight between 0 and 1 at a 200-point bound in both formulations, holding other settings fixed within each pair. The binary planning problem is solved once.
* `run --tracking 40` gives greater weight to day-ahead guidance in forecast sensitivity tests. For scaling studies, generate 22 or 33 stations and compare `--horizon 15` with `--horizon 8` on the same inputs.

### Reuse an SOC plan

~~~bash
python -m rail_dispatch run ../rail-demo/inputs --horizon 4 --soc-nodes ../rail-demo/continuous_soc_nodes.csv --interpolation hold --out ../rail-hold
python -m rail_dispatch run ../rail-demo/inputs --horizon 4 --soc-nodes ../rail-demo/continuous_soc_nodes.csv --interpolation quadratic --out ../rail-quadratic
~~~

Linear, zero-order hold and quadratic interpolation can use identical saved nodes. Supply a file with columns `second,station_1,...,station_N`, including both endpoints in percentage points. Quadratic splines can overshoot the scheduled range. Use a plan for the same case, interval and battery capacity.

### Preallocation conventions

The default `--dwell demand` treats the consumption of stopped trains as positive demand in all stages. The original preallocation routine placed this term on the opposite side of the station balance. `--dwell legacy` reproduces that sign only in the preliminary day-ahead load calculation. The online model and nonlinear replay keep dwell consumption as positive demand in both modes. This choice can change the SOC plan. Each run records the convention. The continuous planner uses primal simplex to reduce variation among tied solutions. Passing saved SOC nodes bypasses preallocation and planning.

## Time budget and replay

The coupled method keeps the linear action when the linear stage consumes more than 80% of the budget, less than 0.2 seconds remain after nonlinear model construction, or the nonlinear solve yields no usable solution. The portable runner checks for an incumbent and constraint and bound violations no larger than 1e-5 in model units. A missing usable linear solution stops the run. This stricter acceptance check and the new timing instrumentation can change fallback counts relative to older implementations.

A valid linear candidate can violate the nonlinear network limits. Replay fixes executed injections and braking dissipation and solves the nonlinear power flow by Newton iteration. Its maximum nodal imbalance must fall below 1e-8 MW. Source imports and voltages are reported without clipping. The software simulates dispatch and provides no hard deadline or physical safety guarantee.

* `steps.csv` records phase times, solver status codes, selection and fallback reason. The step clock starts at model construction. It excludes input preparation and replay. The timing summary uses all executed steps with recorded durations. Counted overruns and fallback events can overlap.
* `summary.json` counts seconds with reverse power above 0.1 kW at any substation. Voltage checks use 0.1 V tolerance. The SOC tolerance is 1e-6 percentage points. Reverse energy sums all negative source imports.
* Purchase cost uses positive replayed imports and the tariff per kWh. Equivalent cost adds the final tariff times the difference between initial and final stored energy in kWh. A prefix run values its terminal energy at the last executed second.

## Offline numerical reference

Install the IPOPT executable separately and make it available on PATH. The example uses the completed demo as a warm start.

~~~bash
python -m pip install -r requirements-offline.txt
python -m rail_dispatch offline ../rail-demo/inputs --warm ../rail-demo --out ../rail-offline
~~~

The Pyomo problem uses one-second network equations, the three online weights 50, 20 and 300, and a cyclic SOC constraint. The offline objective has no tracking term. A warm start requires a completed single-controller trajectory with matching input hashes and capacity. IPOPT termination and the log are saved. An unsuccessful solve retains its diagnostic files and stops before reporting a reference. The offline solution is a numerical comparison with no global optimality certificate. Use a small case first.
