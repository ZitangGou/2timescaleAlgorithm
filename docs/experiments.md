# Experiment guide

## Research code

- src/online contains MyProcess.py, the original Funcs tree and log_mixed_ipopt.py. The active OPF modules are in Funcs/OPF/efficiencyOPF. Funcs/PF/power_flow_onlineDisp.py performs the nonlinear replay.
- src/variants contains the battery, tracking, scaling, quadratic and PV experiment code. src/offline contains the IPOPT entry point and its separate model tree. src/verification contains model builders for inspecting constraints. Historical standalone scripts may expect local archives. Start with run.py for portable runs.
- run.py creates a fresh working tree and passes the options in experiments/*.json to the research entry point. engine.py supplies the PV and tariff table, interfaces with exported plans and stops after the requested stage. The historical PV and quadratic batch wrappers depend on the original run folders. The portable entry calls the underlying simulation modules and supplies new files instead.
- inputs/cases.json maps each online label to a timetable, the actual timetable and a station-load file. A timetable error changes the forecast loads while holding the actual train inputs fixed. inputs/manifest.json lists decompressed SHA-256 hashes. The compressed inputs retain the original CSV precision and ordering.
- For reproducibility the packaged CSVs take precedence over regenerated ones. The 11-station source timetables contain a full 24 hours plus the initial frame. The larger networks have 18 hours plus the initial frame. The historical Process.compute_DFs routine uses the last source frame as its final frame. A smoke test truncates its input first. Full runs retain that historical indexing and the train power convention used by the archived solvers.

## Which cases to compare

| Question | Case IDs and controls |
|---|---|
| Main 11-station timing and economics | M1 uses the continuous day-ahead model, weight 1, 60 s nodes, 15 s prediction horizon and the historical 20 percentage point nonlinear tracking bound. The M1 run also saves D1. |
| Station-level comparison | D1, D5, D10 and D100 are the decoupled outputs in the matching M folders. D40 has its own run. Inspect the realtime_decoupled output. |
| Tracking-weight sweep | M0, M1, M5, M10, M40, M100 use the original tracking-weight settings. M0 belongs to this sweep. Use A0 for the matched battery experiment. |
| Battery model comparison | SOFT and B1 use their respective continuous and binary day-ahead models. SOFT removes the narrow nonlinear tracking bound. The time budgets are 1 and 2 s. EXEC tests single-direction execution. |
| Matched 500 kWh tracking ablation | B1 provides the binary day-ahead nodes shared by A0, A1, B0-500 and B1. A0 and A1 use continuous real-time decisions. B0-500 and B1 use binary decisions. The 200 percentage point tracking bounds do not restrict ordinary 0 to 100% SOC differences. |
| Larger batteries | A1000 and A2000 use weights 10 and 30. Compare with B0-1000 and B0-2000 at matching capacities. These comparisons change the battery formulation and tracking together. |
| SOC interpolation | M40, HOLD and QUAD share the same day-ahead nodes. QUAD changes SOC interpolation only. |
| Forecast sensitivity | BASE, four Shape cases, four Bias cases, PV101 through PV105, three sets of five T cases and five J cases. All use weight 40. Nominal headway is 294 s. The T groups use integer offsets in the ranges ±5, ±15 and ±30 s with seeds 25, 35, 45, 55, 65. The J cases pair the ±15 s timetables with PV seeds 101 to 105. The one-minute relative-error process starts at zero and uses AR coefficient 0.9 and standard deviation 0.2. |
| Network size | S22-15 and S22-8 solve their day-ahead problems separately. S33-8 uses the S33-15 plan. The suffix is the real-time prediction horizon in seconds. |
| Offline numerical reference | O0, O1, O5, O10, O40, O100 use one-second offline OPF. The suffix selects the tracking weight of the warm-start run. Its day-ahead interval is 30 s. Each case rebuilds its initialization locally. Full runs use a cumulative 900-iteration cap with 300-iteration checkpoints. Short tests cap IPOPT at 30 iterations. The study selected O5 using solver residuals. Inspect the termination and feasibility diagnostics before interpreting the costs. |

A new plan is only accepted for reuse when the horizon is long enough and the input signal, forecast, load, tariff, station count, battery capacity, model type and day-ahead interval match. This procedure replaces private intermediate SOC files. It does not force equal solver timings or guarantee an identical set of nonlinear solutions.

## Reading results

Use result/dayahead/SOCs.csv for the nodes and result/dayahead/filled/SOCs.csv for the one-second reference. The real-time results are in result/realtime_cplx and result/realtime_decoupled. Their powerflow subdirectories contain the nonlinear replay. The offline warm start is in realtime_cplx and the offline output in result/offline. The offline solver keeps the initial state in its SOC CSV, so the metric routine removes this row before aligning the end-of-step states.

Purchase cost sums positive, replayed grid imports in MW times the price per kWh divided by 3.6 for one-second steps. Equivalent cost values the difference between 50% SOC and the terminal SOC at the final price. Reverse power is counted when any station exceeds 0.1 kW in reverse. The substation voltage check uses a 0.1 V tolerance. Complete computation times follow the recorded linear-model and nonlinear-solve fields. Recorded overruns also include steps whose linear stage alone exceeds one second. An incomplete timing measurement does not by itself diagnose the cause.

[reference_results.csv](reference_results.csv) contains rounded, whole-run statistics from the original experiments. Blank cells denote statistics that were not tabulated. It contains no time series and is never loaded by the solver. Use the full-precision metrics from your run for percentage comparisons. A cost calculated from a time-limited solver output is an empirical result.

## Rebuilding non-PV inputs

~~~sh
python generate.py n11_j0_s15 --loads --out ../rail-runs/train-test
python generate.py n11_j15_s25 --out ../rail-runs/timetable-test
python generate.py n33_j0_s15 --out ../rail-runs/scale-test
~~~

These are 90-frame checks. Use --full to rebuild a complete source timetable. Add --loads to compute the PV-free initial station loads. This can be expensive and requires Gurobi. Full regenerations log the SHA-256 comparison against the bundled records. The nonlinear solver can introduce small floating-point differences. The input archive is read-only from the runner's perspective. Its original files are never overwritten by the generator.

## Validation scope

The release was checked locally against archived economic statistics for 61 online case labels and the purchase costs for six offline initializations. The M1 day-ahead SOC nodes and one-second interpolation matched the archived files byte for byte using the original signal and the optional primal setting. A 180-step M1 run with that full plan was compared over its first 165 steps. Synthetic short tests also exercised the continuous and binary controllers, the interpolation and forecast variants, scaling and IPOPT. These checks do not constitute new 18-hour optimizations for every case. The package excludes raw solver logs, measured PV profiles and generated time series from private inputs.
