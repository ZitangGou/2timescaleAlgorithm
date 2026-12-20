# Two-timescale BESS dispatch in DC railway networks

This package runs the research solvers for day-ahead scheduling, rolling dispatch, nonlinear power-flow replay and the offline comparison. It includes the train trajectories, precomputed station loads and electricity tariff used in the study.

> **PV data availability**
>
> The original PV measurements used in the paper and the forecasts derived from them are confidential and cannot be released publicly. **To run the experiments with measured PV generation, [supply your own PV time series](#pv-input) using `--pv`.** If you omit `--pv`, the program generates a synthetic PV profile.
>
> You can repeat the experimental procedure with these inputs. Reproducing the [numerical results reported in the paper](docs/reference_results.csv) exactly requires the original PV data.

## Quick links

[Study cases and model settings](docs/experiments.md) · [Whole-run results](docs/reference_results.csv) · [Input checksums](inputs/manifest.json) · [Source tree](src/online/Funcs)

The main 11-substation run is **M1**. It produces the coupled dispatch and the decoupled comparison **D1**. For the 500 kWh tracking ablation, use **A0** and **A1** with a shared day-ahead plan. The input archive occupies about 279 MiB compressed.

## Installation and first run

Use Python 3.10 on Linux, Gurobi licensed for models above the size-limited license threshold and, for offline cases, an IPOPT executable on PATH. The tested versions were Python 3.10.21, Gurobi 13.0.3 and IPOPT 3.14.19. Gurobi licensing and the IPOPT executable must be configured separately. All railway inputs are included in the repository. Use a fresh clone or extract the source archive before running the commands below.

Run the commands in the extracted project directory. Each solver run requires a new output directory outside the project. Keep outputs private when using confidential inputs.

~~~sh
python3.10 -m venv ../rail-env
. ../rail-env/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py --check-inputs
python run.py M1 --steps 180 --out ../rail-runs/smoke
python metrics.py ../rail-runs/smoke
~~~

The tests and input verification run without a solver license. Running a dispatch simulation requires a suitable Gurobi license. The smoke run solves the first three minutes, including the day-ahead calculation, both real-time algorithms and nonlinear replay. Its time and cost cannot be extrapolated to the whole day. By default short continuous tests optimize a shortened day-ahead horizon. Short binary tests use a full-day plan because a one-minute terminal constraint can make the binary problem infeasible.

## Full operating day

The commands below use synthetic PV. To use your own data, add `--pv ../signals/actual.csv` to all three commands, including the commands that reuse a saved plan.

~~~sh
python run.py M1 --full --primal --plan-only --out ../rail-runs/plan
python run.py M1 --steps 180 --plan-from ../rail-runs/plan --out ../rail-runs/preview
python run.py M1 --full --plan-from ../rail-runs/plan --out ../rail-runs/main
~~~

The first command solves only the 1,080-interval day-ahead problem. The second uses the start of that schedule. For prefix comparisons, omit the last prediction horizon because the short run ends earlier. The third performs 64,800 one-second control steps. A full run can take many hours and store gigabytes of data. The offline problem is particularly demanding. Each of the six reference solves took roughly three days in the original experiments.

The original concurrent LP solve can return different SOC schedules at the same objective. The optional --primal flag fixes Gurobi Method to 0 in the working copy for the continuous day-ahead problem. This reproduced the archived M1 day-ahead schedule in local validation with the original PV input. The default retains the research solver settings. Reuse saved schedules for matched comparisons.

## PV input

Save your PV measurements outside the repository, for example in `../signals/actual.csv`. Use a single column named `PV` with power in **MW per substation**. The program applies this profile to every substation. Start at 05:00, keep the readings in chronological order and omit timestamps and row numbers.

| Data rows, excluding the header | Sampling interval | Last reading |
|---|---|---|
| 1,080 | 1 minute | 22:59 |
| 64,800 | 1 second | 22:59:59 |
| 64,801 | 1 second | 23:00:00 |

The program holds each minute value for 60 seconds and repeats the final reading if the 23:00 endpoint is missing. It preserves signed meter readings.

Use the full input file even for a short test. This command runs the first 60 seconds with your data.

~~~sh
python run.py M1 --steps 60 --pv ../signals/actual.csv --out ../rail-runs/pv-check
~~~

Keep the same `--pv` file across comparison runs. For `Shape` and `Bias` cases with measured PV, also supply an unscaled alternative profile in the same format using `--forecast-source ../signals/alternate.csv`. The four `Bias` cases scale the first alternative by 0.7, 0.8, 1.2 and 1.3, respectively. The AR(1) cases generate forecasts directly from the supplied actual profile.

## Study map and run records

~~~sh
python run.py --list
python commands.py --out ../rail-runs/full-study
python commands.py --out ../rail-runs/private-study --pv-directory ../signals
~~~

The last two commands **print** the full set of commands for inspection. They do not launch the campaign. For the full study with your own data, place `actual.csv` and four alternative profiles named `Shape1.csv` through `Shape4.csv` in `../signals/`. The 67 case labels correspond to 63 run directories because four coupled runs also produce the decoupled comparisons.

Read [the experiment guide](docs/experiments.md) before comparing results. Each run saves settings.json, environment.json, the working source, resolved inputs, solver logs and CSV files. Main metrics are in metrics.json. Offline runs also write offline_metrics.json. Reusing an output directory is disabled. A run directory can contain PV data, generated plots, references and intermediate variables. Keep these files out of version control.

## Scope

Solver versions, LP degeneracy, hardware and the real-time cutoff can change individual actions and fallback counts. The original train-power sign convention is retained. These are simulation models. Linear fallback is approximate and its feasibility is evaluated by nonlinear replay.
