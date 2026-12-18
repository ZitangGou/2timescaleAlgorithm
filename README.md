# Two-timescale battery dispatch for DC railways

This repository simulates a passive DC traction network with moving trains, photovoltaic (PV) generation and a battery energy storage system (BESS) at each substation. A day-ahead schedule allocates energy across tariff periods. Every second, model predictive control (MPC) adjusts battery power and braking dissipation using the updated network and battery state of charge (SOC).

The example generates synthetic train movements, PV and prices from equations. It demonstrates the algorithms and the data preparation workflow. The measured PV series and the original operating records are excluded, so example costs and timings describe the example alone.

## Run the example

Use Python 3.10 and a Gurobi installation licensed for the problem size. Run the following commands from the repository root in a fresh Python environment.

~~~bash
python -m pip install -r requirements.txt
python -m rail_dispatch demo --out ../rail-demo
python -m rail_dispatch verify ../rail-demo
~~~

The demo simulates three substations for 180 seconds. It uses 60-second day-ahead intervals, a four-second prediction horizon and one-second control steps. Inspect `../rail-demo/summary.json` for purchase cost, terminal-energy adjustment, braking losses and reverse flow. The `stations.csv` and `moving_trains.csv` outputs give the executed powers and voltages after nonlinear power flow replay.

Every command that produces results requires a new output directory. Keep it outside this checkout. A run saves its inputs, controller settings, code hashes, status and checksums. A failed run retains the available records. Verification checks the saved files and completion flag.

## Compare controllers

The following commands use the same inputs as the demo.

~~~bash
python -m rail_dispatch compare ../rail-demo/inputs --horizon 4 --out ../rail-comparison
python -m rail_dispatch ablation ../rail-demo/inputs --horizon 4 --out ../rail-tracking
~~~

| Command | What changes |
| --- | --- |
| `compare` | The coupled controller and the station-level benchmark share a continuous day-ahead plan. The binary controller uses a binary plan. |
| `ablation` | All four runs share the same binary day-ahead SOC nodes. For each real-time formulation, the tracking weight changes from zero to one. |
| `run` | Select a controller, prediction horizon, tracking weight, interpolation method or saved SOC nodes. |
| `offline` | Solve one continuous nonlinear dispatch problem over the entire input period with IPOPT. |

See the [model and experiment guide](docs/experiments.md) for the settings, material implementation differences, fallback behavior and optional offline reference.

## Generate a longer case

~~~bash
python -m rail_dispatch generate --stations 11 --seconds 64800 --out ../rail-day
python -m rail_dispatch run ../rail-day --horizon 15 --steps 15 --out ../rail-prefix
~~~

This computes the entire day-ahead plan and executes **only the first 15 seconds** of MPC. Omit `--steps 15` for all 64,800 decisions and use a different output directory. Larger models need a suitable solver license. A complete operating day can take hours to simulate.

The [input guide](docs/inputs.md) explains the CSV format, synthetic profiles and how to perturb forecasts without changing actual operating inputs.

## Check the installation

~~~bash
python -m unittest discover -s tests -v
RAIL_SOLVER_TESTS=1 python -m unittest discover -s tests -v
~~~

The first command exercises input generation, interpolation, power flow and file verification. The second also runs the Gurobi integration tests. Use `python -m rail_dispatch run --help` to list options.
