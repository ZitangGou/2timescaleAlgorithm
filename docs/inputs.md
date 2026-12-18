# Preparing a case

A case directory contains four UTF-8 CSV files with headers. Use a dot for the decimal separator. Generate the smallest example with `python -m rail_dispatch generate --out ../rail-case`.

| File | Columns and units |
| --- | --- |
| `stations.csv` | `station,km`. Number stations from 1 to N in increasing distance order. |
| `signals.csv` | `second,price,pv_1_mw,...,pv_N_mw,forecast_1_mw,...,forecast_N_mw`. One row per second, starting at 0. Price is per kWh. The first N powers are actual net PV output and the next N are day-ahead forecasts. |
| `trains.csv` | `second,train,direction,km,power_mw`. One row per active train per second. Use integer train IDs above N and direction +1 or -1. Positive power denotes demand and negative power denotes regenerative braking. |
| `forecast_trains.csv` | Same columns as the actual train file. These movements determine the station loads used in day-ahead scheduling. |

Set the duration to a multiple of the day-ahead interval. For a perfect forecast, duplicate the actual train rows and PV columns in the forecast fields. A train exactly at a substation contributes its demand at that station. Place regenerating trains between substations. Trains on opposite tracks may occupy the same position. Prices must be nonnegative. Signed net PV inputs can include auxiliary consumption.

## Synthetic profiles

Stations are 1.2 km apart. Trains dwell for 20 seconds at 0.4 MW, accelerate at 1 m/s² to 15 m/s at 5 MW, cruise for 30 seconds at 1.5 MW, coast at 0.4 MW and brake at 1 m/s² with 5 MW of regeneration. Positions are sampled at interval midpoints. Both directions have a nominal headway of 294 seconds. Earlier departures provide trains already in motion on longer lines.

With fractional time u in (0,1), each station has PV output of `0.12 sin²(πu) [1 − 0.25 sin²(9πu)]` MW. The three equal price periods use 0.25, 0.92 and 0.57 per kWh. These curves scale to the example duration. Train dynamics always use physical seconds.

## Forecast sensitivity

~~~bash
python -m rail_dispatch generate --seconds 600 --out ../exact
python -m rail_dispatch generate --seconds 600 --ar1 --jitter 15 --seed 101 --out ../perturbed
python -m rail_dispatch run ../exact --tracking 40 --horizon 4 --out ../exact-result
python -m rail_dispatch run ../perturbed --tracking 40 --horizon 4 --out ../perturbed-result
~~~

The AR(1) relative error starts at zero. At one-minute intervals it evolves as `e[k] = 0.9 e[k-1] + 0.2 sqrt(1-0.9²) z[k]` with independent standard normal innovations. The generator multiplies PV by `max(0,1+e[k])` without energy normalization. Use `--pv-scale 0.8` for a 20% downward bias. To study different shapes, supply other forecast columns.

The jitter option adds independent integer offsets drawn uniformly from the specified symmetric range to successive forecast headways after departure time zero. A case shorter than the first perturbed headway may show no timetable change. Use several seeds for repeated trials. Compare `pv_errors.json` and `summary.json` across experiments. Forecast errors in this file use one-second samples.

## Local data handling

The run directory contains copies of all four inputs. Both forecasts and outputs can reveal the supplied profiles. Keep any restricted inputs and all corresponding run directories private. The generator and solver do not search other projects for missing files.
