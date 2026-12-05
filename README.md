# EV Fleet Routing & Charging – Genetic Algorithm vs Memetic Algorithm

AI course project #19. Plans the routes of a fleet of electric delivery vehicles (delivery order **and** charging stops)
with a **Genetic Algorithm (GA)** and a **Memetic Algorithm (MA = GA + local search)**, and compares them with greedy baselines.

## Problem
Vehicles start at a depot, must serve customers inside time windows, have a limited load capacity and a limited battery,
and may recharge at stations with different charging speeds and queues. Every charge also degrades the battery (State of Health).
Goal: minimise travel time, energy, charging time/queueing, battery wear, lateness and the number of vehicles used (weighted sum).

## Dataset
Benchmark **E-VRPTW** instances of Schneider, Stenger & Goeke (2014), *The Electric Vehicle-Routing Problem with Time Windows
and Recharging Stations*, Transportation Science 48(4). Data: https://data.mendeley.com/datasets/h3mrm5dhxw/1

Used here (in `data/`): `r101_21` (random customers, tight windows), `c101_21` (clustered), `rc101_21` (mixed).
Each has 100 customers and 21 stations; we use a **subset** (first n customers + all stations) with `--subset n`.

Taken from the files: coordinates, demands, time windows, service times, battery capacity Q, load capacity C,
consumption rate r, inverse refuelling rate g, speed v.
**Added by us (not in the benchmark):** battery degradation (initial SoH + degradation rate per charge),
different charging speeds / queue times per station, soft time windows (lateness is penalised) and a fixed cost per vehicle used.
Therefore the costs are not comparable with published results for these instances.

## Method
- **Chromosome:** part A = giant tour (customer permutation + separators = routes); part B = charging genes
  (`B[c] = s` means "visit station s before customer c"). A repair step inserts a charging stop automatically when the battery would not reach the next node.
- **GA:** tournament selection, order crossover (OX) + uniform crossover, swap/inversion/relocate mutation, elitism.
- **MA:** the GA + Lamarckian local search on the best individuals: 2-opt, Or-opt, inter-route relocate/swap (explicit 3-opt available for the ablation).
  Moves that would make a route battery-infeasible are **rejected** (hard constraint).
- **Baselines:** Greedy nearest neighbour, Greedy earliest-due-date.
- **Fair comparison:** the GA is also run with the *same number of route simulations* as the MA (`GA (equal budget)`).

## Results (r101_21, first 25 customers, 5 runs, mean ± std)
| Method | Cost |
|---|---|
| Greedy-NN | 27,662 |
| Greedy-EDD | 2,150 |
| GA | 3,303 ± 431 |
| GA (equal budget) | 1,733 ± 88 |
| **MA** | **1,431 ± 44** |

The MA is the cheapest on 4 of 5 benchmark subsets (it is not better than Greedy-EDD on the smallest, 15-customer subset).
See `EV_Fleet_Routing_GA_MA_Report.pdf` for all tables (instance sizes/types, operator ablation, parameter sensitivity).

## Run
```bash
pip install -r requirements.txt

# main experiment (~3 min): table + figures in results/
python ev_fleet_ga_ma.py --instance data/r101_21.txt --subset 25 --runs 5 --gens 150 --out results

# quick test (seconds)
python ev_fleet_ga_ma.py --instance data/r101_21.txt --subset 15 --runs 1 --gens 30 --out results

# extra experiments: instance types/sizes, ablation, sensitivity (~30 min)
python experiments.py --instance data/r101_21.txt --data-dir data --out results
```
Without `--instance` the code generates a random city-grid instance (fixed seed).
Options: `--subset`, `--vehicles`, `--pop`, `--gens`, `--runs`, `--seed`.

## Files
| File | Purpose |
|---|---|
| `ev_fleet_ga_ma.py` | model, GA, MA, greedy baselines, benchmark loader, main experiment, plots |
| `experiments.py` | instance sizes/types, ablation, sensitivity |
| `data/` | benchmark instances (Schneider et al. 2014) |
| `results/` | generated figures and JSON results |
| `EV_Fleet_Routing_GA_MA_Report.pdf` | project report |
