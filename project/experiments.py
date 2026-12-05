import argparse, json, os, time
import numpy as np
import ev_fleet_ga_ma as M

INSTANCES = {"small (15 cust, 3 EV)": (15, 3, 4, 5),
             "medium (25 cust, 4 EV)": (25, 4, 4, 5),
             "large (50 cust, 7 EV)": (50, 7, 6, 3)}      # (N, K, S, runs)   -- synthetic mode
DATASET = None                                            # main benchmark file (set by --instance)
# benchmark mode: (label, file, first-n customers, runs). r = random, c = clustered, rc = mixed customer positions
DATASET_SPECS = [("r101_21: 15 customers", "r101_21.txt", 15, 5),
                 ("r101_21: 25 customers", "r101_21.txt", 25, 5),
                 ("r101_21: 40 customers", "r101_21.txt", 40, 3),
                 ("c101_21: 25 customers", "c101_21.txt", 25, 5),
                 ("rc101_21: 25 customers", "rc101_21.txt", 25, 5)]
DATA_DIR = "data"


def make_problem(n, k=None, s=4):
    if DATASET:
        return M.EVRP.from_file(DATASET, subset=n)
    return M.EVRP(n, k, s, seed=1)


def summ(p, ch):
    s = p.summary(ch)
    return dict(cost=s['cost'], travel=s['travel'], energy=s['energy'], charge=s['charge'],
                late=s['late'], stops=s['stops'], soh_loss=s['soh_loss'], feasible=s['feasible'])


def agg(lst):
    out = {k: float(np.mean([x[k] for x in lst])) for k in lst[0] if k != 'feasible'}
    out['cost_std'] = float(np.std([x['cost'] for x in lst]))
    out['feasible'] = f"{sum(x['feasible'] for x in lst)}/{len(lst)}"
    return out


def exp_instances(out):
    res = {}
    if DATASET:
        specs = [(lab, M.EVRP.from_file(os.path.join(DATA_DIR, f), subset=n), n, runs) for lab, f, n, runs in DATASET_SPECS]
    else:
        specs = [(name, M.EVRP(n, k, s, seed=1), n, runs) for name, (n, k, s, runs) in INSTANCES.items()]
    for name, p, n, runs in specs:
        gens = 150 if n <= 25 else 200
        rows = {"Greedy-NN": [], "Greedy-EDD": [], "GA": [], "GA-equalBudget": [], "MA": []}
        for nm, g in (("Greedy-NN", M.greedy_nearest_neighbour(p)), ("Greedy-EDD", M.greedy_edd(p))):
            d = summ(p, g); d['runtime'] = 0.0; rows[nm].append(d)
        for r in range(runs):
            t = time.time()
            ch, _, rt, ev = M.run_ga(p, 80, gens, seed=100 + r); d = summ(p, ch); d['runtime'] = rt; rows["GA"].append(d)
            ch, _, rt, evm = M.run_ga(p, 80, gens, memetic=True, seed=100 + r); d = summ(p, ch); d['runtime'] = rt; rows["MA"].append(d)
            ch, _, rt, ev = M.run_ga(p, 80, gens, seed=100 + r, max_evals=evm); d = summ(p, ch); d['runtime'] = rt; rows["GA-equalBudget"].append(d)
            print(name, "run", r + 1, f"{time.time() - t:.1f}s", flush=True)
        res[name] = {k: agg(v) for k, v in rows.items()}
    return res


ABL = {"GA (no local search)": None,
       "MA: 2-opt only": ("2opt",), "MA: Or-opt only": ("oropt",),
       "MA: 3-opt only": ("3opt",), "MA: inter-route only": ("inter",),
       "MA: 2-opt+Or-opt+inter (default)": M.DEFAULT_OPS,
       "MA: all four (incl. 3-opt)": M.ALL_OPS}


def exp_ablation():
    p = make_problem(25, 4, 4)
    res = {}
    for name, ops in ABL.items():
        lst = []
        for r in range(5):
            ch, _, rt, ev = M.run_ga(p, 80, 150, memetic=ops is not None, seed=100 + r, ls_ops=ops or M.DEFAULT_OPS)
            d = summ(p, ch); d['runtime'] = rt; d['evals'] = ev; lst.append(d)
        res[name] = agg(lst)
        print("ablation", name, f"{res[name]['cost']:.1f}", flush=True)
    return res


def exp_sensitivity():
    p = make_problem(25, 4, 4)
    res = {"population": {}, "mutation": {}}
    for pop in (40, 80, 160):
        lst = []
        for r in range(5):
            ch, _, rt, ev = M.run_ga(p, pop, 150, memetic=True, seed=100 + r)
            d = summ(p, ch); d['runtime'] = rt; lst.append(d)
        res["population"][str(pop)] = agg(lst)
    for pm in (0.1, 0.3, 0.6):
        lst = []
        for r in range(5):
            ch, _, rt, ev = M.run_ga(p, 80, 150, memetic=True, seed=100 + r, pm_perm=pm)
            d = summ(p, ch); d['runtime'] = rt; lst.append(d)
        res["mutation"][str(pm)] = agg(lst)
    print("sens GA params done", flush=True)
    print("sens GA params done", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results")
    ap.add_argument("--instance", default=None, help="Schneider E-VRPTW benchmark file (ablation / sensitivity use its first 25 customers)")
    ap.add_argument("--data-dir", default="data", help="folder with r101_21.txt, c101_21.txt, rc101_21.txt (instance table)")
    a = ap.parse_args()
    DATASET = a.instance
    DATA_DIR = a.data_dir
    os.makedirs(a.out, exist_ok=True)
    R = {"instances": exp_instances(a.out)}
    json.dump(R, open(os.path.join(a.out, "experiments.json"), "w"), indent=1)
    R["ablation"] = exp_ablation()
    json.dump(R, open(os.path.join(a.out, "experiments.json"), "w"), indent=1)
    R["sensitivity"] = exp_sensitivity()
    json.dump(R, open(os.path.join(a.out, "experiments.json"), "w"), indent=1)
    print("DONE")
