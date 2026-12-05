
import argparse
import json
import math
import os
import random
import time
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# cost weights (multi-objective -> weighted sum)
# ----------------------------------------------------------------------------
W = dict(time=10.0,     # per hour of driving
         energy=2.0,    # per kWh consumed
         charge=10.0,   # per hour spent charging + queueing
         wear=0.5,      # per kWh charged (battery degradation cost)
         late=50.0,     # per hour of lateness (soft time window)
         deficit=200.0, # per kWh of missing energy (battery infeasible)
         over=20.0)     # per unit of capacity violation


# ----------------------------------------------------------------------------
# Problem
# ----------------------------------------------------------------------------
# weights used when an instance comes from a benchmark file (time units are ~100x larger than hours)
DATASET_W = dict(time=1.0, energy=0.5, charge=1.0, wear=0.2, late=20.0, deficit=100.0, over=50.0,
                 vehicle=30.0)   # fixed cost per vehicle used (the benchmark minimises the number of vehicles first)


def load_evrptw(path, subset=None):
   
    import re
    depot, stations, customers, par = None, [], [], {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        m = re.search(r'/\s*([-+0-9.eE]+)\s*/', line)
        if m:                                                  # parameter line
            par[line.split()[0]] = float(m.group(1))
            continue
        t = line.split()
        if len(t) >= 8 and t[1] in ('d', 'f', 'c'):
            row = (float(t[2]), float(t[3]), float(t[4]), float(t[5]), float(t[6]), float(t[7]))  # x y dem ready due service
            if t[1] == 'd' and depot is None:
                depot = row
            elif t[1] == 'f':
                stations.append(row)
            elif t[1] == 'c':
                customers.append(row)
    for key in ('Q', 'C', 'r', 'g', 'v'):
        if key not in par:
            raise ValueError(f"parameter '{key}' not found in {path}")
    if depot is None or not customers:
        raise ValueError(f"{path}: no depot / customers found")
    if subset:
        customers = customers[:subset]
    rows = [depot] + customers + stations
    return dict(name=os.path.basename(path) + (f" (first {len(customers)} customers)" if subset else ""),
                N=len(customers), S=len(stations), xy=[(r[0], r[1]) for r in rows],
                demand=[r[2] for r in rows], ready=[r[3] for r in rows], due=[r[4] for r in rows],
                service=[r[5] for r in rows], Qfuel=par['Q'], C=par['C'], r=par['r'], g=par['g'], v=par['v'])


class EVRP:
    SPEED = 30.0        # km/h
    Q = 100             # vehicle load capacity
    BATT = 30.0         # kWh (new battery)
    BASE_RATE = 0.5     # kWh/km empty
    LOAD_FACTOR = 0.4   # +40% consumption when fully loaded
    CHARGE_TO = 0.8     # charge up to 80 % of usable capacity
    SERVICE = 0.1       # hours at each customer
    DEG_RATE = 0.02     # SoH lost per full charge cycle at 50 kW (accelerated for demonstration)

    def __init__(self, n_customers=25, n_vehicles=4, n_stations=4, grid=20.0, seed=1, data=None):
        
        self.name = "synthetic"
        if data is None:
            rnd = random.Random(seed)
            self.N, self.K, self.S = n_customers, n_vehicles, n_stations
            xy = [(grid / 2, grid / 2)]                        # depot in the centre
            for _ in range(self.N):
                xy.append((rnd.uniform(0, grid), rnd.uniform(0, grid)))
            for s in range(self.S):                            # stations spread over quadrants
                qx, qy = s % 2, (s // 2) % 2
                xy.append(((qx + rnd.uniform(.2, .8)) * grid / 2, (qy + rnd.uniform(.2, .8)) * grid / 2))
            self.xy = xy
            a = np.array(xy)
            D = np.abs(a[:, None, :] - a[None, :, :]).sum(-1)  # Manhattan (city grid)
            n_nodes = 1 + self.N + self.S
            self.demand = [0] * n_nodes
            self.ready = [0.0] * n_nodes
            self.due = [0.0] * n_nodes
            self.service = [self.SERVICE] * n_nodes
            for c in range(1, self.N + 1):
                self.demand[c] = rnd.randint(5, 20)
                self.ready[c] = rnd.uniform(0, 6)
                self.due[c] = self.ready[c] + rnd.uniform(1.5, 3.0)
            self.due[0] = 1e9                                  # no depot deadline in the synthetic instance
            # stations: varying charging speed (kW) and queue time (h)
            speeds = [50, 22, 100, 50]
            waits = {22: 0.05, 50: 0.10, 100: 0.20}
            self.stations = list(range(self.N + 1, self.N + self.S + 1))
            self.chg = {s: speeds[i % 4] for i, s in enumerate(self.stations)}
            self.wait = {s: waits[self.chg[s]] for s in self.stations}
            ref_speed = 50.0
            soh_min = 0.85
        else:
            self.name = data['name']
            self.N, self.S, self.K = data['N'], data['S'], n_vehicles
            self.xy = data['xy']
            a = np.array(self.xy)
            D = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))   # Euclidean, as in the benchmark
            self.demand, self.ready, self.due, self.service = data['demand'], data['ready'], data['due'], data['service']
            # parameters given by the benchmark file
            self.Q, self.BATT, self.BASE_RATE, self.SPEED = data['C'], data['Qfuel'], data['r'], data['v']
            self.LOAD_FACTOR = 0.0                             # benchmark: consumption proportional to distance only
            self.CHARGE_TO = 1.0                               # benchmark: recharge until full
            # --- NOT in the benchmark (our extensions): different charging speeds / queues per station ---
            g = data['g']                                      # inverse refuelling rate (time per energy unit)
            mults = [1.0, 0.75, 1.5]                           # normal / slow / fast relative to the benchmark rate
            qwait = {0.75: 1.0, 1.0: 3.0, 1.5: 5.0}            # queue time (time units): fast chargers are busier
            self.stations = list(range(self.N + 1, self.N + self.S + 1))
            self.chg = {s: mults[i % 3] / g for i, s in enumerate(self.stations)}
            self.wait = {s: qwait[mults[i % 3]] for i, s in enumerate(self.stations)}
            ref_speed = 1.0 / g
            soh_min = 0.90
            W.update(DATASET_W)
        self.dist = D.tolist()
        self.SEP0 = self.N + self.S + 1                        # first separator id
        self.refuge = [0] + self.stations                      # nodes where we can get energy
        # battery degradation (State of Health) per vehicle
        self.soh = [float(x) for x in np.linspace(1.0, soh_min, self.K)] if self.K > 1 else [1.0]
        self.cap = [self.BATT * s for s in self.soh]
        # fast chargers degrade the battery more: factor 1 + 0.5 * (speed / reference speed - 1)
        self.deg_f = {s: 1 + 0.5 * (self.chg[s] / ref_speed - 1) for s in self.stations}
        self.cache = {}
        self.sim_calls = 0                                     # number of real route simulations
        self.rejected = 0                                      # LS moves rejected (battery)

    @classmethod
    def from_file(cls, path, subset=None, n_vehicles=None):
        data = load_evrptw(path, subset)
        if n_vehicles is None:                                 # enough capacity, and enough vehicles for the tight time windows
            n_vehicles = max(int(math.ceil(sum(data['demand']) / data['C'])) + 2, int(math.ceil(data['N'] / 3)) + 1)
        return cls(n_vehicles=n_vehicles, data=data)

    # -- helpers -------------------------------------------------------------
    def is_station(self, v):
        return v > self.N

    def rate(self, k, load, soh=None):
        s = self.soh[k] if soh is None else soh
        return self.BASE_RATE * (1 + self.LOAD_FACTOR * load / self.Q) * (1 + (1 - s) * 0.5)

    # -- route simulation (with automatic charging-stop repair) -----------------
    def sim(self, k, plan):
        key = (k, tuple(plan))
        r = self.cache.get(key)
        if r is None:
            if len(self.cache) > 400000:
                self.cache.clear()
            r = self._simulate(k, plan)
            self.cache[key] = r
        return r

    def _simulate(self, k, plan):
        self.sim_calls += 1
        N, dist = self.N, self.dist
        soh = self.soh[k]                                  # current State of Health (changes while charging)
        cap = self.BATT * soh
        target = self.CHARGE_TO * cap
        load = sum(self.demand[c] for c in plan if 1 <= c <= N)
        over = max(0.0, load - self.Q)
        bat, t, pos = cap, 0.0, 0
        travel = energy = charge_t = charged = late = deficit = wear = soh_loss = 0.0
        visited = [0]
        q = deque(plan)
        q.append(0)
        guard = 0
        while q and guard < 300:
            guard += 1
            nxt = q.popleft()
            r = self.rate(k, load, soh)
            e1 = r * dist[pos][nxt]
            # ---- repair: is a charging stop needed before going to nxt? ----
            if nxt <= N and not self.is_station(pos):
                if nxt == 0:
                    e2 = 0.0
                else:
                    r2 = self.rate(k, load - self.demand[nxt], soh)
                    e2 = min(dist[nxt][x] for x in self.refuge) * r2
                if bat - e1 < e2 - 1e-9:
                    best, bs = None, 1e18
                    for s in self.stations:
                        es = r * dist[pos][s]
                        if es <= bat + 1e-9:
                            need = max(0.0, target - (bat - es))
                            score = (dist[pos][s] + dist[s][nxt]) / self.SPEED + self.wait[s] + need / self.chg[s]
                            if score < bs:
                                bs, best = score, s
                    if best is not None:
                        q.appendleft(nxt)
                        q.appendleft(best)
                        continue
            # ---- drive ----
            if bat < e1:
                deficit += e1 - bat
                bat = 0.0
            else:
                bat -= e1
            energy += e1
            tt = dist[pos][nxt] / self.SPEED
            travel += tt
            t += tt
            pos = nxt
            if nxt > N:                                    # charging station
                need = max(0.0, target - bat)
                if need > 1e-9:
                    ct = self.wait[nxt] + need / self.chg[nxt]
                    charge_t += ct
                    t += ct
                    loss = self.DEG_RATE * (need / self.BATT) * self.deg_f[nxt]   # battery degradation
                    soh -= loss
                    soh_loss += loss
                    wear += need * self.deg_f[nxt]
                    cap = self.BATT * soh
                    target = self.CHARGE_TO * cap
                    bat = min(bat + need, cap)
                    charged += need
            elif nxt == 0:                                 # back at the depot: respect its deadline
                late += max(0.0, t - self.due[0])
            else:                                          # customer
                if t < self.ready[nxt]:
                    t = self.ready[nxt]
                late += max(0.0, t - self.due[nxt])
                t += self.service[nxt]
                load -= self.demand[nxt]
            visited.append(nxt)
        cost = (W['time'] * travel + W['energy'] * energy + W['charge'] * charge_t + W['wear'] * wear
                + W['late'] * late + W['deficit'] * deficit + W['over'] * over
                + W.get('vehicle', 0.0) * (1 if plan else 0))
        return dict(cost=cost, soh_loss=soh_loss * 100, travel=travel, energy=energy, charge=charge_t, late=late,
                    deficit=deficit, over=over, duration=t, route=visited, stops=sum(1 for v in visited if v > N))

    # -- chromosome helpers --------------------------------------------------
    def split(self, perm):
        routes = [[]]
        for g in perm:
            if g >= self.SEP0:
                routes.append([])
            else:
                routes[-1].append(g)
        return routes

    def make_plan(self, route, B):
        plan = []
        for c in route:
            if B[c]:
                plan.append(self.N + B[c])
            plan.append(c)
        return plan

    def routes_to_perm(self, routes):
        perm = []
        for i, r in enumerate(routes):
            perm += r
            if i < len(routes) - 1:
                perm.append(self.SEP0 + i)
        return perm

    def evaluate(self, ch):
        routes = self.split(ch.perm)
        ch.cost = sum(self.sim(k, self.make_plan(r, ch.B))['cost'] for k, r in enumerate(routes))
        return ch.cost

    def summary(self, ch):
        routes = self.split(ch.perm)
        tot = dict(cost=0, travel=0, energy=0, charge=0, late=0, deficit=0, over=0, stops=0, soh_loss=0)
        full = []
        for k, r in enumerate(routes):
            s = self.sim(k, self.make_plan(r, ch.B))
            for key in tot:
                tot[key] += s[key]
            full.append(s['route'])
        tot['vehicles'] = sum(1 for r in routes if r)
        tot['feasible'] = bool(tot['deficit'] < 1e-6 and tot['over'] < 1e-6)       # battery + capacity
        tot['on_time'] = bool(tot['late'] < 1e-6)
        tot['routes'] = full
        return tot


class Chrom:
    __slots__ = ("perm", "B", "cost")

    def __init__(self, perm, B):
        self.perm, self.B, self.cost = perm, B, None

    def copy(self):
        c = Chrom(self.perm[:], self.B[:])
        c.cost = self.cost
        return c


# ----------------------------------------------------------------------------
# GA operators
# ----------------------------------------------------------------------------
def random_chrom(p, rng):
    perm = list(range(1, p.N + 1)) + list(range(p.SEP0, p.SEP0 + p.K - 1))
    rng.shuffle(perm)
    B = [0] + [rng.randint(1, p.S) if rng.random() < 0.10 else 0 for _ in range(p.N)]
    return Chrom(perm, B)


def order_crossover(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    seg = set(p1[a:b + 1])
    fill = [g for g in p2 if g not in seg]
    it = iter(fill)
    for i in list(range(0, a)) + list(range(b + 1, n)):
        child[i] = next(it)
    return child


def crossover(p, a, b, rng):
    perm = order_crossover(a.perm, b.perm, rng)
    B = [x if rng.random() < 0.5 else y for x, y in zip(a.B, b.B)]
    return Chrom(perm, B)


def mutate(p, ch, rng, pm_perm=0.3, pm_b=0.05):
    if rng.random() < pm_perm:
        op = rng.random()
        n = len(ch.perm)
        i, j = sorted(rng.sample(range(n), 2))
        if op < 0.33:                                   # swap
            ch.perm[i], ch.perm[j] = ch.perm[j], ch.perm[i]
        elif op < 0.66:                                 # inversion
            ch.perm[i:j + 1] = ch.perm[i:j + 1][::-1]
        else:                                           # relocate
            g = ch.perm.pop(i)
            ch.perm.insert(j, g)
    for c in range(1, p.N + 1):                         # charging-gene mutation
        if rng.random() < pm_b:
            ch.B[c] = 0 if ch.B[c] else rng.randint(1, p.S)


def tournament(pop, rng, k=3):
    return min(rng.sample(pop, k), key=lambda c: c.cost)


# ----------------------------------------------------------------------------
# Local search (the "memetic" part)
# ----------------------------------------------------------------------------
INF = 1e18
DEFAULT_OPS = ("2opt", "oropt", "inter")
ALL_OPS = ("2opt", "oropt", "3opt", "inter")


def three_opt_moves(r, i, j, k):
    A, Bs, C, D = r[:i], r[i:j], r[j:k], r[k:]
    return [A + C + Bs + D,                      # segment exchange (or-3opt)
            A + C[::-1] + Bs + D,
            A + C + Bs[::-1] + D,
            A + Bs[::-1] + C[::-1] + D,
            A + C[::-1] + Bs[::-1] + D]


def local_search(p, ch, max_pass=2, ops=DEFAULT_OPS):
    routes = p.split(ch.perm)
    B = ch.B

    base_def = [p.sim(k, p.make_plan(r, B))['deficit'] for k, r in enumerate(routes)]

    def rc(k, r):
        res = p.sim(k, p.make_plan(r, B))
        if res['deficit'] > max(base_def[k], 1e-9):     # HARD battery constraint: reject the move
            p.rejected += 1
            return INF
        return res['cost']

    costs = [p.sim(k, p.make_plan(r, B))['cost'] for k, r in enumerate(routes)]
    for _ in range(max_pass):
        improved = False
        for k in range(p.K):
            r = routes[k]
            n = len(r)
            if "2opt" in ops:                                   # reverse a segment
                for i in range(n - 1):
                    for j in range(i + 1, n):
                        cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                        c = rc(k, cand)
                        if c < costs[k] - 1e-9:
                            r, costs[k], improved = cand, c, True
            if "oropt" in ops:                                  # move a segment of 1..3 customers
                for L in (1, 2, 3):
                    i = 0
                    while i + L <= len(r):
                        seg, rest = r[i:i + L], r[:i] + r[i + L:]
                        best = None
                        for pos in range(len(rest) + 1):
                            if pos == i:
                                continue
                            cand = rest[:pos] + seg + rest[pos:]
                            c = rc(k, cand)
                            if c < costs[k] - 1e-9 and (best is None or c < best[0]):
                                best = (c, cand)
                        if best:
                            costs[k], r = best
                            improved = True
                        i += 1
            if "3opt" in ops:                                   # explicit 3-opt
                n = len(r)
                for i in range(0, n - 1):
                    for j in range(i + 1, n):
                        for kk in range(j + 1, n + 1):
                            best = None
                            for cand in three_opt_moves(r, i, j, kk):
                                c = rc(k, cand)
                                if c < costs[k] - 1e-9 and (best is None or c < best[0]):
                                    best = (c, cand)
                            if best:
                                costs[k], r = best
                                improved = True
            routes[k] = r
        if "inter" in ops:                                      # relocate / swap between routes
            while inter_route_move(p, routes, costs, rc):
                improved = True
        if not improved:
            break
    ch.perm = p.routes_to_perm(routes)
    p.evaluate(ch)
    return ch


def inter_route_move(p, routes, costs, rc):
    for a in range(p.K):
        for b in range(p.K):
            if a == b:
                continue
            for i, c in enumerate(routes[a]):
                ra = routes[a][:i] + routes[a][i + 1:]
                ca = rc(a, ra)
                for pos in range(len(routes[b]) + 1):            # relocate c: a -> b
                    rb = routes[b][:pos] + [c] + routes[b][pos:]
                    cb = rc(b, rb)
                    if ca + cb < costs[a] + costs[b] - 1e-9:
                        routes[a], routes[b], costs[a], costs[b] = ra, rb, ca, cb
                        return True
                for j, d in enumerate(routes[b]):                # swap c <-> d
                    ra2 = routes[a][:i] + [d] + routes[a][i + 1:]
                    rb2 = routes[b][:j] + [c] + routes[b][j + 1:]
                    ca2, cb2 = rc(a, ra2), rc(b, rb2)
                    if ca2 + cb2 < costs[a] + costs[b] - 1e-9:
                        routes[a], routes[b], costs[a], costs[b] = ra2, rb2, ca2, cb2
                        return True
    return False


# ----------------------------------------------------------------------------
# GA / MA main loop
# ----------------------------------------------------------------------------
def run_ga(p, pop_size=80, gens=150, pc=0.9, elite=2, memetic=False,
           ls_k=4, ls_every=3, seed=0, pm_perm=0.3, pm_b=0.05,
           ls_ops=DEFAULT_OPS, max_evals=None):
    rng = random.Random(seed)
    p.cache.clear()
    p.sim_calls = 0
    p.rejected = 0
    t0 = time.time()
    pop = [random_chrom(p, rng) for _ in range(pop_size)]
    for c in pop:
        p.evaluate(c)
    hist = []
    g = 0
    while (g < gens) if max_evals is None else (p.sim_calls < max_evals):
        pop.sort(key=lambda c: c.cost)
        hist.append(pop[0].cost)
        new = [c.copy() for c in pop[:elite]]
        while len(new) < pop_size:
            a, b = tournament(pop, rng), tournament(pop, rng)
            child = crossover(p, a, b, rng) if rng.random() < pc else a.copy()
            mutate(p, child, rng, pm_perm, pm_b)
            p.evaluate(child)
            new.append(child)
        if memetic and g % ls_every == 0:                 # local search on the best individuals
            new.sort(key=lambda c: c.cost)
            for i in range(ls_k):
                local_search(p, new[i], ops=ls_ops)
        pop = new
        g += 1
    pop.sort(key=lambda c: c.cost)
    if memetic:                                           # final polish of the best solution
        local_search(p, pop[0], max_pass=5, ops=ls_ops)
        pop.sort(key=lambda c: c.cost)
    hist.append(pop[0].cost)
    return pop[0], hist, time.time() - t0, p.sim_calls


# ----------------------------------------------------------------------------
# Greedy baselines
# ----------------------------------------------------------------------------
def greedy_nearest_neighbour(p):
    un = set(range(1, p.N + 1))
    routes = []
    for k in range(p.K):
        r, pos, load = [], 0, 0
        while True:
            cand = [c for c in un if load + p.demand[c] <= p.Q]
            if not cand:
                break
            c = min(cand, key=lambda c: p.dist[pos][c])
            r.append(c)
            un.remove(c)
            load += p.demand[c]
            pos = c
            if len(r) >= math.ceil(p.N / p.K):
                break
        routes.append(r)
    for c in sorted(un):                                  # leftovers -> least loaded route
        k = min(range(p.K), key=lambda k: sum(p.demand[x] for x in routes[k]))
        routes[k].append(c)
    ch = Chrom(p.routes_to_perm(routes), [0] * (p.N + 1))
    p.evaluate(ch)
    return ch


def greedy_edd(p):
    routes = [[] for _ in range(p.K)]
    B = [0] * (p.N + 1)
    for c in sorted(range(1, p.N + 1), key=lambda c: p.due[c]):
        best = None
        for k in range(p.K):
            if sum(p.demand[x] for x in routes[k]) + p.demand[c] > p.Q:
                continue
            delta = p.sim(k, routes[k] + [c])['cost'] - p.sim(k, routes[k])['cost']
            if best is None or delta < best[0]:
                best = (delta, k)
        k = best[1] if best else min(range(p.K), key=lambda k: sum(p.demand[x] for x in routes[k]))
        routes[k].append(c)
    ch = Chrom(p.routes_to_perm(routes), B)
    p.evaluate(ch)
    return ch


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_routes(p, summ, title, path):
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = plt.cm.tab10.colors
    for k, route in enumerate(summ['routes']):
        pts = [p.xy[v] for v in route]
        ax.plot([a for a, b in pts], [b for a, b in pts], '-', color=colors[k % 10], lw=1.6,
                label=f"EV{k + 1} (SoH {p.soh[k]:.2f})")
    cx = [p.xy[c] for c in range(1, p.N + 1)]
    ax.scatter([a for a, b in cx], [b for a, b in cx], c='k', s=25, zorder=3, label='customers')
    for c in range(1, p.N + 1):
        ax.annotate(str(c), p.xy[c], fontsize=7, xytext=(3, 3), textcoords='offset points')
    st = [p.xy[s] for s in p.stations]
    ax.scatter([a for a, b in st], [b for a, b in st], marker='^', c='green', s=140, zorder=4, label='charging stations')
    for s in p.stations:
        ax.annotate(f"{p.chg[s]:.3g}", p.xy[s], fontsize=8, xytext=(5, -10), textcoords='offset points', color='green')
    ax.scatter(*p.xy[0], marker='*', c='red', s=300, zorder=5, label='depot')
    ax.set_title(title)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_convergence(ga_h, ma_h, g1, g2, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for hs, lab, col in ((ga_h, 'GA', 'tab:blue'), (ma_h, 'MA (GA + local search)', 'tab:orange')):
        a = np.array(hs)
        m, s = a.mean(0), a.std(0)
        ax.plot(m, label=lab, color=col)
        ax.fill_between(range(len(m)), m - s, m + s, color=col, alpha=.15)
    ax.axhline(g1, color='gray', ls='--', label='Greedy NN')
    ax.axhline(g2, color='brown', ls=':', label='Greedy EDD')
    ax.set_xlabel('generation')
    ax.set_ylabel('best cost')
    ax.set_yscale('log')
    ax.set_title('Convergence (mean ± std over runs)')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Experiment
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--customers', type=int, default=25)
    ap.add_argument('--vehicles', type=int, default=None)
    ap.add_argument('--stations', type=int, default=4)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--pop', type=int, default=80)
    ap.add_argument('--gens', type=int, default=150)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='.')
    ap.add_argument('--instance', default=None, help='path of a Schneider E-VRPTW benchmark file (e.g. r101_21.txt)')
    ap.add_argument('--subset', type=int, default=None, help='use only the first N customers of the benchmark file')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.instance:
        p = EVRP.from_file(a.instance, a.subset, a.vehicles)
    else:
        p = EVRP(a.customers, a.vehicles or 4, a.stations, seed=a.seed)
    print(f"Instance: {p.name}: {p.N} customers, {p.K} EVs (SoH {[round(s, 2) for s in p.soh]}), "
          f"{p.S} stations (charging speed {[round(p.chg[s], 2) for s in p.stations][:6]}...)")

    rows = {}

    def record(name, ch, rt, evals):
        s = p.summary(ch)
        rows.setdefault(name, []).append(dict(cost=s['cost'], travel=s['travel'], energy=s['energy'],
                                              charge=s['charge'], late=s['late'], stops=s['stops'],
                                              soh_loss=s['soh_loss'], vehicles=s['vehicles'], rejected=p.rejected,
                                              feasible=s['feasible'], runtime=rt, evals=evals))
        return s

    t = time.time(); p.sim_calls = 0
    g1 = greedy_nearest_neighbour(p); record('Greedy-NN', g1, time.time() - t, p.sim_calls)
    t = time.time(); p.sim_calls = 0
    g2 = greedy_edd(p); record('Greedy-EDD', g2, time.time() - t, p.sim_calls)

    ga_h, ma_h = [], []
    best_ga = best_ma = None
    for r in range(a.runs):
        ch, h, rt, ev = run_ga(p, a.pop, a.gens, memetic=False, seed=100 + r)
        record('GA', ch, rt, ev); ga_h.append(h)
        if best_ga is None or ch.cost < best_ga.cost:
            best_ga = ch.copy()
        ch, h, rt, ev = run_ga(p, a.pop, a.gens, memetic=True, seed=100 + r)
        record('MA', ch, rt, ev); ma_h.append(h)
        if best_ma is None or ch.cost < best_ma.cost:
            best_ma = ch.copy()
        # GA with the SAME number of route simulations as the MA (fair comparison)
        ch, h, rt, ev = run_ga(p, a.pop, a.gens, memetic=False, seed=100 + r, max_evals=rows['MA'][-1]['evals'])
        record('GA-equalBudget', ch, rt, ev)
        print(f"run {r + 1}/{a.runs}: GA={rows['GA'][-1]['cost']:.1f} ({rows['GA'][-1]['runtime']:.1f}s)  "
              f"GA-EB={rows['GA-equalBudget'][-1]['cost']:.1f} ({rows['GA-equalBudget'][-1]['runtime']:.1f}s)  "
              f"MA={rows['MA'][-1]['cost']:.1f} ({rows['MA'][-1]['runtime']:.1f}s)")

    # ---- table ----
    print("\n" + "=" * 112)
    print(f"{'Method':<11}{'Cost':>16}{'Travel':>11}{'Energy':>13}{'Charge':>11}"
          f"{'Late':>9}{'Stops':>7}{'Veh':>5}{'SoH-loss%':>10}{'Feasible':>10}{'Time(s)':>9}{'Evals':>9}")
    print("-" * 112)
    final = {}
    for name, lst in rows.items():
        m = lambda k: float(np.mean([x[k] for x in lst]))
        sd = float(np.std([x['cost'] for x in lst]))
        feas = sum(x['feasible'] for x in lst)
        final[name] = dict(cost_mean=m('cost'), cost_std=sd, cost_best=min(x['cost'] for x in lst),
                           travel=m('travel'), energy=m('energy'), charge=m('charge'), late=m('late'),
                           stops=m('stops'), soh_loss=m('soh_loss'), vehicles=m('vehicles'), rejected=m('rejected'), feasible=f"{feas}/{len(lst)}", runtime=m('runtime'), evals=m('evals'))
        print(f"{name:<11}{m('cost'):>9.1f}±{sd:<6.1f}{m('travel'):>11.2f}{m('energy'):>13.1f}{m('charge'):>11.2f}"
              f"{m('late'):>9.2f}{m('stops'):>7.1f}{m('vehicles'):>5.1f}{m('soh_loss'):>10.2f}{feas:>5}/{len(lst):<4}{m('runtime'):>9.2f}{m('evals'):>9.0f}")
    print("=" * 112)
    imp_ga = 100 * (1 - final['GA']['cost_mean'] / final['Greedy-NN']['cost_mean'])
    imp_ma = 100 * (1 - final['MA']['cost_mean'] / final['GA']['cost_mean'])
    imp_eb = 100 * (1 - final['MA']['cost_mean'] / final['GA-equalBudget']['cost_mean'])
    print(f"GA improves over Greedy-NN by {imp_ga:.1f}% ; MA improves over GA by {imp_ma:.1f}% ; "
          f"MA improves over GA with equal budget by {imp_eb:.1f}%")

    # ---- outputs ----
    plot_convergence(ga_h, ma_h, g1.cost, g2.cost, os.path.join(a.out, 'convergence.png'))
    for name, ch in (('greedy_nn', g1), ('ga_best', best_ga), ('ma_best', best_ma)):
        s = p.summary(ch)
        plot_routes(p, s, f"{name}  cost={s['cost']:.1f}", os.path.join(a.out, f'routes_{name}.png'))
    s = p.summary(best_ma)
    print("\nBest MA routes (0=depot, > N = charging station):")
    for k, r in enumerate(s['routes']):
        print(f"  EV{k + 1}: {r}")
    with open(os.path.join(a.out, 'results.json'), 'w') as f:
        json.dump(final, f, indent=2)


if __name__ == '__main__':
    main()
