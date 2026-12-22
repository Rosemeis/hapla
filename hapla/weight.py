"""Emission weight from the autocorrelation of window evidence within called ancestry runs."""

__author__ = "Thomas Bøggild"

from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.maps import chromosome
from hapla.runtime import printTiming

SAMPLES = 200  # individuals decoded for the estimate, spread evenly over the input order
SPAN = 1.5e6  # autocorrelation horizon in bp
MIN_LAG = 20  # minimum autocorrelation lag horizon in windows
MAX_LAG = 4096  # upper bound on autocorrelation lag horizon in windows
FLOOR = -20.0  # log-probability floor for exact zero frequencies
PILOT = 20.0  # generations for the pilot fits before dating
ROUNDS, TOLERANCE = 6, 0.005  # refit until the weight changes less than the tolerance
FIRST = 5  # maximum iterations for the first pilot fit
SUBSET = 5000  # larger cohorts fit the weight and/or date on an even spread of this many samples


### Up to m indices spread evenly over n
def spread(n, m):
    return np.unique(np.linspace(0, n - 1, min(m, n)).astype(np.int64))


### Spacing of window midpoints within chains
def gaps(rows, regions):
    mid = np.array([(r[1] + r[2]) / 2 for r in rows], dtype=np.float64)
    return np.concatenate([np.diff(mid[beg:end]) for beg, end in regions])


### Lag horizon in windows from the median spacing
def horizon(spacing):
    g = np.concatenate(spacing) if spacing else np.empty(0)
    g = g[g > 0]
    if not len(g):
        return MIN_LAG
    return min(MAX_LAG, max(MIN_LAG, int(round(SPAN / np.median(g)))))


### Scratch dictionary carrying an optional byte budget for decodeRegion
class _Work(dict):
    __slots__ = ("budget",)

    def __init__(self, budget=0):
        super().__init__()
        self.budget = budget


### Decode the sampled individuals in memory with the current model
def calls(data, P, Q, rate, dist, ew, pick, zs=None, budget=0):
    cols = (
        None
        if zs is not None
        else np.ascontiguousarray((2 * pick[:, None] + [0, 1]).ravel(), dtype=np.int64)
    )
    q, out = Q[pick], []
    for f, ((Z, c, use, regions, size), p) in enumerate(zip(data, P)):
        if zs is not None:
            z = zs[f]
        else:
            z = np.empty((len(cols), len(Z)), np.uint8)
            cy.transposeSubset(Z, cols, z)
        table = cy.emissionTable(p, c, Q.shape[1], ew=ew)
        cache = cy.scaleTable(table, c, q, P=p if ew == 1.0 else None)
        D = np.empty_like(z)
        work = _Work(max(0, budget - z.nbytes - D.nbytes)) if budget > 0 else {}
        for h0 in range(0, len(z), size):
            h1 = min(len(z), h0 + size)
            z_sub, q_sub = z[h0:h1], q[h0 // 2 : h1 // 2]
            dst = D[h0:h1]
            for beg, end in regions:
                step = dist[f][beg:end] if dist is not None else None
                cy.decodeRegion(
                    z_sub, table, cache, q_sub, c, use, beg, end, rate, step, dst, None, None, work
                )
        del table, cache
        out.append((z, p, D))
    return out


### Integrated autocorrelation time from Geyer's initial positive sequence
def integrated(num, den):
    if num[0] <= 1e-24 * den[0]:
        return 1.0, float("nan")
    rho = num / den
    rho /= rho[0]
    t = 1.0
    for k in range(1, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0:
            break
        t += 2 * pair
    return t, float(rho[1])


### Pool runs in input order and keep chromosome sums for the log
def tau(decoded, data, K, L, threads=1, chroms=(), parts=None):
    if K < 2 or L < 1:
        return 1.0, 0, float("nan")
    sums, runs = np.zeros((2, L + 1)), 0
    for f, ((z, p, D), (_, c, use, regions, _)) in enumerate(zip(decoded, data)):
        table = None
        for i, (beg, end) in enumerate(regions):
            if end - beg < 3 * L:
                continue
            # Build one unweighted table per eligible file
            if table is None:
                table = cy.emissionTable(p, c, K)
                np.maximum(table, FLOOR, out=table)
            buf = sums if parts is None else np.zeros((2, L + 1))
            n = cy.tauRegion(z, table, D, c, use, beg, end, K, L, buf[0], buf[1], threads)
            runs += n
            if parts is not None and n:
                # Pool before merging repeated chromosomes across files
                sums += buf
                name = chromosome(chroms[f][i])
                r, prev = parts.get(name, (0, None))
                if prev is not None:
                    buf += prev
                parts[name] = r + n, buf
        del table
    t, rho = integrated(*sums)
    return t, runs, rho


### Report standalone weights at the shared lag without refitting
def diagnostics(info, parts):
    rows = []
    for name, (runs, buf) in parts.items():
        if not runs:
            rows.append((name, 0, 0, None))
            continue
        num, den = buf
        t, rho = integrated(num, den)
        rows.append((name, runs, int(den[0]), 1.0 / t if np.isfinite(rho) else None))
    valid = [name for name, _, _, w in rows if w is not None]
    info["contributing_chromosomes"] = f"{len(valid)}/{len(rows)}"
    info["chromosome_weights"] = rows
    if len(valid) == 1 and info["weights"]:
        print(f"Warning: Only chromosome {valid[0]} has an estimable emission weight.", flush=True)


### Fit, decode a sample, and iterate 1/tau until the weight settles
def estimate(data, Q, rate, dist, args, L, fit, chroms=()):
    K = Q.shape[1]
    pick = spread(len(Q), SAMPLES)
    ew = 0.5
    info = dict(samples=len(pick), max_lag=L, runs=[], lag1=[], tau=[], weights=[], converged=False)
    names = {chromosome(s): (0, None) for cs in chroms for s in cs}
    multi = len(names) > 1
    last, saved = None, names

    # Skip fitting if no chain can supply a run at the minimum lag
    lag = min(L, MIN_LAG)
    eligible = any(end - beg >= 3 * lag for _, _, _, regions, _ in data for beg, end in regions)
    if not eligible:
        info["runs"].append(0)
        if multi:
            info["max_lag"] = lag
    zs = None
    if eligible:
        cols = np.ascontiguousarray((2 * pick[:, None] + [0, 1]).ravel(), dtype=np.int64)
        zs = []
        for Z, _, _, _, _ in data:
            z = np.empty((len(cols), len(Z)), np.uint8)
            cy.transposeSubset(Z, cols, z)
            zs.append(z)
    try:
        for r in range(ROUNDS if eligible else 0):
            tick = perf_counter()
            iters = FIRST if r == 0 and args.iter > FIRST else None
            print(f"\nEmission weight, round {r + 1} (weight {ew:.3f}):", flush=True)
            Pr, Qr, ready = fit(ew, iters)
            budget = getattr(args, "buffer_mb", 0) * 1024**2
            decoded = calls(data, Pr, Qr, rate, dist, ew, pick, zs, budget)
            parts = names.copy() if multi else None
            lag = L
            while True:
                t, runs, rho1 = tau(decoded, data, K, lag, args.threads, chroms, parts)
                if runs or lag <= MIN_LAG:
                    break
                lag = max(MIN_LAG, lag // 2)
            del decoded
            info["runs"].append(runs)
            # Keep the last usable round if a later pilot fails
            valid = runs and np.isfinite(rho1)
            if valid or (multi and r == 0):
                info["max_lag"], saved = lag, parts
            if not valid:
                if r:
                    print(f"No usable ancestry runs. Keeping weight {ew:.3f}.", flush=True)
                break
            L = lag
            prev, ew = ew, float(1.0 / t)
            info["lag1"].append(round(rho1, 4))
            info["tau"].append(round(float(t), 4))
            info["weights"].append(round(ew, 4))
            printTiming(f"Runs: {runs:,}, tau: {t:.3f}, weight: {ew:.3f}.", perf_counter() - tick)
            # A truncated pilot cannot establish convergence
            if ready and abs(ew - prev) < TOLERANCE:
                info["converged"] = True
                last = Pr, Qr
                break
            del Pr, Qr
    finally:
        zs = None
    if not info["weights"]:
        ew = 1.0
        print("No usable ancestry runs to estimate the weight. Using weight 1.0.", flush=True)
    if multi:
        diagnostics(info, saved)
    return ew, info, last
