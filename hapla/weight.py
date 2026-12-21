"""Emission weight from the autocorrelation of window evidence within called ancestry runs."""

__author__ = "Thomas Bøggild"

from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.runtime import printTiming

SAMPLES = 200  # individuals decoded for the estimate, spread evenly over the input order
SPAN = 1.5e6  # autocorrelation horizon in bp
MIN_LAG = 20  # minimum autocorrelation lag horizon in windows
MAX_LAG = 4096  # upper bound on autocorrelation lag horizon in windows
FLOOR = -20.0  # log-probability floor for exact zero frequencies
PILOT = 20.0  # generations for the pilot fits before dating
ROUNDS, TOLERANCE = 6, 0.005  # refit until the weight changes less than the tolerance
FIRST = 5  # iterations of the first fit (weight one), which only sets the starting weight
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


### Decode the sampled individuals in memory with the current model
def calls(data, P, Q, rate, dist, args, ew, pick):
    cols = np.ascontiguousarray((2 * pick[:, None] + [0, 1]).ravel(), dtype=np.int64)
    q, out = Q[pick], []
    for f, ((Z, c, use, regions, size), p) in enumerate(zip(data, P)):
        z = np.empty((len(cols), len(Z)), np.uint8)
        cy.transposeSubset(Z, cols, z)
        table = cy.emissionTable(p, c, Q.shape[1], ew=ew)
        cache = None if args.viterbi else cy.scaleTable(table, c, q, P=p if ew == 1.0 else None)
        D, ll, work = np.empty(z.shape, np.uint8), np.zeros(len(z)), {}
        for h0 in range(0, len(z), size):
            h1 = min(len(z), h0 + size)
            z_sub, q_sub = z[h0:h1], q[h0 // 2 : h1 // 2]
            D_sub, ll_sub = D[h0:h1], ll[h0:h1]
            for beg, end in regions:
                step = dist[f][beg:end] if dist is not None else None
                cy.decodeRegion(
                    z_sub,
                    table,
                    cache,
                    q_sub,
                    c,
                    use,
                    beg,
                    end,
                    rate,
                    step,
                    args.viterbi,
                    D_sub,
                    None,
                    ll_sub,
                    work,
                )
        del table, cache
        out.append((z, None, D, p))
    return out


### Integrated autocorrelation time of the per-window log-likelihood ratio between the called
### ancestry and its strongest competitor, pooled over long runs (Geyer initial positive sequence).
### Haplotypes run in parallel and are reduced in input order, so the result is thread-invariant
def tau(decoded, data, K, L, threads=1):
    if K < 2 or L < 1:
        return 1.0, 0, float("nan")
    num, den, runs = np.zeros(L + 1), np.zeros(L + 1), 0
    for item, (_, c, use, regions, _) in zip(decoded, data):
        if not any(end - beg >= 3 * L for beg, end in regions):
            continue
        z, table, D, *extra = item
        p = extra[0] if extra else None
        z_a = np.ascontiguousarray(z, np.uint8)
        d_a = np.ascontiguousarray(D, np.uint8)
        c_a = np.ascontiguousarray(c, np.int64)
        u_a = np.ascontiguousarray(use, np.uint8)
        if table is None:
            p_a = np.ascontiguousarray(p, np.float64).ravel()
            t_arr = cy.emissionTable(p_a, c_a, K)
            np.maximum(t_arr, FLOOR, out=t_arr)
            t_a = t_arr.ravel()
        else:
            t_a = np.ascontiguousarray(table, np.float64).ravel()
        for beg, end in regions:
            if end - beg >= 3 * L:
                runs += cy.tauRegion(z_a, t_a, d_a, c_a, u_a, beg, end, K, L, num, den, threads)
    if not runs or num[0] <= 1e-24 * den[0]:
        return 1.0, runs, float("nan")
    rho = num / den
    rho /= rho[0]
    t = 1.0
    for k in range(1, L // 2 + 1):
        pair = rho[2 * k - 1] + rho[2 * k]
        if pair <= 0:
            break
        t += 2 * pair
    return t, runs, float(rho[1])


### Fit, decode a sample, and set the weight to 1/tau; repeat from weight 1.0 until it settles
def estimate(data, Q, rate, dist, args, L, fit):
    K = Q.shape[1]
    pick = spread(len(Q), SAMPLES)
    ew, done, last = 1.0, False, None
    info = dict(samples=len(pick), max_lag=L, runs=[], lag1=[], tau=[], weights=[])
    fallback = "No called run is long enough to estimate the weight. Using weight 1.0."
    # Even the shortest lag needs three horizons within one chain
    span = 3 * min(L, MIN_LAG)
    if not any(end - beg >= span for _, _, _, regions, _ in data for beg, end in regions):
        info["runs"].append(0)
        info["converged"] = False
        print(fallback, flush=True)
        return 1.0, info, None
    for r in range(ROUNDS):
        tick = perf_counter()
        iters = min(args.iter, FIRST) if r == 0 else None
        print(f"\nEmission weight, round {r + 1} (weight {ew:.3f}):", flush=True)
        Pr, Qr = fit(ew, iters)
        decoded = calls(data, Pr, Qr, rate, dist, args, ew, pick)
        lag = L
        while True:
            t, runs, rho1 = tau(decoded, data, K, lag, args.threads)
            if runs or lag <= MIN_LAG:
                break
            lag = max(MIN_LAG, lag // 2)
        del decoded
        info["runs"].append(runs)
        if not runs or not np.isfinite(rho1):
            if r == 0:
                print(fallback, flush=True)
                info["converged"] = False
                return 1.0, info, None
            print(
                f"No called run is long enough to refine the weight. Keeping weight {ew:.3f}.",
                flush=True,
            )
            info["converged"] = False
            return ew, info, None
        L = lag
        info["max_lag"] = lag
        nxt = float(1.0 / t)
        done = abs(nxt - ew) < TOLERANCE
        ew = nxt
        info["lag1"].append(round(rho1, 4))
        info["tau"].append(round(float(t), 4))
        info["weights"].append(round(ew, 4))
        printTiming(f"Runs: {runs:,}, tau: {t:.3f}, weight: {ew:.3f}.", perf_counter() - tick)
        if done:
            last = (Pr, Qr) if (r > 0 or args.iter <= FIRST) else None
            break
        del Pr, Qr
    info["converged"] = done
    return ew, info, last
