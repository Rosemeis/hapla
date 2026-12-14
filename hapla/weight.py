"""Emission weight from the autocorrelation of window evidence within called ancestry runs."""

__author__ = "Thomas Bøggild"

from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.runtime import printTiming

SAMPLES = 200  # individuals decoded for the estimate, spread evenly over the input order
SPAN = 1.5e6  # autocorrelation horizon in BP (at least MIN_LAG windows); runs span 3 horizons
MIN_LAG = 20  # minimum autocorrelation lag horizon in windows
MAX_LAG = 4096  # upper bound on autocorrelation lag horizon in windows
FLOOR = -20.0  # log-probability floor for exact zero frequencies
INIT = 1.0  # starting emission weight; the first fit only sets the starting point of the iteration
ROUNDS, TOLERANCE = 6, 0.005  # refit until the weight changes less than the tolerance
PILOT = 20.0  # generations for the fits before dating
FIRST = 5  # iterations of the first fit (at INIT)
CENTRING = ("mean", "expected")  # tract-mean centring (default) or model-expected LLR per window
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
    cols = (2 * pick[:, None] + [0, 1]).ravel()
    q, out = Q[pick], []
    for f, ((Z, c, use, regions, size), p) in enumerate(zip(data, P)):
        z = np.ascontiguousarray(Z[:, cols].T)
        table = cy.emissionTable(p, c, Q.shape[1])
        weighted = table if ew == 1.0 else table * ew
        cache = None if args.viterbi else cy.scaleTable(weighted, c, q)
        D, ll, work = np.empty(z.shape, np.uint8), np.zeros(len(z)), {}
        if not len(z):
            out.append((z, None, D, p))
            continue
        step_h = max(2, (size // 2) * 2) if size and size < len(z) else len(z)
        for h0 in range(0, len(z), step_h):
            h1 = min(len(z), h0 + step_h)
            z_sub, q_sub = z[h0:h1], q[h0 // 2 : h1 // 2]
            D_sub, ll_sub = D[h0:h1], ll[h0:h1]
            for beg, end in regions:
                step = dist[f][beg:end] if dist is not None else None
                cy.decodeRegion(
                    z_sub,
                    weighted,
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
        del table, weighted, cache
        out.append((z, None, D, p))
    return out


### Integrated autocorrelation time of the per-window log-likelihood ratio between the called
### ancestry and its strongest competitor, pooled over long runs (Geyer initial positive sequence).
### Haplotypes run in parallel and are reduced in input order, so the result is thread-invariant
def tau(decoded, data, K, L, threads=1, centring="mean"):
    if K < 2 or L < 1:
        return 1.0, 0, float("nan")
    max_w = max((end - beg for _, _, _, regions, _ in data for beg, end in regions), default=0)
    if max_w < 3 * L:
        return 1.0, 0, float("nan")
    num, den, runs = np.zeros(L + 1), np.zeros(L + 1), 0
    for item, (_, c, use, regions, _) in zip(decoded, data):
        if not any(end - beg >= 3 * L for beg, end in regions):
            continue
        z, table, D, *extra = item
        p = extra[0] if extra else None
        # tract-mean centring unless the model-expected LLR is requested
        mu_p = p if centring == "expected" else None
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
                runs += cy.tauRegion(
                    z_a, t_a, d_a, c_a, u_a, beg, end, K, L, num, den, mu_p, threads
                )
    if not runs or num[0] <= 0:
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


### Fit, decode a sample and set the weight to 1/tau; repeat from the new weight until it settles
### (fixed point w = 1/tau(w), started at INIT). The last fit is returned for reuse when converged
def estimate(data, P, Q, rate, dist, args, L, fit):
    K = Q.shape[1]
    pick = spread(len(Q), SAMPLES)
    centring = getattr(args, "weight_centring", "mean")
    ew, done, last = INIT, False, None
    info = dict(
        samples=len(pick), max_lag=L, centring=centring, runs=[], lag1=[], tau=[], weights=[]
    )
    for r in range(ROUNDS):
        tick = perf_counter()
        print(f"\nEmission weight, round {r + 1} (weight {ew:.3f}):", flush=True)
        Pr, Qr = fit(ew, min(args.iter, FIRST) if r == 0 else None)
        decoded = calls(data, Pr, Qr, rate, dist, args, ew, pick)
        lag = L
        t, runs, rho1 = tau(decoded, data, K, lag, args.threads, centring)
        while not runs and lag > MIN_LAG:
            lag = max(MIN_LAG, lag // 2)
            t, runs, rho1 = tau(decoded, data, K, lag, args.threads, centring)
        info["runs"].append(runs)
        if not runs or not np.isfinite(rho1):
            if last is None:
                print(
                    "No called run is long enough to estimate the weight. Using weight 1.0.",
                    flush=True,
                )
                info["converged"] = False
                return 1.0, info, None
            print(
                f"No called run is long enough to refine the weight. Keeping weight {ew:.3f}.",
                flush=True,
            )
            break
        last = (Pr, Qr)
        info["max_lag"] = lag
        done, ew = abs(1.0 / t - ew) < TOLERANCE, float(1.0 / t)
        info["lag1"].append(round(rho1, 4))
        info["tau"].append(round(float(t), 4))
        info["weights"].append(round(ew, 4))
        printTiming(f"Runs: {runs:,}, tau: {t:.3f}, weight: {ew:.3f}.", perf_counter() - tick)
        if done:
            break
    info["converged"] = done
    return ew, info, last
