"""Emission weight from the autocorrelation of window evidence within called ancestry runs."""

__author__ = "Thomas Bøggild"

from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.runtime import printTiming

SAMPLES = 200  # individuals decoded for the estimate, spread evenly over the input order
SPAN = 1.5e6  # autocorrelation horizon in BP (at least MIN_LAG windows); runs span 3 horizons
MIN_LAG = 20  # minimum autocorrelation lag horizon in windows
FLOOR = -20.0  # log-probability floor for exact zero frequencies
INIT = 0.2  # initial emission weight for the pilot step
PILOT = 20.0  # generations for the pilot fits before dating
FIRST = 5  # iterations of the pilot step at INIT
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
    return max(MIN_LAG, int(round(SPAN / np.median(g)))) if len(g) else MIN_LAG


### Decode the sampled individuals in memory with the current model
def calls(data, P, Q, rates, dist, args, ew, pick):
    cols = (2 * pick[:, None] + [0, 1]).ravel()
    q, out = Q[pick], []
    for f, ((Z, c, use, regions, _), p) in enumerate(zip(data, P)):
        z = np.ascontiguousarray(Z[:, cols].T)
        table = cy.emissionTable(p, c, Q.shape[1])
        weighted = table if ew == 1.0 else table * ew
        cache = None if args.viterbi else cy.scaleTable(weighted, c, q)
        D, ll, work = np.empty(z.shape, np.uint8), np.zeros(len(z)), {}
        for beg, end in regions:
            step = dist[f][beg:end] if dist is not None else None
            cy.decodeRegion(
                z,
                weighted,
                cache,
                q,
                c,
                use,
                beg,
                end,
                rates,
                step,
                args.viterbi,
                D,
                None,
                ll,
                work,
            )
        del weighted, cache
        np.maximum(table, FLOOR, out=table)
        out.append((z, table, D, p))
    return out


### Unnormalized autocovariance of one centred run at lags 0..L (power-of-two zero-padded FFT)
def acov(x, L):
    x = x - x.mean()
    m = 1 << (len(x) + L - 1).bit_length()
    f = np.fft.rfft(x, m)
    return np.fft.irfft(f * np.conj(f), m)[: L + 1]


### Expected per-window LLR under called ancestry a against competitor b
def expectedLLR(p, table, c, K, beg, end, a, b):
    lo, hi = int(c[beg]), int(c[end])
    if hi == lo:
        return np.zeros(end - beg)
    P = p.reshape(-1, K)[lo:hi]
    L = table.reshape(-1, K)[lo:hi]
    cs = np.empty(hi - lo + 1)
    cs[0] = 0.0
    np.cumsum(P[:, a] * (L[:, a] - L[:, b]), out=cs[1:])
    return np.diff(cs[c[beg : end + 1] - lo])


### Integrated autocorrelation time of the per-window log-likelihood ratio between the called
### ancestry and its strongest competitor, pooled over long runs (Geyer initial positive sequence).
### Haplotypes run in parallel and are reduced in input order, so the result is thread-invariant
def tau(decoded, data, K, L, threads=1):
    if K < 2 or L < 1:
        return 1.0, 0, float("nan")
    num, den, runs = np.zeros(L + 1), np.zeros(L + 1), 0
    for item, (_, c, use, regions, _) in zip(decoded, data):
        z, table, D, *extra = item
        p = extra[0] if extra else None
        z_a = np.ascontiguousarray(z, np.uint8)
        d_a = np.ascontiguousarray(D, np.uint8)
        t_a = np.ascontiguousarray(table, np.float64).ravel()
        c_a = np.ascontiguousarray(c, np.int64)
        u_a = np.ascontiguousarray(use, np.uint8)
        for beg, end in regions:
            runs += cy.tauRegion(z_a, t_a, d_a, c_a, u_a, beg, end, K, L, num, den, p, threads)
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


### Estimate the emission weight in two steps: a pilot fit at INIT, then a full fit at 1/tau
def estimate(data, P, Q, rates, dist, args, L, fit):
    K = Q.shape[1]
    pick = spread(len(Q), SAMPLES)
    ew = INIT
    info = dict(samples=len(pick), max_lag=L, runs=[], lag1=[], tau=[], weights=[])
    last = None
    for step, iters in enumerate((min(args.iter, FIRST), None), 1):
        tick = perf_counter()
        print(f"\nEmission weight, step {step} (weight {ew:.3f}):", flush=True)
        Pr, Qr = fit(ew, iters)
        decoded = calls(data, Pr, Qr, rates, dist, args, ew, pick)
        lag = L
        t, runs, rho1 = tau(decoded, data, K, lag, args.threads)
        while not runs and lag > MIN_LAG:
            lag = max(MIN_LAG, lag // 2)
            t, runs, rho1 = tau(decoded, data, K, lag, args.threads)
        info["runs"].append(runs)
        if not runs or not np.isfinite(rho1):
            if step == 1:
                print(
                    "No called run is long enough to estimate the weight. Using weight 1.0.",
                    flush=True,
                )
                return 1.0, info, None
            print(
                f"No called run is long enough to refine the weight. Keeping weight {ew:.3f}.",
                flush=True,
            )
            return ew, info, (Pr, Qr)
        info["max_lag"] = lag
        ew = float(1.0 / t)
        info["lag1"].append(round(rho1, 4))
        info["tau"].append(round(float(t), 4))
        info["weights"].append(round(ew, 4))
        printTiming(f"Runs: {runs:,}, tau: {t:.3f}, weight: {ew:.3f}.", perf_counter() - tick)
        if step == 2:
            last = (Pr, Qr)
    return ew, info, last
