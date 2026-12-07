"""Emission weight from the autocorrelation of window evidence within called ancestry runs."""

__author__ = "Thomas Bøggild"

from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.runtime import printTiming

SAMPLES = 200  # individuals decoded for the estimate, spread evenly over the input order
SPAN = 1.5e6  # autocorrelation horizon in BP (at least 20 windows); runs must span three horizons
FLOOR = -20.0  # log-probability floor for exact zero frequencies
PILOT = 20.0  # generations for the fits before dating
ROUNDS, TOLERANCE = 6, 0.005  # refit until the weight changes less than the tolerance
FIRST = 5  # iterations of the first fit (weight one), which only sets the starting weight
SUBSET = 5000  # larger samples fit the weight and the date on this many, spread evenly over the input order
FFT_THREADS = 4  # numpy holds the GIL around each small FFT, so more threads do not help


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
    return max(20, int(round(SPAN / np.median(g)))) if len(g) else 20


### Decode the sampled individuals in memory with the current model
def calls(data, P, Q, rates, dist, args, ew, pick):
    cols = (2 * pick[:, None] + [0, 1]).ravel()
    q, out = Q[pick], []
    for f, ((Z, c, use, regions, _), p) in enumerate(zip(data, P)):
        z = np.ascontiguousarray(Z[:, cols].T)
        table = cy.emissionTable(p, c, Q.shape[1])
        weighted = table * ew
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
        out.append((z, np.maximum(table, FLOOR), D))
    return out


### Unnormalized autocovariance of one centred run at lags 0..L (zero-padded FFT)
def acov(x, L):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f), 2 * n)[: L + 1]


### Integrated autocorrelation time of the per-window log-likelihood ratio between the called
### ancestry and its strongest competitor, pooled over long runs (Geyer initial positive sequence).
### The FFTs run in threads; their sums keep the run order, so the result does not depend on threads
def tau(decoded, data, K, L, threads=1):
    num, den, runs, xs = np.zeros(L + 1), np.zeros(L + 1), 0, []
    for (z, table, D), (_, c, use, regions, _) in zip(decoded, data):
        for beg, end in regions:
            E = cy.emissions(z, table, c, use, K, beg, end)
            ok = (z[:, beg:end] != 255) & (np.asarray(use[beg:end], bool))
            for h in range(len(z)):
                d = D[h, beg:end]
                b = np.r_[0, np.flatnonzero(np.diff(d)) + 1, len(d)]
                for s, e in zip(b[:-1], b[1:]):
                    if e - s < 3 * L:
                        continue
                    e_run = E[h, s:e][ok[h, s:e]]
                    if len(e_run) < 3 * L:
                        continue
                    a = d[s]
                    tot = e_run.sum(0)
                    tot[a] = -np.inf
                    xs.append(e_run[:, a] - e_run[:, int(tot.argmax())])
                    den += len(xs[-1]) - np.arange(L + 1)
                    runs += 1
    with ThreadPoolExecutor(max(1, min(threads, FFT_THREADS))) as pool:
        for part in pool.map(acov, xs, repeat(L)):
            num += part
    if not runs or num[0] <= 0:
        return 1.0, runs, float("nan")
    rho = num / den
    rho /= rho[0]
    t = 1.0
    for k in range(1, L // 2):
        pair = rho[2 * k - 1] + rho[2 * k]
        if pair <= 0:
            break
        t += 2 * pair
    return t, runs, float(rho[1])


### Fit, decode a sample, and set the weight to 1/tau; repeat from the new weight until it settles
def estimate(data, P, Q, rates, dist, args, L, fit):
    K = Q.shape[1]
    pick = spread(len(Q), SAMPLES)
    ew, done, last = 1.0, False, None
    info = dict(samples=len(pick), max_lag=L, runs=[], lag1=[], tau=[], weights=[])
    for r in range(ROUNDS):
        tick = perf_counter()
        print(f"\nEmission weight, round {r + 1} (weight {ew:.3f}):", flush=True)
        Pr, Qr = last = fit(ew, min(args.iter, FIRST) if r == 0 else None)
        decoded = calls(data, Pr, Qr, rates, dist, args, ew, pick)
        t, runs, rho1 = tau(decoded, data, K, L, args.threads)
        info["runs"].append(runs)
        if not runs:
            print("No called run is long enough to estimate the weight. Keeping it.", flush=True)
            break
        done, ew = abs(1.0 / t - ew) < TOLERANCE, float(1.0 / t)
        info["lag1"].append(round(rho1, 4))
        info["tau"].append(round(float(t), 4))
        info["weights"].append(round(ew, 4))
        printTiming(f"Runs: {runs:,}, tau: {t:.3f}, weight: {ew:.3f}.", perf_counter() - tick)
        if done:
            break
    info["converged"] = done
    return ew, info, last
