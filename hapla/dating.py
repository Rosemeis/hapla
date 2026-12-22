"""Fixed-frequency single-pulse dating from the ancestry HMM likelihood."""

__author__ = "Jonas Meisner"

from pathlib import Path
from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.formats import sampleIndices
from hapla.maps import chromosome
from hapla.runtime import printTiming

SWITCH_THRESHOLD = 1000.0  # strict likelihood-ratio cutoff to avoid erasing real recombinations


### Refine each log-time peak on a common grid, retaining boundary optima
def maximize(score, lo, hi, cache=None):
    xs = np.linspace(np.log(lo), np.log(hi), 9) if cache is None else np.array(sorted(cache))
    tol = 5e-4
    flat = None
    while True:
        vals = score(xs)
        if not np.isfinite(vals).all():
            raise ValueError("Date likelihood is not finite")
        if flat is None:
            flat = np.ptp(vals, axis=0) <= 1e-6

        # Share new probes across all chromosome jackknife curves
        peaks = vals.argmax(axis=0)
        probes = []
        for j, i in enumerate(peaks):
            a, x, b = xs[max(0, i - 1)], xs[i], xs[min(i + 1, len(xs) - 1)]
            dx, dy = x - a, b - x
            if flat[j] or max(dx, dy) <= tol:
                continue
            if min(dx, dy) < tol:
                probes.extend(np.linspace(a, b, 6)[1:-1])
            elif b - a > 0.1:
                probes.extend(np.linspace(a, x, 4)[1:-1])
                probes.extend(np.linspace(x, b, 4)[1:-1])
            else:
                # Locate the parabolic peak and check both flanks
                u = (vals[i, j] - vals[i - 1, j]) / dx
                v = (vals[i, j] - vals[i + 1, j]) / dy
                t = x + 0.5 * (dy * u - dx * v) / (u + v) if u + v else x
                probes.extend((t - tol / 2, t, t + tol / 2))
        if not probes:
            break
        xs = np.union1d(xs, probes)

    out = []
    for j, i in enumerate(peaks):
        ll = float(vals[i, j])
        if flat[j]:
            out.append((None, float(vals[0, j]), "flat"))
        elif i == 0:
            out.append((lo, ll, "lower_bound"))
        elif i == len(xs) - 1:
            out.append((hi, ll, "upper_bound"))
        else:
            out.append((float(np.exp(xs[i])), ll, "converged"))
    return out


### Cache compact target labels once, then score chromosomes with bounded scratch
def fit(data, P, Q, chroms, ids, dist, args, tmp):
    tick = perf_counter()
    pick = (
        sampleIndices(ids, args.date_samples, ordered=True)
        if args.date_samples
        else np.arange(len(ids))
    )
    q = np.ascontiguousarray(Q[pick], dtype=np.float64)
    K = q.shape[1]
    if len(pick):
        q, _ = cy._checkQA(q, len(pick), K, 1.0)
    h = np.ascontiguousarray((2 * pick[:, None] + [0, 1]).ravel(), dtype=np.int64)
    n_h = len(h)
    total_w = sum(end - beg for _, _, _, regions, _ in data for beg, end in regions)
    n_bytes = n_h * total_w
    budget = getattr(args, "buffer_mb", 0) * 1024**2
    if not n_bytes:
        raw = np.empty(0, np.uint8)
    elif n_bytes <= budget:
        raw = np.empty(n_bytes, np.uint8)
    else:
        raw = np.memmap(Path(tmp) / "labels", mode="w+", dtype=np.uint8, shape=(n_bytes,))
    parts, index, work = [], {}, {}
    try:
        off = 0
        for (Z, c, use, regions, size), p, names, d in zip(data, P, chroms, dist):
            for (beg, end), name in zip(regions, names):
                w = end - beg
                z = raw[off : off + n_h * w].reshape(n_h, w)
                off += n_h * w
                if args.date_samples:
                    cy.transposeSubset(Z, h, z, beg, end)
                elif n_h and w:
                    cy.transposeBatch(Z[beg:end], 0, n_h, z)
                j = index.setdefault(chromosome(name), len(index))
                a, b = c[beg], c[end]
                f = np.ascontiguousarray(p[a * K : b * K], dtype=np.float64)
                k = np.ascontiguousarray(c[beg : end + 1] - a, dtype=np.int64)
                u = np.ascontiguousarray(use[beg:end], dtype=np.uint8)
                ds = np.ascontiguousarray(d[beg:end], dtype=np.float64)
                if not np.isfinite(ds).all() or np.any(ds < 0):
                    raise ValueError(
                        "Genetic distances must be finite, nonnegative, and match the windows"
                    )
                ds1 = ds[1:]
                d_max = float(ds1.max()) if len(ds1) else 0.0
                pos = ds1[ds1 > 0]
                d_min = float(pos.min()) if len(pos) else float("inf")
                parts.append((z, f, k, u, ds, j, int(cy.checkMapP(f)), (d_max, d_min)))
        C = len(index)
        if args.date_jackknife and C < 3:
            raise ValueError("Date jackknife requires at least three chromosomes")
        cache = {}

        def score(xs, loo=False):
            miss = [x for x in xs if x not in cache]
            if miss:
                ts = np.clip(np.exp(miss), args.date_min, args.date_max)
                ll = np.zeros((len(miss), C), dtype=np.float64)
                for z, p, c, use, d, j, safe_p, dstats in parts:
                    ll[:, j] += cy.mapScoreBatch(z, p, c, use, q, d, ts, safe_p, work, True, dstats)
                cache.update(zip(miss, ll))
            mat = np.array([cache[x] for x in xs])
            total = mat.sum(axis=1, keepdims=True)
            return total - mat if loo else total

        t, ll, status = maximize(score, args.date_min, args.date_max)[0]
        if t is None:
            raise ValueError(
                "Admixture time is not identifiable from the selected samples and windows"
            )
        evals = 0
        swaps = 0
        if getattr(args, "phase_correct", False) and K > 1 and len(pick):
            lap = perf_counter()
            used = (n_bytes if n_bytes <= budget else 0) + sum(a.nbytes for a in work.values())
            rem = max(1, budget - used) if budget > 0 else 0
            for z, p, c, use, d, _, _, _ in parts:
                swaps += cy.phaseSwap(z, p, c, use, q, t, d, SWITCH_THRESHOLD, work, rem)
            for key in ("ps_buf", "ps_flip", "ps_p", "ps_ok"):
                work.pop(key, None)
            if swaps:
                evals = len(cache)
                cache.clear()
                t, ll, status = maximize(score, args.date_min, args.date_max)[0]
                if t is None:
                    raise ValueError(
                        "Admixture time is not identifiable from the selected samples and windows"
                    )
                printTiming(f"Date phase corrections: {swaps:,}.", perf_counter() - lap)
        info = dict(
            generations=t,
            status=status,
            log_likelihood=ll,
            samples=len(pick),
            chromosomes=C,
            min_generations=args.date_min,
            max_generations=args.date_max,
            phase_corrections=swaps,
        )
        printTiming(
            f"Date: {t:,.3f} generations ({status.replace('_', ' ')}).", perf_counter() - tick
        )
        if args.date_jackknife:
            lap = perf_counter()
            res = maximize(lambda xs: score(xs, True), args.date_min, args.date_max, cache)
            dates = [float("nan") if r[0] is None else r[0] for r in res]
            valid = status == "converged" and all(r[2] == "converged" for r in res)
            info["jackknife_dates"] = dates
            info["jackknife_status"] = "complete" if valid else "unresolved"
            if valid:
                x = np.log(dates)
                se = np.sqrt((C - 1) / C * np.sum((x - x.mean()) ** 2))
                info.update(
                    log_time_se=float(se),
                    lower=float(t * np.exp(-1.96 * se)),
                    upper=float(t * np.exp(1.96 * se)),
                )
            printTiming(
                "Chromosome jackknife complete." if valid else "Chromosome jackknife unresolved.",
                perf_counter() - lap,
            )
        info.update(evaluations=evals + len(cache), seconds=perf_counter() - tick)
        return info
    finally:
        work.clear()
        parts.clear()
        raw = None


### Write the fitted time and optional chromosome uncertainty in one row
def writeDate(path, info):
    keys = (
        "generations",
        "lower",
        "upper",
        "log_time_se",
        "status",
        "samples",
        "chromosomes",
        "log_likelihood",
    )
    row = [
        f"{info[k]:.10g}"
        if isinstance(info.get(k), (float, np.floating))
        else str(info.get(k, "NA"))
        for k in keys
    ]
    Path(path).write_text("\t".join(keys) + "\n" + "\t".join(row) + "\n", encoding="utf-8")
