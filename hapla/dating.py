"""Fixed-frequency single-pulse dating from the ancestry HMM likelihood."""

__author__ = "Jonas Meisner"

from pathlib import Path
from time import perf_counter

import numpy as np

from hapla import local_cy as cy
from hapla.formats import sampleIndices
from hapla.maps import chromosome
from hapla.runtime import printTiming


### Safeguarded parabolic maximization (Brent) on a bracket [a, b] in log generations
class _Brent:
    GOLD = (3.0 - np.sqrt(5.0)) / 2.0

    def __init__(self, a, b, pts, lo_val, hi_val):
        self.a, self.b = float(a), float(b)
        self.lo_val, self.hi_val = float(lo_val), float(hi_val)
        ordered = sorted(pts, key=lambda item: item[1], reverse=True)
        self.x, self.fx = ordered[0]
        self.w, self.fw = ordered[1] if len(ordered) > 1 else ordered[0]
        self.v, self.fv = ordered[2] if len(ordered) > 2 else (self.w, self.fw)
        self.d = self.b - self.a
        self.e = self.b - self.a
        self.done = self.b - self.a <= 1e-3

    def proposal(self):
        if self.done:
            return None
        a, b, x, w, v = self.a, self.b, self.x, self.w, self.v
        fx, fw, fv = self.fx, self.fw, self.fv
        tol = 5e-4
        if b - a <= 1e-3 or max(x - a, b - x) <= tol:
            self.done = True
            return None
        mid = 0.5 * (a + b)
        step = None
        if abs(self.e) > tol and x != w and x != v and w != v:
            r = (x - w) * (fv - fx)
            q = (x - v) * (fw - fx)
            p = (x - v) * q - (x - w) * r
            q2 = 2.0 * (q - r)
            if (q - r) * (x - w) * (x - v) * (w - v) > 0.0 and q2 != 0.0:
                cand = -p / q2
                u = x + cand
                if tol <= abs(cand) < 0.5 * abs(self.e) and a + tol <= u <= b - tol:
                    self.e = self.d
                    step = cand
        if step is None:
            self.e = (b - x) if x < mid else (a - x)
            step = self.GOLD * self.e
        self.d = step
        return x + step

    def update(self, u, fu):
        if not np.isfinite(fu):
            raise ValueError("Date likelihood is not finite")
        if fu > self.fx:
            if u < self.x:
                self.b = self.x
            else:
                self.a = self.x
            self.v, self.fv = self.w, self.fw
            self.w, self.fw = self.x, self.fx
            self.x, self.fx = float(u), float(fu)
        else:
            if u < self.x:
                self.a = float(u)
            else:
                self.b = float(u)
            if fu >= self.fw or self.w == self.x:
                self.v, self.fv = self.w, self.fw
                self.w, self.fw = float(u), float(fu)
            elif fu >= self.fv or self.v == self.x or self.v == self.w:
                self.v, self.fv = float(u), float(fu)
        if self.b - self.a <= 1e-3:
            self.done = True

    def result(self):
        t = float(np.exp(self.x))
        status = "converged"
        if self.x == self.lo_val:
            status = "lower_bound"
        elif self.x == self.hi_val:
            status = "upper_bound"
        return t, self.fx, status


### Vertex of the concave parabola through ordered bracket points (a, fa), (m, fm), (b, fb)
def _parabolaVertex(a, fa, m, fm, b, fb):
    if not (a < m < b):
        return None
    da, db = m - a, m - b
    num = da * da * (fm - fb) - db * db * (fm - fa)
    den = 2.0 * (da * (fm - fb) - db * (fm - fa))
    if den <= 0.0:
        return None
    u = m - num / den
    return u if a < u < b else None


### Build an 8-point interior zoom grid across [a, b] (11 pts if midpoint known, else 10)
def _zoomGrid(a, b, pts):
    n = 11 if len(pts) == 3 else 10
    return np.linspace(a, b, n)


### Tighten a bracket from evaluated grid values and return (a, b, bracket_pts)
def _tighten(xs, vals):
    j = int(np.argmax(vals))
    lo, hi = max(0, j - 1), min(len(xs) - 1, j + 1)
    pts = [(float(xs[k]), float(vals[k])) for k in sorted({lo, j, hi})]
    return float(xs[lo]), float(xs[hi]), pts


### Maximize one or more log-time curves in lockstep over [lo, hi]
def _maximizeBatch(eval_batch, lo, hi, n):
    def evaluate(xs):
        vals = np.asarray(eval_batch(xs), dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("Date likelihood is not finite")
        return vals

    grid = np.linspace(np.log(lo), np.log(hi), 17)
    vals = evaluate(grid)
    brackets, resolved = [None] * n, [None] * n
    for j in range(n):
        col = vals[:, j]
        if np.ptp(col) <= 1e-6:
            resolved[j] = (None, float(col[0]), "flat")
        else:
            brackets[j] = _tighten(grid, col)

    # Two lockstep 8-point zooms shrink each bracket 25x (0.78 -> 0.031) in 2 passes
    for _ in range(2):
        subs, probes = [], []
        for br in brackets:
            if br is None or br[1] - br[0] <= 1e-3:
                subs.append(None)
                continue
            sub = _zoomGrid(*br)
            subs.append(sub)
            probes.extend(float(x) for x in sub)
        if probes:
            evaluate(probes)
        for j, sub in enumerate(subs):
            if sub is not None:
                brackets[j] = _tighten(sub, evaluate(sub)[:, j])

    # Verify parabolic peak in one lockstep 3-point pass [u - 5e-4, u, u + 5e-4] (width 1e-3)
    tris, probes = [], []
    for br in brackets:
        if br is not None and br[1] - br[0] > 1e-3 and len(br[2]) == 3:
            (xa, fa), (xm, fm), (xb, fb) = br[2]
            u = _parabolaVertex(xa, fa, xm, fm, xb, fb)
            if u is not None and xa + 5e-4 < u < xb - 5e-4:
                tri = [u - 5e-4, u, u + 5e-4]
                tris.append(tri)
                probes.extend(tri)
                continue
        tris.append(None)
    if probes:
        evaluate(probes)
    opts = [None] * n
    for j, br in enumerate(brackets):
        if br is None:
            continue
        a, b, pts = br
        tri = tris[j]
        if tri is not None:
            f_l, f_u, f_r = evaluate(tri)[:, j].tolist()
            fm = pts[1][1]
            if f_u >= max(fm, f_l, f_r) and f_u > f_l and f_u > f_r:
                resolved[j] = (float(np.exp(tri[1])), f_u, "converged")
                continue
            cand = sorted(dict(pts + list(zip(tri, (f_l, f_u, f_r)))).items())
            a, b, pts = _tighten([p[0] for p in cand], [p[1] for p in cand])
        opts[j] = _Brent(a, b, pts, grid[0], grid[-1])

    # Finish any unresolved or boundary curves with lockstep Brent
    for _ in range(40):
        step_pts = [(j, opt.proposal()) for j, opt in enumerate(opts) if opt is not None]
        step_pts = [(j, u) for j, u in step_pts if u is not None]
        if not step_pts:
            break
        svals = evaluate([u for _, u in step_pts])
        for idx, (j, u) in enumerate(step_pts):
            opts[j].update(u, float(svals[idx, j]))

    return [resolved[j] if resolved[j] is not None else opts[j].result() for j in range(n)]


### Bracket the best grid value and refine in log generations
def maximize(score, lo, hi, *, batch=None):
    if batch is not None:
        known = {}

        def evalBatch(xs):
            xs = [float(x) for x in xs]
            miss = list(dict.fromkeys(x for x in xs if x not in known))
            if miss:
                for x, fx in zip(miss, batch(miss)):
                    known[x] = float(fx)
            return np.array([[known[x]] for x in xs], dtype=np.float64)

        return _maximizeBatch(evalBatch, lo, hi, 1)[0]
    grid = np.linspace(np.log(lo), np.log(hi), 17)
    vals = np.asarray([score(x) for x in grid], dtype=np.float64)
    if not np.isfinite(vals).all():
        raise ValueError("Date likelihood is not finite")
    if np.ptp(vals) <= 1e-6:
        return None, float(vals[0]), "flat"
    a, b, pts = _tighten(grid, vals)
    opt = _Brent(a, b, pts, grid[0], grid[-1])
    for _ in range(40):
        u = opt.proposal()
        if u is None:
            break
        opt.update(u, float(score(u)))
    return opt.result()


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
    parts, index = [], {}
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
                parts.append((z, f, k, u, ds, j, int(cy.checkMapP(f))))
        C = len(index)
        if args.date_jackknife and C < 3:
            raise ValueError("Date jackknife requires at least three chromosomes")
        cache = {}

        def scoresBatch(xs):
            xs = [float(x) for x in xs]
            miss = list(dict.fromkeys(x for x in xs if x not in cache))
            if miss:
                ts = np.exp(np.array(miss, dtype=np.float64))
                ll = np.zeros((len(miss), C), dtype=np.float64)
                for z, p, c, use, d, j, safe_p in parts:
                    ll[:, j] += cy.mapScoreBatch(z, p, c, use, q, d, ts, safe_p)
                for row, x in zip(ll, miss):
                    cache[x] = row
            return [cache[x] for x in xs]

        t, ll, status = _maximizeBatch(
            lambda xs: np.array(scoresBatch(xs)).sum(axis=1, keepdims=True),
            args.date_min,
            args.date_max,
            1,
        )[0]
        if t is None:
            raise ValueError(
                "Admixture time is not identifiable from the selected samples and windows"
            )
        info = dict(
            generations=t,
            status=status,
            log_likelihood=ll,
            samples=len(pick),
            chromosomes=C,
            min_generations=args.date_min,
            max_generations=args.date_max,
        )
        printTiming(
            f"Date: {t:,.3f} generations ({status.replace('_', ' ')}).", perf_counter() - tick
        )
        if args.date_jackknife:
            lap = perf_counter()

            def looBatch(xs):
                mat = np.array(scoresBatch(xs))
                return mat.sum(axis=1, keepdims=True) - mat

            res = _maximizeBatch(looBatch, args.date_min, args.date_max, C)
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
        info.update(evaluations=len(cache), seconds=perf_counter() - tick)
        return info
    finally:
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
