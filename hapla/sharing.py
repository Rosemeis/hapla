"""Population structure from matching haplotype cluster sequences."""

__author__ = "Jonas Meisner"

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from resource import RLIMIT_NOFILE, getrlimit
from time import perf_counter

import numpy as np

from hapla import sharing_cy as cy
from hapla.formats import readWindows
from hapla.runtime import blasThreads, printTiming


### Join chromosome runs across input files
def chromosomes(paths, data, levels, meta=None):
    parts, seen, off = [], set(), 0
    chrom, rows, zs, live = None, [], [], []
    for n, (path, (Z, _, _)) in enumerate(zip(paths, data)):
        win = readWindows(path) if meta is None else meta[n]
        info = levels[off : off + len(Z)] > 1
        off += len(Z)
        beg = 0
        for end in range(1, len(win) + 1):
            if end < len(win) and win[end][0] == win[beg][0]:
                continue
            cur = win[beg][0]
            if cur != chrom:
                if chrom is not None:
                    parts.append((chrom, rows, zs, np.concatenate(live)))
                if cur in seen:
                    raise ValueError("Sharing chromosomes must be contiguous in input order")
                seen.add(cur)
                chrom, rows, zs, live = cur, [], [], []
            rows.extend(win[beg:end])
            zs.append(Z[beg:end])
            live.append(info[beg:end])
            beg = end
    parts.append((chrom, rows, zs, np.concatenate(live)))
    return parts


### Bound genomic cells at gaps and constant windows
def geometry(rows, info, gap, gmap=None):
    bp = np.array([(r[1], r[2]) for r in rows], dtype=np.float64)
    if not np.isfinite(bp).all():
        raise ValueError("Sharing window coordinates must be finite")
    if np.any(bp[1:, 0] <= bp[:-1, 1]):
        raise ValueError("Sharing requires ordered, nonoverlapping windows")
    cut = np.r_[True, (bp[1:, 0] - bp[:-1, 1] > gap) | ~info[:-1] | ~info[1:]]
    if gmap is None:
        g = bp / 1e6
        x = g.mean(axis=1)
    else:
        from hapla.maps import coordinates

        pos = coordinates(rows, gmap)
        g, x = pos[:, [0, 2]], pos[:, 1].copy()
    mid = 0.5 * (x[:-1] + x[1:])
    left, right = g[:, 0].copy(), g[:, 1].copy()
    left[1:] = np.where(cut[1:], left[1:], mid)
    right[:-1] = np.where(cut[1:], right[:-1], mid)
    x = np.where((x <= left) | (x >= right), 0.5 * (left + right), x)
    return x, left, right, cut.astype(np.uint8)


### Map scratch arrays, including empty buffers
def cache(path, dtype, shape):
    if not np.prod(shape, dtype=np.int64):
        Path(path).touch()
        return np.empty(shape, dtype=dtype)
    return np.memmap(path, mode="w+", dtype=dtype, shape=shape)


### Cache sparse chromosome profiles
def paint(path, count, x, left, right, bins=1):
    N = len(count) // 2
    ptr = np.r_[0, np.cumsum(count, dtype=np.int64)]
    rows, cov = np.zeros(N + 1, np.int64), np.empty(N)
    sums, seen, hit = np.empty(N), np.full(N, -1, np.int64), np.empty(N, np.int64)
    chunk = (N + bins - 1) // bins
    edge = np.minimum(np.arange(bins + 1) * chunk, N)
    n = int(np.diff(ptr[2 * edge]).max())

    # Use RAM for segment buffers up to 64 MiB and reuse batch work arrays
    seg = (
        np.empty((n, 3), np.uint32)
        if 12 * n <= 64 * 1024**2
        else cache(path / "segments", np.uint32, (n, 3))
    )
    row = np.empty(129, np.int64)
    raw_buf = np.empty((min(1048576, n), 4), np.uint32)
    raw_u8 = raw_buf.view(np.uint8).reshape(-1)
    val_buf = np.empty(0, np.float64)
    col_buf = np.empty(0, np.uint32)
    out_buf = np.empty(0, np.float64)
    work_buf = np.empty((max(1, min(256, cy.maxThreads())), len(x)), np.float64)
    nt_c = min(cy.maxThreads(), 128, max(1, (32 * 1024**2) // (24 * max(N, 1))))
    c_scratch = (
        [
            np.empty((nt_c, N), np.float64),
            np.full((nt_c, N), -1, np.int64),
            np.empty((nt_c, N), np.int64),
            np.empty(0, np.uint32),
            np.empty(0, np.float64),
            np.empty(128, np.int64),
        ]
        if nt_c > 1
        else None
    )
    with (path / "columns").open("wb") as cols, (path / "values").open("wb") as vals:
        for slot in range(bins):
            first, last = slot * chunk, min((slot + 1) * chunk, N)
            if first >= last:
                break
            off = ptr[2 * first]
            size = ptr[2 * last] - off
            pth = path / ("matches" if bins == 1 else f"matches.{slot}")
            pos = ptr[:-1] - off
            with pth.open("rb") as src:
                for beg in range(0, size, 1048576):
                    m = int(min(1048576, size - beg))
                    view = memoryview(raw_u8)[: 16 * m]
                    got = 0
                    while got < 16 * m:
                        r = src.readinto(view[got:])
                        if not r:
                            break
                        got += r
                    cy.group(raw_buf[: got // 16], pos, seg)
            pth.unlink()
            for beg in range(first, last, 128):
                end = min(beg + 128, last)
                b, e = ptr[2 * beg] - off, ptr[2 * end] - off
                if b == e:
                    cov[beg:end] = 0
                    rows[beg + 1 : end + 1] = rows[beg]
                    continue
                sub = ptr[2 * beg : 2 * end + 1] - ptr[2 * beg]
                span = e - b
                if len(val_buf) < span:
                    val_buf = np.empty(span, np.float64)
                val = val_buf[:span]
                cov[beg:end] = cy.paint(seg[b:e], sub, x, left, right, val, work_buf)
                need = min(span, (end - beg) * N)
                if len(col_buf) < need:
                    col_buf = np.empty(need, np.uint32)
                    out_buf = np.empty(need, np.float64)
                rsub = row[: end - beg + 1]
                n = cy.compact(
                    seg[b:e],
                    sub,
                    val,
                    rsub,
                    col_buf[:need],
                    out_buf[:need],
                    sums,
                    seen,
                    hit,
                    beg,
                    c_scratch,
                )
                col_buf[:n].tofile(cols)
                out_buf[:n].tofile(vals)
                rows[beg + 1 : end + 1] = rows[beg] + rsub[1:]
    del seg, raw_buf, raw_u8, val_buf, col_buf, out_buf, work_buf, c_scratch
    (path / "segments").unlink(missing_ok=True)
    n = int(rows[-1])
    if n == 0:
        return None, cov
    col = np.memmap(path / "columns", mode="r", dtype=np.uint32, shape=(n,))
    val = np.memmap(path / "values", mode="r", dtype=np.float64, shape=(n,))
    return (rows, col, val), cov


### Combine chromosomes and cache normalized profiles in bounded batches
def profiles(data, cov, path, *, root=False, transpose=True):
    path.mkdir()
    N = len(cov)
    chunk = max(1, min(128, 1048576 // N))
    n = min(chunk * N, sum(len(d[1]) for d in data))
    row, rows = np.empty(chunk + 1, np.int64), np.zeros(N + 1, np.int64)
    col, val = np.empty(n, np.uint32), np.empty(n)
    sums, hit = np.zeros(N), np.empty(N, np.uint32)
    nt_m = min(cy.maxThreads(), chunk, max(1, (32 * 1024**2) // (12 * max(N, 1))))
    m_scratch = (
        [
            np.zeros((nt_m, N), np.float64),
            np.empty((nt_m, N), np.uint32),
            np.empty(0, np.uint32),
            np.empty(0, np.float64),
            np.empty(chunk, np.int64),
        ]
        if len(data) > 1 and nt_m > 1 and chunk >= 4
        else None
    )
    with (path / "columns").open("wb") as cols, (path / "values").open("wb") as vals:
        for beg in range(0, N, chunk):
            end = min(beg + chunk, N)
            n = cy.combine(
                data, cov, beg, row[: end - beg + 1], col, val, sums, hit, root, m_scratch
            )
            col[:n].tofile(cols)
            val[:n].tofile(vals)
            rows[beg + 1 : end + 1] = rows[beg] + row[1 : end - beg + 1]
    del m_scratch
    n = int(rows[-1])
    col = np.memmap(path / "columns", mode="r", dtype=np.uint32, shape=(n,))
    val = np.memmap(path / "values", mode="r", dtype=np.float64, shape=(n,))
    if not transpose:
        return ((rows, col, val),)
    back = np.empty_like(rows)
    idx = cache(path / "transpose-columns", np.uint32, (n,))
    out = cache(path / "transpose-values", np.float64, (n,))
    cy.transpose(rows, col, val, back, idx, out)
    return ((rows, col, val), (back, idx, out))


### Match chromosomes in parallel, then paint bounded batches
def build(
    paths,
    data,
    levels,
    ids,
    tmp,
    matches=32,
    gap=1000000,
    threads=1,
    seed=42,
    *,
    root=False,
    transpose=True,
    gmap=None,
    meta=None,
):
    if matches < 1 or gap < 1:
        raise ValueError("Sharing match count and gap must be positive")
    H = 2 * len(ids)
    if H < 4:
        raise ValueError("Sharing requires at least two samples")
    bins = min(32, (len(ids) + 127) // 128)
    order = sorted(range(len(ids)), key=lambda i: sha256(f"{seed}:{ids[i]}".encode()).digest())
    inv = np.array([(2 * i + h) for i in order for h in (0, 1)], dtype=np.int64)
    rank = np.empty(H, np.int64)
    rank[inv] = np.arange(H)
    jobs, span = [], 0.0
    tick = perf_counter()
    for n, (_, rows, parts, info) in enumerate(chromosomes(paths, data, levels, meta)):
        path = Path(tmp) / str(n)
        path.mkdir()
        x, left, right, cut = geometry(rows, info, gap, gmap)
        length = 2 * np.sum((right - left)[info])
        if length <= 0:
            continue
        Z = parts[0]
        if len(parts) > 1:
            Z = cache(path / "labels", np.uint8, (len(rows), H))
            off = 0
            for part in parts:
                Z[off : off + len(part)] = part
                off += len(part)
        info_u8 = info.astype(np.uint8)
        if not cy.variable(Z, info_u8):
            if len(parts) > 1:
                del Z
                (path / "labels").unlink(missing_ok=True)
            continue
        span += length
        jobs.append((path, Z, info_u8, cut, x, left, right))

    if span <= 0:
        raise ValueError("No usable haplotype sharing: no variable windows with positive length")

    limit = getrlimit(RLIMIT_NOFILE)[0]
    nt = min(threads, len(jobs))
    if limit > 0:
        nt = min(nt, max(1, (limit - 64) // bins))
    nt_chr = max(1, threads // nt)

    def match(job):
        path, Z, info, cut, *_ = job
        return cy.matches(
            Z, cut, info, rank, min(matches, H - 2), bytes(path / "matches"), bins, nt_chr
        )

    if nt == 1:
        runs = [match(job) for job in jobs]
    else:
        with ThreadPoolExecutor(max_workers=nt) as pool:
            runs = list(pool.map(match, jobs))
    info = dict(
        chromosomes=len(jobs),
        index_threads=nt,
        matches=sum(r[1] for r in runs),
        capped_matches=sum(r[2] for r in runs),
        index_seconds=perf_counter() - tick,
        distance_unit="Morgans" if gmap is not None else "Mb (physical distance proxy)",
        available_length=float(span),
    )
    printTiming("Matching complete.", info["index_seconds"])
    tick = perf_counter()
    data, cov = [], np.zeros(len(ids))
    chrom_paths = []
    for job, (count, total, _) in zip(jobs, runs):
        path, _, _, _, x, left, right = job
        (path / "labels").unlink(missing_ok=True)
        if not total:
            continue
        cur, v = paint(path, count, x, left, right, bins)
        if cur is not None:
            data.append(cur)
            chrom_paths.append(path)
        cov += v
    jobs.clear()
    if not np.all(cov > 0):
        absent = np.asarray(ids)[cov <= 0]
        raise ValueError(
            f"No usable haplotype sharing for {len(absent)} samples: "
            + ", ".join(map(str, absent[:5]))
        )
    data = profiles(data, cov, Path(tmp) / "profiles", root=root, transpose=transpose)
    for path in chrom_paths:
        (path / "columns").unlink(missing_ok=True)
        (path / "values").unlink(missing_ok=True)
    info.update(
        links=len(data[0][1]),
        cache_bytes=sum(a.nbytes for side in data for a in side),
        coverage_min=float(np.min(cov / span)),
        coverage_mean=float(np.mean(cov / span)),
        painting_seconds=perf_counter() - tick,
    )
    printTiming("Sharing profiles complete.", info["painting_seconds"])
    return data, cov, info


### Measure column means and total centered variation
def moments(data):
    mean, ss = cy.moments(*data[0])
    if not np.isfinite(ss) or ss <= 0:
        raise ValueError("Sharing requires positive variation in the centered profiles")
    return mean, ss


### Stream the full lower triangle using bounded BLAS tiles
def grm(path, data, mean, ss, tile=None, threads=1):
    from collections import deque

    N = len(data[0][0]) - 1
    auto_tile = tile is None
    if auto_tile:
        tile = max(1, min(128, 8 * 1024**2 // (8 * N)))
    tile = min(N, tile)
    scale = (N - 1) / ss
    neg = np.ascontiguousarray(0.0 - mean, dtype=np.float64)

    # Expand the centered matrix once when it fits comfortably in 128 MiB
    if 8 * N * N <= 128 * 1024**2:
        jobs = list(range(0, N, tile))
        X = np.empty((N, N), dtype=np.float64)
        cy.rows(*data[0], 0, mean, X, neg)
        nt = min(threads, len(jobs))

        def gram(beg):
            end = min(beg + tile, N)
            T = ((X[beg:end] @ X[:end].T) * scale).astype("<f4")
            n = cy.pack(T, beg)
            return T.reshape(-1)[:n]
    else:
        if auto_tile and threads > 1:
            tile = max(1, min(tile, 128 * 1024**2 // (20 * threads * N)))
        jobs = list(range(0, N, tile))
        nt = min(threads, len(jobs), max(1, 128 * 1024**2 // (20 * tile * N)))
        use_par = nt == 1

        def gram(beg):
            end = min(beg + tile, N)
            A = np.empty((end - beg, N))
            Y = np.empty((tile, N)) if beg > 0 else None
            T = np.empty((len(A), end), dtype="<f4")
            cy.rows(*data[0], beg, mean, A, neg, use_par)
            for b in range(0, beg, tile):
                cy.rows(*data[0], b, mean, Y, neg, use_par)
                T[:, b : b + tile] = (A @ Y.T) * scale
            T[:, beg:end] = (A @ A.T) * scale
            n = cy.pack(T, beg)
            return T.reshape(-1)[:n]

    if nt > 1:
        blasThreads(1)
    with (
        ThreadPoolExecutor(max_workers=nt, initializer=blasThreads, initargs=(1,))
        if nt > 1
        else nullcontext() as pool,
        Path(path).open("wb") as dst,
    ):
        if pool is None:
            for beg in jobs:
                gram(beg).tofile(dst)
        else:
            pending = deque()
            it = iter(jobs)
            for _ in range(min(nt, len(jobs))):
                pending.append(pool.submit(gram, next(it)))
            while pending:
                T = pending.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(gram, nxt))
                T.tofile(dst)
                del T


### Apply centered sharing or its transpose
def product(data, Q, transpose=False):
    Q = np.ascontiguousarray(Q, dtype=np.float64)
    if Q.ndim != 2 or len(Q) != len(data[0][0]) - 1:
        raise ValueError("Sharing sketch dimensions differ from the sample count")
    if transpose:
        Q = Q - Q.mean(axis=0)
    out = np.zeros_like(Q)
    cy.product(*data[int(transpose)], Q, out)
    if not transpose:
        out -= out.mean(axis=0)
    return out


### Fit randomized SVD and optionally retain scores from the same subspace
def pca(data, K, power, seed, strict=True, extra=0):
    N = len(data[0][0]) - 1
    if not 1 <= K < N:
        raise ValueError("Sharing components must be between one and samples minus one")
    L = min(max(K + 10, 20), N - 1)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(product(data, rng.standard_normal((N, L))), mode="reduced")
    shift = 0.0
    for _ in range(power):
        A = product(data, Q, True)
        H = product(data, A)
        H -= shift * Q
        Q, R = np.linalg.qr(H, mode="reduced")
        del H
        low = np.linalg.svd(R, compute_uv=False)[-1]
        if low > shift:
            shift = 0.5 * (low + shift)
    A = product(data, Q, True)
    _, S, R = np.linalg.svd(A, full_matrices=False)
    rank = int(np.count_nonzero(S > np.finfo(float).eps * N * S[0]))
    if strict and K > rank:
        raise ValueError(f"Requested {K} sharing PCs but the profiles support only {rank}")
    K = min(K, rank)
    V = Q @ R[:K].T
    V *= np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(K)])
    if extra:
        r = min(extra, rank)
        X = Q @ R[:r].T
        X *= np.sign(X[np.argmax(np.abs(X), axis=0), np.arange(r)])
        return V, S[:K], X * S[:r]
    return V, S[:K]
