"""Population structure from matching haplotype cluster sequences."""

__author__ = "Jonas Meisner"

from hashlib import sha256
from pathlib import Path
from resource import RLIMIT_NOFILE, getrlimit
from time import perf_counter

import numpy as np

from hapla import sharing_cy as cy
from hapla.formats import readWindows
from hapla.runtime import printTiming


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
def paint(path, count, x, left, right, bins=1, threads=0):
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
    batch = 1 << 20
    raw = np.empty((min(batch, n), 4), np.uint32)
    val_buf = np.empty(0, np.float64)
    col_buf = np.empty(0, np.uint32)
    out_buf = np.empty(0, np.float64)
    W_x = len(x)
    nt_cap = cy.maxThreads() if threads <= 0 else min(threads, cy.maxThreads())
    work_buf = np.empty(
        (max(1, min(256, nt_cap)), W_x + 3 * (W_x // 16) + 3 * (W_x // 128)), np.float64
    )
    if N > 65536:
        nt_c = min(nt_cap, 128)
        c_scratch = (
            [
                np.empty((nt_c, 0), np.float64),
                np.empty((0, 0), np.uint32),
                np.empty(0, np.uint32),
                np.empty(0, np.float64),
                np.empty(128, np.int64),
            ]
            if nt_c > 1
            else None
        )
    else:
        nt_c = min(nt_cap, 128, max(1, (32 * 1024**2) // (12 * max(N, 1))))
        c_scratch = (
            [
                np.zeros((nt_c, N), np.float64),
                np.empty((nt_c, N), np.uint32),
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
                for beg in range(0, size, batch):
                    block = raw[: size - beg]
                    if src.readinto(block) != block.nbytes:
                        raise OSError(f"Incomplete sharing matches in {pth}")
                    cy.group(block, pos, seg)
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
                cov[beg:end] = cy.paint(seg[b:e], sub, x, left, right, val, work_buf, threads)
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
                    threads,
                )
                col_buf[:n].tofile(cols)
                out_buf[:n].tofile(vals)
                rows[beg + 1 : end + 1] = rows[beg] + rsub[1:]
    del seg
    (path / "segments").unlink(missing_ok=True)
    n = int(rows[-1])
    if n == 0:
        return None, cov
    col = np.memmap(path / "columns", mode="r", dtype=np.uint32, shape=(n,))
    val = np.memmap(path / "values", mode="r", dtype=np.float64, shape=(n,))
    return (rows, col, val), cov


### Combine chromosomes and cache normalized profiles in bounded batches
def profiles(data, cov, path, *, root=False, transpose=True, threads=0):
    path.mkdir()
    N = len(cov)
    total_nnz = sum(len(d[1]) for d in data)
    avg_nnz = max(1, total_nnz // max(N, 1))
    chunk = max(1, min(128, 1048576 // avg_nnz))
    n = max(
        (
            min(
                (min(beg + chunk, N) - beg) * N,
                sum(int(d[0][min(beg + chunk, N)] - d[0][beg]) for d in data),
            )
            for beg in range(0, N, chunk)
        ),
        default=0,
    )
    if n > 4 * 1048576 and chunk > 1:
        chunk = max(1, min(128, 1048576 // max(N, 1)))
        n = min(chunk * N, total_nnz)
    row, rows = np.empty(chunk + 1, np.int64), np.zeros(N + 1, np.int64)
    col, val = np.empty(n, np.uint32), np.empty(n)
    sums, hit = np.zeros(N), np.empty(N, np.uint32)
    nt_cap = cy.maxThreads() if threads <= 0 else min(threads, cy.maxThreads())
    if N > 65536:
        nt_m = min(nt_cap, chunk)
        m_scratch = (
            [
                np.empty((nt_m, 0), np.float64),
                np.empty((0, 0), np.uint32),
                np.empty(0, np.uint32),
                np.empty(0, np.float64),
                np.empty(chunk, np.int64),
            ]
            if len(data) > 1 and nt_m > 1 and chunk >= 4
            else None
        )
    else:
        nt_m = min(nt_cap, chunk, max(1, (32 * 1024**2) // (12 * max(N, 1))))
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
                data, cov, beg, row[: end - beg + 1], col, val, sums, hit, root, m_scratch, threads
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
    cy.transpose(rows, col, val, back, idx, out, threads)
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
    cap = min(matches, H - 2)
    W = max(len(Z) for _, Z, *_ in jobs)
    if nt == 1 or (threads >= 2 * nt and H >= 256 and W >= 256):
        nt = min(threads, W + 1)
        runs = [
            cy.matches(Z, cut, info, rank, cap, bytes(path / "matches"), bins, nt)
            for path, Z, info, cut, *_ in jobs
        ]
    else:
        order_j = sorted(range(len(jobs)), key=lambda idx: len(jobs[idx][1]), reverse=True)
        specs = [
            (jobs[idx][1], jobs[idx][3], jobs[idx][2], bytes(jobs[idx][0] / "matches"))
            for idx in order_j
        ]
        ordered = cy.matchesBatch(specs, rank, cap, bins, nt)
        runs = [None] * len(jobs)
        for pos_j, idx in enumerate(order_j):
            runs[idx] = ordered[pos_j]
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
        cur, v = paint(path, count, x, left, right, bins, threads=threads)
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
    data = profiles(
        data, cov, Path(tmp) / "profiles", root=root, transpose=transpose, threads=threads
    )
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
    if len(data) == 2 and len(data[0][1]) >= 65536:
        mean, ss = cy.moments(*data[1], True)
    else:
        mean, ss = cy.moments(*data[0])
    if not np.isfinite(ss) or ss <= 0:
        raise ValueError("Sharing requires positive variation in the centered profiles")
    return mean, ss


### Stream the full lower triangle using sparse Gustavson or bounded OpenMP tiles
def grm(path, data, mean, ss, tile=None, threads=1):
    ptr, col, val = data[0]
    N = len(ptr) - 1
    scale = (N - 1) / ss
    nnz = len(col)
    c_val = float(np.dot(mean, mean))

    # Sparse-sparse lower triangle when Y is sparse and centering is well-conditioned
    if N > 0 and nnz <= 0.2 * N * N and ss >= 1e-5 * N * c_val:
        from tempfile import TemporaryDirectory

        r_vec = cy.rowDots(ptr, col, val, mean, threads)
        s_tile = min(N, max(1, min(256, 32 * 1024**2 // (4 * max(N, 1)))) if tile is None else tile)
        buf = np.empty(s_tile * N, dtype=np.float32)
        if len(data) == 2:
            tptr, tcol, tval = data[1]
            with Path(path).open("wb") as dst:
                for beg in range(0, N, s_tile):
                    end = min(beg + s_tile, N)
                    n = cy.sparseGramBlock(
                        ptr, col, val, tptr, tcol, tval, r_vec, c_val, scale, beg, end, buf, threads
                    )
                    buf[:n].astype("<f4", copy=False).tofile(dst)
        elif 12 * nnz <= 256 * 1024**2:
            tptr = np.empty(N + 1, dtype=np.int64)
            tcol = np.empty(nnz, dtype=np.uint32)
            tval = np.empty(nnz, dtype=np.float64)
            cy.transpose(ptr, col, val, tptr, tcol, tval, threads)
            with Path(path).open("wb") as dst:
                for beg in range(0, N, s_tile):
                    end = min(beg + s_tile, N)
                    n = cy.sparseGramBlock(
                        ptr, col, val, tptr, tcol, tval, r_vec, c_val, scale, beg, end, buf, threads
                    )
                    buf[:n].astype("<f4", copy=False).tofile(dst)
        else:
            with TemporaryDirectory(prefix="hapla-hsm-t-") as tdir:
                tp = Path(tdir)
                tptr = np.empty(N + 1, dtype=np.int64)
                tcol = cache(tp / "tc", np.uint32, (nnz,))
                tval = cache(tp / "tv", np.float64, (nnz,))
                try:
                    cy.transpose(ptr, col, val, tptr, tcol, tval, threads)
                    with Path(path).open("wb") as dst:
                        for beg in range(0, N, s_tile):
                            end = min(beg + s_tile, N)
                            n = cy.sparseGramBlock(
                                ptr,
                                col,
                                val,
                                tptr,
                                tcol,
                                tval,
                                r_vec,
                                c_val,
                                scale,
                                beg,
                                end,
                                buf,
                                threads,
                            )
                            buf[:n].astype("<f4", copy=False).tofile(dst)
                finally:
                    del tcol, tval
        return

    if tile is None:
        tile = max(1, min(256, 64 * 1024**2 // (8 * max(N, 1))))
    tile = min(N, tile)
    ld_row = N + (8 if N >= 512 and N % 512 == 0 else 0)
    neg = np.ascontiguousarray(0.0 - mean, dtype=np.float64)
    use_par = threads > 1
    buf = np.empty(tile * N, dtype=np.float32)

    # Expand the centered matrix once when it fits comfortably in 128 MiB
    if 8 * N * ld_row <= 128 * 1024**2:
        X = np.empty((N, ld_row), dtype=np.float64)
        cy.rows(ptr, col, val, 0, mean, X, neg, use_par, threads)
        with Path(path).open("wb") as dst:
            for beg in range(0, N, tile):
                end = min(beg + tile, N)
                cur = buf[: (end - beg) * end].reshape(end - beg, end)
                cy.gramBlock(X[beg:end], X[:end], cur, scale, 0, beg, threads, N)
                n = cy.pack(cur, beg)
                cur.reshape(-1)[:n].astype("<f4", copy=False).tofile(dst)
    else:
        A = np.empty((tile, ld_row), dtype=np.float64)
        Y = np.empty((tile, ld_row), dtype=np.float64) if tile < N else None
        with Path(path).open("wb") as dst:
            for beg in range(0, N, tile):
                end = min(beg + tile, N)
                m = end - beg
                Ai = A[:m]
                cur = buf[: m * end].reshape(m, end)
                cy.rows(ptr, col, val, beg, mean, Ai, neg, use_par, threads)
                for b in range(0, beg, tile):
                    cy.rows(ptr, col, val, b, mean, Y, neg, use_par, threads)
                    cy.gramBlock(Ai, Y, cur, scale, b, -1, threads, N)
                cy.gramBlock(Ai, Ai, cur, scale, beg, beg, threads, N)
                n = cy.pack(cur, beg)
                cur.reshape(-1)[:n].astype("<f4", copy=False).tofile(dst)


### Apply centered sharing or its transpose
def product(data, Q, transpose=False):
    Q = np.ascontiguousarray(Q, dtype=np.float64)
    if Q.ndim != 2 or len(Q) != len(data[0][0]) - 1:
        raise ValueError("Sharing sketch dimensions differ from the sample count")
    if transpose:
        Q = Q - Q.mean(axis=0)
    out = np.empty_like(Q)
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
    R_qr = np.linalg.qr(A, mode="r")
    _, S, R = np.linalg.svd(R_qr, full_matrices=False)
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
