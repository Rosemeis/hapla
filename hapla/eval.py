"""Residual correlations from SIMD Gram accumulation and low-rank projections."""

__author__ = "Thomas Bøggild"

from contextlib import ExitStack
from time import perf_counter

from hapla.runtime import (
    commitOutputs,
    configureThreads,
    printDone,
    printHeader,
    printMissing,
    printTiming,
    stageOutputs,
    writeLog,
)


### Use the estimable Q subspace without squaring its condition number
def basis(Q):
    import numpy as np

    from hapla import eval_cy as cy

    Q = np.ascontiguousarray(Q, dtype=np.float64)
    Q_qr = None
    if Q.shape[0] > Q.shape[1] > 0:
        qr = cy.mgsQR(Q)
        if qr is not None:
            Q_qr, R_qr = qr
    U, S, _ = np.linalg.svd(Q if Q_qr is None else R_qr, full_matrices=False)
    if not len(S) or S[0] == 0.0:
        return np.empty((Q.shape[0], 0), dtype=np.float64)
    keep = S > np.finfo(float).eps * max(Q.shape) * S[0]
    if Q_qr is not None:
        return Q_qr if np.all(keep) else np.ascontiguousarray(Q_qr @ U[:, keep])
    return np.ascontiguousarray(U[:, keep])


### Accumulate empirical and expected covariance via sparse Gram + low-rank updates
def covariance(data, Q, chunk=1024, *, return_scale=False):
    import numpy as np

    from hapla import eval_cy as cy

    N = len(Q)
    chunk = max(255, min(chunk, 64 * 1024**2 // (24 * max(1, N))))
    C, E = np.zeros((N, N), dtype=np.float64), np.zeros((N, N), dtype=np.float64)
    tmp = None
    Q_arr = np.ascontiguousarray(Q, dtype=np.float64)
    U = basis(Q_arr)
    r_full = U.shape[1]
    V, full = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
    left_C, right_C, rows_C = [], [], 0
    left_E, right_E, rows_E = [], [], 0

    def getTmp():
        nonlocal tmp
        if tmp is None:
            tmp = np.empty((N, N), dtype=np.float64)
        return tmp

    def flushTarget(target, left, right):
        L_cat = np.concatenate(left)
        R_cat = np.concatenate(right)
        if L_cat.shape[0] <= 32:
            cy.addSymRank2k(target, np.ascontiguousarray(L_cat.T), np.ascontiguousarray(R_cat.T))
        else:
            buf = getTmp()
            np.matmul(L_cat.T, R_cat, out=buf)
            cy.addSymTranspose(target, buf)
        left.clear()
        right.clear()

    # E = diag(v) - H diag(v) - diag(v) H + H diag(v) H, H = U U'
    def queueE(Ub, v):
        nonlocal rows_E
        if not np.any(v):
            return
        V[:] += v
        A = v[:, None] * Ub
        left_E.append((0.5 * Ub @ (Ub.T @ A) - A).T)
        right_E.append(Ub.T)
        rows_E += Ub.shape[1]
        if rows_E >= chunk:
            flushTarget(E, left_E, right_E)
            rows_E = 0

    # C_pattern = S_pattern + L U' + U L', L = 0.5 U (A'A/K) - X'A/K
    def queueC(Ub, L):
        nonlocal rows_C
        left_C.append(L.T)
        right_C.append(Ub.T)
        rows_C += Ub.shape[1]
        if rows_C >= chunk:
            flushTarget(C, left_C, right_C)
            rows_C = 0

    # Evaluate a list of windows in bounded cluster batches so A fits in L2 cache
    def runWindowBatches(Z, c, win_indices, Ub, v_out, h_vec=None, B_acc=None, ATA_acc=None):
        beg = 0
        nw = len(win_indices)
        while beg < nw:
            acc_m = 0
            end = beg
            while end < nw:
                k_w = int(c[win_indices[end] + 1] - c[win_indices[end]])
                if end > beg and acc_m + k_w > 4096:
                    break
                acc_m += k_w
                end += 1
            sub = np.asarray(win_indices[beg:end], dtype=np.int64)
            cy.evalWindows(Z, c, sub, Ub, v_out, h_vec, B_acc, ATA_acc)
            beg = end

    has_missing = any(obs is not None for _, _, obs in data)

    if not has_missing:
        if r_full == N or r_full == 0:
            if r_full == 0:
                for Z, c, _ in data:
                    cy.gramAccum(Z, c, C)
            if return_scale:
                s_scale = float(np.max(np.diag(C))) if N else 0.0
                return C, E, (s_scale, 0.0)
            return C, E
        for Z, c, _ in data:
            W = len(Z)
            if W == 0 or c[W] == 0:
                continue
            cy.gramAccum(Z, c, C)
            win_idx = np.flatnonzero(np.diff(c) > 0).astype(np.int64)
            if len(win_idx):
                runWindowBatches(Z, c, win_idx, U, full)

        # Complete-data exact projection: C = (I - U U') S (I - U U')
        s_scale = float(np.max(np.diag(C))) if N else 0.0
        B_full = C @ U
        L_full = 0.5 * U @ (U.T @ B_full) - B_full
        queueC(U, L_full)
        queueE(U, full)
    else:
        # Group missing windows across all inputs by exact missingness signature
        active_flags = []
        complete_per_file = []
        miss_groups = {}
        miss_meta = {}
        for f_idx, (Z, c, obs) in enumerate(data):
            W = len(Z)
            act = np.zeros(W, dtype=np.uint8)
            active_flags.append(act)
            if W == 0 or c[W] == 0:
                complete_per_file.append(None)
                continue
            ks = np.diff(c)
            if r_full < N:
                mask = ks > 0 if obs is None else (ks > 0) & (obs == 2 * N)
                w_comp = np.flatnonzero(mask).astype(np.int64)
                act[w_comp] = 1
                complete_per_file.append(w_comp)
            else:
                complete_per_file.append(None)
            if obs is not None:
                w_miss = np.flatnonzero((ks > 0) & (obs > 0) & (obs < 2 * N))
                for w in w_miss:
                    w_i = int(w)
                    m_idx, m_h = cy.missingPattern(Z[w_i])
                    key = (m_idx.tobytes(), m_h.tobytes())
                    if key not in miss_groups:
                        miss_groups[key] = []
                        miss_meta[key] = (m_idx, m_h)
                    miss_groups[key].append((f_idx, w_i))

        # Evaluate each unique missingness pattern once
        h_buf = np.empty(N, dtype=np.float64)
        part_v = np.zeros(N, dtype=np.float64)
        for key, items in miss_groups.items():
            m_idx, m_h = miss_meta[key]
            h_buf.fill(2.0)
            h_buf[m_idx] = m_h
            n_obs = N - int(np.count_nonzero(m_h == 0))
            u = basis(h_buf[:, None] * Q_arr)
            r_u = u.shape[1]
            if r_u == n_obs:
                continue  # Zero residual degrees of freedom for this pattern
            for f_idx, w_i in items:
                active_flags[f_idx][w_i] = 1
            if r_u == 0:
                continue
            part_v.fill(0.0)
            B_part = np.zeros((N, r_u), dtype=np.float64)
            ATA_part = np.zeros((r_u, r_u), dtype=np.float64)

            # Group items by file index (already ordered by file index)
            pos = 0
            n_items = len(items)
            while pos < n_items:
                f_cur = items[pos][0]
                end = pos + 1
                while end < n_items and items[end][0] == f_cur:
                    end += 1
                Z_f, c_f, _ = data[f_cur]
                w_list = [items[p][1] for p in range(pos, end)]
                runWindowBatches(Z_f, c_f, w_list, u, part_v, h_buf, B_part, ATA_part)
                pos = end
            queueE(u, part_v)
            queueC(u, 0.5 * u @ ATA_part - B_part)

        # Evaluate complete windows (if any) using sparse backprojection
        any_comp = any(w is not None and len(w) > 0 for w in complete_per_file)
        if any_comp and r_full > 0:
            B_full = np.zeros((N, r_full), dtype=np.float64)
            ATA_full = np.zeros((r_full, r_full), dtype=np.float64)
            for (Z, c, _), w_comp in zip(data, complete_per_file):
                if w_comp is not None and len(w_comp):
                    runWindowBatches(Z, c, w_comp, U, full, None, B_full, ATA_full)
            queueE(U, full)
            queueC(U, 0.5 * U @ ATA_full - B_full)

        # Accumulate exact sparse Gram sum across all active windows (complete + missing)
        diag_before = np.diag(C).copy() if N else None
        for (Z, c, obs), act in zip(data, active_flags):
            if np.any(act):
                cy.gramAccum(Z, c, C, act, obs)
        s_scale = float(np.max(np.diag(C) - diag_before)) if N else 0.0

    if rows_C:
        flushTarget(C, left_C, right_C)
    if rows_E:
        flushTarget(E, left_E, right_E)
    v_scale = max(s_scale, float(np.max(V))) if N else 0.0
    E.flat[:: N + 1] += V
    if return_scale:
        return C, E, (s_scale, v_scale)
    return C, E


### Zero undefined correlation rows and discard roundoff at zero variance
def correlation(C, scale=0.0):
    import numpy as np

    from hapla import eval_cy as cy

    if not len(C):
        return C
    d = np.diag(C).copy()
    tol = np.finfo(float).eps * len(C) * max(0.0, float(d.max()), float(scale))
    d[d <= tol] = 0
    cy.correlation(C, np.sqrt(d))
    return C


### Read only kept samples in one parallel pass when --keep is specified
def readSubsetData(paths, k, sizes, N_full, idx):
    import numpy as np

    from hapla import eval_cy as cy
    from hapla.formats import mapLabels

    if np.any((k < 0) | (k > 255)):
        raise ValueError("Population structure requires 0..255 clusters per window")
    data, beg = [], 0
    N_sub = len(idx)
    for pfx, W in zip(paths, sizes):
        W = int(W)
        Z_src = mapLabels(pfx, W, N_full)
        c = np.r_[0, np.cumsum(k[beg : beg + W], dtype=np.int64)]
        Z, obs = cy.subsetLabels(Z_src, c, idx)
        data.append((Z, c, obs if np.any(obs != 2 * N_sub) else None))
        beg += W
    return data


### Validate sample order and publish all residual diagnostics together
def main(args):
    if (args.filelist is None) == (args.clusters is None):
        raise ValueError("Provide exactly one of --clusters or --filelist")
    if args.threads < 1 or args.qfile is None:
        raise ValueError("Provide --qfile and a positive number of threads")
    configureThreads(args.threads)

    from hapla import eval_cy as cy
    from hapla.formats import checkQIds, readMetadata, readQ, sampleIndices
    from hapla.struct import readData

    start = perf_counter()
    printHeader("eval", args)
    print("Reading clusters.", flush=True)
    paths, ids, k, sizes = readMetadata(args.clusters, args.filelist)
    if args.keep is not None:
        idx = sampleIndices(ids, args.keep, ordered=True)
        data = readSubsetData(paths, k, sizes, len(ids), idx)
        ids = ids[idx]
    else:
        data, _ = readData(paths, k, sizes, len(ids), freq=False)
    q_ids = checkQIds(args.qfile, ids)
    Q = readQ(args.qfile, len(ids), minimum=2, maximum=None)
    stats = dict(
        samples=len(ids),
        windows=len(k),
        ancestries=Q.shape[1],
        missing_assignments=sum(int((2 * len(ids) - o).sum()) for _, _, o in data if o is not None),
        read_seconds=perf_counter() - start,
    )
    print(
        f"Data size: {len(ids):,} samples, {len(k):,} windows, {Q.shape[1]:,} ancestries",
        flush=True,
    )
    printMissing(stats["missing_assignments"], 2 * len(ids) * len(k))
    print("\nComputing residual correlations.", flush=True)
    inputs = [args.filelist, args.qfile, q_ids, args.keep]
    inputs += [f"{p}{s}" for p in paths for s in (".bca", ".win", ".ids")]
    sfxs = (".bhat", ".chat", ".corres", ".ids", ".log")
    with ExitStack() as stack:
        out = stageOutputs(stack, args.out, sfxs, inputs, stale=())
        tick = perf_counter()
        C, E, (s_scale, v_scale) = covariance(data, Q, return_scale=True)
        correlation(C, s_scale)
        correlation(E, v_scale)
        for sfx, A, B in ((".bhat", C, None), (".chat", E, None), (".corres", C, E)):
            with out[sfx].open("wb") as dst:
                cy.writeMatrix(dst.fileno(), A, B)
        out[".ids"].write_text("".join(f"{s}\n" for s in ids), encoding="utf-8")
        stats["correlation_seconds"] = perf_counter() - tick
        printTiming("Residual correlations complete.", stats["correlation_seconds"])
        stats["elapsed_seconds"] = perf_counter() - start
        writeLog(out, "eval", args, stats)
        commitOutputs(args.out, out, stale=())
    printDone(args.out, out, stats["elapsed_seconds"])
    return stats
