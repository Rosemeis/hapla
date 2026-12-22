"""Residual correlations from SIMD Gram accumulation and low-rank projections."""

__author__ = "Thomas Bøggild"

from contextlib import ExitStack
from time import perf_counter

from hapla.runtime import (
    blasThreads,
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
        qr = cy.mgsQR(Q, True)
        if qr is not None:
            Q_qr, R_qr, full_rank = qr
            if full_rank:
                return Q_qr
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
    Q_arr = np.ascontiguousarray(Q, dtype=np.float64)
    K_Q = Q_arr.shape[1]
    U = basis(Q_arr)
    r_full = U.shape[1]
    V, full = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)

    has_missing = any(obs is not None for _, _, obs in data)

    if not has_missing:
        if r_full == N or r_full == 0:
            if r_full == 0:
                touched = False
                for Z, c, _ in data:
                    if len(Z) and c[len(Z)]:
                        cy.gramAccum(Z, c, C, mirror=False)
                        touched = True
                if touched:
                    cy.mirrorUpper(C)
            if return_scale:
                s_scale = float(np.max(np.diag(C))) if N else 0.0
                return C, E, (s_scale, 0.0)
            return C, E
        touched = False
        for Z, c, _ in data:
            W = len(Z)
            if W == 0 or c[W] == 0:
                continue
            cy.gramAccum(Z, c, C, mirror=False)
            touched = True
            win_idx = np.flatnonzero(np.diff(c) > 0).astype(np.int64, copy=False)
            if len(win_idx):
                cy.evalWindows(Z, c, win_idx, U, full)
        if touched:
            cy.mirrorUpper(C)

        # Complete-data exact projection: C = (I - U U') S (I - U U')
        s_scale = float(np.max(np.diag(C))) if N else 0.0
        B_full = cy.symMatMul(C, U)
        L_full = np.ascontiguousarray(0.5 * U @ (U.T @ B_full) - B_full)
        cy.addSymRank2k(C, L_full, U)
        if np.any(full):
            V[:] += full
            A_e = full[:, None] * U
            L_e = np.ascontiguousarray(0.5 * U @ (U.T @ A_e) - A_e)
            cy.addSymRank2k(E, L_e, U)
    else:
        cap = max(chunk, K_Q, r_full)
        buf_LC = np.empty((N, cap), dtype=np.float64)
        buf_RC = np.empty((N, cap), dtype=np.float64)
        buf_LE = np.empty((N, cap), dtype=np.float64)
        buf_RE = np.empty((N, cap), dtype=np.float64)
        col_C, col_E = 0, 0

        def flushC():
            nonlocal col_C
            if col_C:
                cy.addSymRank2k(C, buf_LC, buf_RC, col_C)
                col_C = 0

        def flushE():
            nonlocal col_E
            if col_E:
                cy.addSymRank2k(E, buf_LE, buf_RE, col_E)
                col_E = 0

        # E_L = L Ub' + Ub L'
        def queueEL(Ub, L):
            nonlocal col_E
            r = Ub.shape[1]
            if col_E + r > cap:
                flushE()
            if r > cap:
                cy.addSymRank2k(E, np.ascontiguousarray(L), np.ascontiguousarray(Ub))
            else:
                buf_LE[:, col_E : col_E + r] = L
                buf_RE[:, col_E : col_E + r] = Ub
                col_E += r
                if col_E >= chunk:
                    flushE()

        # E = diag(v) - H diag(v) - diag(v) H + H diag(v) H, H = U U'
        def queueE(Ub, v):
            if not np.any(v):
                return
            V[:] += v
            A = v[:, None] * Ub
            queueEL(Ub, 0.5 * Ub @ (Ub.T @ A) - A)

        # C_pattern = S_pattern + L U' + U L', L = 0.5 U (A'A/K) - X'A/K
        def queueC(Ub, L):
            nonlocal col_C
            r = Ub.shape[1]
            if col_C + r > cap:
                flushC()
            if r > cap:
                cy.addSymRank2k(C, np.ascontiguousarray(L), np.ascontiguousarray(Ub))
            else:
                buf_LC[:, col_C : col_C + r] = L
                buf_RC[:, col_C : col_C + r] = Ub
                col_C += r
                if col_C >= chunk:
                    flushC()

        # Extract and group missingness patterns across all inputs in parallel
        active_flags = []
        complete_per_file = []
        hash_buckets = {}
        patterns = []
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
                w_comp = np.flatnonzero(mask).astype(np.int64, copy=False)
                act[w_comp] = 1
                complete_per_file.append(w_comp)
            else:
                complete_per_file.append(None)
            if obs is not None:
                w_miss = np.flatnonzero((ks > 0) & (obs > 0) & (obs < 2 * N)).astype(
                    np.int64, copy=False
                )
                if len(w_miss):
                    hashes, offs, idx_all, h_all = cy.missingPatterns(Z, w_miss)
                    for m in range(len(w_miss)):
                        w_i = int(w_miss[m])
                        o0, o1 = int(offs[m]), int(offs[m + 1])
                        mi = idx_all[o0:o1]
                        mh = h_all[o0:o1]
                        hv = int(hashes[m])
                        cand = hash_buckets.get(hv)
                        matched = -1
                        if cand is not None:
                            for pid in cand:
                                pi, ph, _ = patterns[pid]
                                if (
                                    len(pi) == len(mi)
                                    and np.array_equal(pi, mi)
                                    and np.array_equal(ph, mh)
                                ):
                                    matched = pid
                                    break
                        if matched >= 0:
                            patterns[matched][2].append((f_idx, w_i))
                        else:
                            pid = len(patterns)
                            patterns.append((mi, mh, [(f_idx, w_i)]))
                            if cand is None:
                                hash_buckets[hv] = [pid]
                            else:
                                cand.append(pid)

        # Evaluate patterns: batch small/sporadic patterns in parallel C, large shared via evalWindows
        h_buf = np.empty(N, dtype=np.float64)
        D_buf = np.empty_like(Q_arr)
        part_v = np.zeros(N, dtype=np.float64)

        def evalSingle(m_idx, m_h, items):
            h_buf.fill(2.0)
            h_buf[m_idx] = m_h
            n_obs = N - int(np.count_nonzero(m_h == 0))
            np.multiply(h_buf[:, None], Q_arr, out=D_buf)
            u = basis(D_buf)
            r_u = u.shape[1]
            if r_u == n_obs:
                return
            for f_idx, w_i in items:
                active_flags[f_idx][w_i] = 1
            if r_u == 0:
                return
            part_v.fill(0.0)
            B_part = np.zeros((N, r_u), dtype=np.float64)
            ATA_part = np.zeros((r_u, r_u), dtype=np.float64)
            pos, n_items = 0, len(items)
            while pos < n_items:
                f_cur = items[pos][0]
                end = pos + 1
                while end < n_items and items[end][0] == f_cur:
                    end += 1
                Z_f, c_f, _ = data[f_cur]
                w_arr = np.fromiter(
                    (items[p][1] for p in range(pos, end)), dtype=np.int64, count=end - pos
                )
                cy.evalWindows(Z_f, c_f, w_arr, u, part_v, h_buf, B_part, ATA_part)
                pos = end
            queueE(u, part_v)
            queueC(u, 0.5 * u @ ATA_part - B_part)

        def packPatterns(batch_ids):
            n_b = len(batch_ids)
            m_off = np.empty(n_b + 1, dtype=np.int64)
            w_off = np.empty(n_b + 1, dtype=np.int64)
            m_off[0] = 0
            w_off[0] = 0
            for j, pid in enumerate(batch_ids):
                mi, _, items = patterns[pid]
                m_off[j + 1] = m_off[j] + len(mi)
                w_off[j + 1] = w_off[j] + len(items)
            tot_m, tot_w = int(m_off[n_b]), int(w_off[n_b])
            m_idx_b = np.empty(tot_m, dtype=np.uint32)
            m_h_b = np.empty(tot_m, dtype=np.uint8)
            pat_f = np.empty(tot_w, dtype=np.int32)
            pat_w = np.empty(tot_w, dtype=np.int64)
            for j, pid in enumerate(batch_ids):
                mi, mh, items = patterns[pid]
                o0, o1 = int(m_off[j]), int(m_off[j + 1])
                m_idx_b[o0:o1] = mi
                m_h_b[o0:o1] = mh
                wo = int(w_off[j])
                for t, (fi, wi) in enumerate(items):
                    pat_f[wo + t] = fi
                    pat_w[wo + t] = wi
            return m_off, m_idx_b, m_h_b, w_off, pat_f, pat_w

        sparse_ids = []
        small_ids = []
        large_ids = []
        for pid, (mi, _, items) in enumerate(patterns):
            if r_full > 0 and 0 < len(mi) < N // 4 and len(items) < 16:
                sparse_ids.append(pid)
            elif K_Q > 0 and N > K_Q and len(items) < 8:
                small_ids.append(pid)
            else:
                large_ids.append(pid)

        sparse_touched = False
        L_C_glob = W_C_glob = L_E_glob = W_E_glob = None
        if len(sparse_ids) >= 2:
            L_C_glob = np.zeros((N, r_full), dtype=np.float64)
            W_C_glob = np.zeros((r_full, r_full), dtype=np.float64)
            L_E_glob = np.zeros((N, r_full), dtype=np.float64)
            W_E_glob = np.zeros((r_full, r_full), dtype=np.float64)
            m_off, m_idx_b, m_h_b, w_off, pat_f, pat_w = packPatterns(sparse_ids)
            st = cy.evalSparsePatterns(
                data,
                U,
                m_off,
                m_idx_b,
                m_h_b,
                w_off,
                pat_f,
                pat_w,
                C,
                E,
                L_C_glob,
                W_C_glob,
                L_E_glob,
                W_E_glob,
                V,
            )
            for j, pid in enumerate(sparse_ids):
                s_j = int(st[j])
                if s_j == 1:
                    sparse_touched = True
                    for f_idx, w_i in patterns[pid][2]:
                        active_flags[f_idx][w_i] = 1
                elif s_j == 0:
                    large_ids.append(pid)
        elif sparse_ids:
            pid = sparse_ids[0]
            if K_Q > 0 and N > K_Q and len(patterns[pid][2]) < 8:
                small_ids.append(pid)
            else:
                large_ids.append(pid)

        if len(small_ids) >= 2:
            Q_T = np.ascontiguousarray(Q_arr.T)
            max_pat = max(1, min(cap // K_Q, (32 * 1024**2) // max(1, 8 * N)))
            fallback_ids = []
            for b0 in range(0, len(small_ids), max_pat):
                batch_ids = small_ids[b0 : b0 + max_pat]
                m_off, m_idx_b, m_h_b, w_off, pat_f, pat_w = packPatterns(batch_ids)
                flushC()
                flushE()
                st, c_cols, e_cols = cy.evalPatterns(
                    data,
                    Q_T,
                    m_off,
                    m_idx_b,
                    m_h_b,
                    w_off,
                    pat_f,
                    pat_w,
                    buf_LC,
                    buf_RC,
                    buf_LE,
                    buf_RE,
                    V,
                )
                if c_cols:
                    cy.addSymRank2k(C, buf_LC, buf_RC, c_cols)
                if e_cols:
                    cy.addSymRank2k(E, buf_LE, buf_RE, e_cols)
                for j, pid in enumerate(batch_ids):
                    s_j = int(st[j])
                    if s_j == 1:
                        for f_idx, w_i in patterns[pid][2]:
                            active_flags[f_idx][w_i] = 1
                    elif s_j == 0:
                        fallback_ids.append(pid)
            for pid in fallback_ids:
                evalSingle(*patterns[pid])
        else:
            large_ids = small_ids + large_ids

        for pid in large_ids:
            evalSingle(*patterns[pid])

        # Evaluate complete windows (if any) using sparse backprojection
        any_comp = any(w is not None and len(w) > 0 for w in complete_per_file)
        if any_comp and r_full > 0:
            B_full = np.zeros((N, r_full), dtype=np.float64)
            ATA_full = np.zeros((r_full, r_full), dtype=np.float64)
            for (Z, c, _), w_comp in zip(data, complete_per_file):
                if w_comp is not None and len(w_comp):
                    cy.evalWindows(Z, c, w_comp, U, full, None, B_full, ATA_full)
            if sparse_touched:
                L_C_glob -= B_full
                W_C_glob += ATA_full
                if np.any(full):
                    V[:] += full
                    A_e = full[:, None] * U
                    L_E_glob -= A_e
                    W_E_glob += U.T @ A_e
            else:
                queueE(U, full)
                queueC(U, 0.5 * U @ ATA_full - B_full)

        if sparse_touched:
            queueC(U, L_C_glob + 0.5 * U @ W_C_glob)
            queueEL(U, L_E_glob + 0.5 * U @ W_E_glob)

        flushC()
        flushE()
        if sparse_touched:
            cy.mirrorUpper(E)

        # Accumulate exact sparse Gram sum across all active windows (complete + missing)
        diag_before = np.diag(C).copy() if N else None
        touched = False
        for (Z, c, obs), act in zip(data, active_flags):
            if np.any(act):
                cy.gramAccum(Z, c, C, act, obs, mirror=False)
                touched = True
        if touched or sparse_touched:
            cy.mirrorUpper(C)
        s_scale = float(np.max(np.diag(C) - diag_before)) if N else 0.0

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
    configureThreads(args.threads, blas=1)

    from hapla import eval_cy as cy
    from hapla.formats import checkQIds, readMetadata, readQ, sampleIndices
    from hapla.struct import readData

    blasThreads(1)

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
    miss_total = sum(int((2 * len(ids) - o).sum()) for _, _, o in data if o is not None)
    stats = dict(
        samples=len(ids),
        windows=len(k),
        ancestries=Q.shape[1],
        missing_assignments=miss_total,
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
