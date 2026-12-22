"""Admixture updates and initialization from centered cluster labels."""

__author__ = "Jonas Meisner"

import numpy as np

from hapla import admix_cy


### Target 8 MiB of Q scratch, with at least one sample per partition
def emWorkspace(N, K, k):
    B = min(64, len(k))
    tile = min(N, max(1, 8 * 1024**2 // (8 * B * K)))
    return np.empty((B, int(k.max()) * K)), np.empty((B, tile, K))


### One EM update, sharing scratch across full, batch, and projection modes
def emStep(P, Q, Pn, Qn, ctx, rows=None, qo=None, scratch=None):
    Z, k, c, T, pt, qt, wo, y, *tail = ctx
    weights = tail[0] if tail else None
    dst = scratch if Pn is P and qt.shape[1] < len(Q) and scratch is not None else Pn
    if dst is not Pn and rows is not None:
        dst[:] = Pn
    admix_cy.em(Z, P, dst, Q, T, k, c, pt, qt, rows, wo, weights)
    if dst is not Pn:
        Pn[:] = dst
    if weights is None:
        admix_cy.accelQ(Q, Qn, T, len(Z) if rows is None else len(rows), qo)
    else:
        admix_cy.accelQWeight(Q, Qn, T, qo)
    if y is not None:
        admix_cy.superQ(Qn, y)


### Allocate reusable SQP scratch, pipelined P cache, and depth-3 float32 ZAL buffers
def sqpWorkspace(N, K, k, fixed=False, depth=3, f32_hess=True):
    if depth < 1 or depth > 3:
        raise ValueError("ZAL depth must be between 1 and 3")
    M = int(np.sum(k, dtype=np.uint64)) * K
    f32 = bool(f32_hess) and K >= 8
    return {
        "buf": admix_cy.sqpWorkspace(N, K, k, f32_hess=f32, fixed=fixed),
        "like": np.empty(len(k), dtype=np.float64),
        "p_next": None if fixed else np.empty(M, dtype=np.float64),
        "p_ready": False,
        "f32": f32,
        "up": None if fixed else np.empty((depth, M), dtype=np.float32),
        "vp": None if fixed else np.empty((depth, M), dtype=np.float32),
        "uq": np.empty((depth, N * K), dtype=np.float32),
        "vq": np.empty((depth, N * K), dtype=np.float32),
        "A": np.empty((depth, depth), dtype=np.float64),
        "b": np.empty(depth, dtype=np.float64),
        "depth": depth,
        "count": 0,
        "slot": 0,
    }


### Switch SQP Hessian workspace precision without holding both buffer sets at once
def sqpSetPrecision(ws, N, K, k, f32_hess=True):
    f32 = bool(f32_hess) and K >= 8
    if ws["f32"] == f32:
        return
    ws["buf"] = None
    ws["buf"] = admix_cy.sqpWorkspace(N, K, k, f32_hess=f32, fixed=ws["p_next"] is None)
    ws["f32"] = f32
    ws["p_ready"] = False


### Reset the ZAL secant ring buffer after a fallback or phase transition
def zalReset(ws):
    ws["count"] = 0
    ws["slot"] = 0


### One SQP update for P (given Q), optionally returning exact input log-likelihood
def sqpStepP(P, Q, Pn, ctx, ws, rows=None, score=False, norm=1.0):
    Z, k, c, _, _, _, wo, _, *tail = ctx
    weights = tail[0] if tail else None
    q_out, _, q_out_f, _, h_f, _, _, _, p_wd, p_wi, p_wu, _, _, _, _, *extra = ws["buf"]
    batch_d, batch_f, batch_i = extra[:3] if len(extra) >= 3 else (None, None, None)
    like = ws["like"] if score else None
    ll = admix_cy.sqpP(
        Z,
        P,
        Pn,
        Q,
        k,
        c,
        q_out,
        p_wd,
        p_wi,
        p_wu,
        like,
        rows,
        wo,
        weights,
        norm,
        q_out_f,
        h_f,
        batch_d,
        batch_f,
        batch_i,
    )
    return ll if score else None


### One SQP update for Q (given P), optionally returning exact input log-likelihood
def sqpStepQ(P, Q, Qn, ctx, ws, rows=None, score=False, norm=1.0):
    Z, k, c, _, _, _, wo, y, *tail = ctx
    weights = tail[0] if tail else None
    _, p_out, _, p_out_f, _, hq_blk, gq, hq, _, _, _, q_wd, q_wi, q_wu, s_ll, *extra = ws["buf"]
    slab_mem, p_scale = (extra[3], extra[4]) if len(extra) >= 5 else (None, None)
    ll = admix_cy.sqpQ(
        Z,
        P,
        Q,
        Qn,
        k,
        c,
        p_out,
        gq,
        hq,
        q_wd,
        q_wi,
        q_wu,
        s_ll,
        rows,
        wo,
        y,
        weights,
        score,
        norm if score else 0.0,
        p_out_f,
        hq_blk,
        slab_mem,
        p_scale,
    )
    return ll if score else None


### One block-relaxation SQP update for P (given Q) then Q (given updated P)
def sqpStep(P, Q, Pn, Qn, ctx, ws, rows=None, score=False, norm=1.0):
    if Pn is not None:
        ll = sqpStepP(P, Q, Pn, ctx, ws, rows=rows, score=score, norm=norm)
        sqpStepQ(Pn, Q, Qn, ctx, ws, rows=rows)
        return ll
    return sqpStepQ(P, Q, Qn, ctx, ws, rows=rows, score=score, norm=norm)


### Solve the tiny ZAL secant linear system A c = b with bounded coefficients
def _zalSolve(A, b, n):
    As = A[:n, :n].copy()
    bs = b[:n]
    scale = max(float(np.trace(As)) / n, 1e-18)
    for i in range(n):
        As[i, i] += 1e-12 * scale
    try:
        coeff = np.linalg.solve(As, bs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(coeff)) or float(np.max(np.abs(coeff))) > 100.0:
        return None
    return np.ascontiguousarray(coeff, dtype=np.float64)


### Two SQP maps followed by depth-3 damped ZAL acceleration with pipelined P scoring
def sqpQuasi(
    P, Q, P1, P2, Pz, Q1, Q2, Qz, ctx, ws, ll_cur, norm, qo=None, tol=0.0, damp=2, damp_factor=0.5
):
    Z, k, c, _, _, _, wo, y, *tail = ctx
    weights = tail[0] if tail else None
    K = Q.shape[1]
    fixed = P1 is None
    like = ws["like"]
    p_next = ws["p_next"]

    def score(p, q):
        return admix_cy.likelihood(Z, p, q, c, like, wo, weights, norm)

    def commit(p, q, ready=False):
        if not fixed:
            admix_cy.copyF64(P, p)
            ws["p_ready"] = ready
        admix_cy.copyF64(Q.ravel(), q.ravel())

    # First SQP map: reuse pipelined P1 = sqpP(P, Q) directly without copying
    if not fixed and ws["p_ready"]:
        p1 = p_next
        ws["p_ready"] = False
        sqpStepQ(p1, Q, Q1, ctx, ws)
    else:
        p1 = P1
        sqpStep(P, Q, p1, Q1, ctx, ws)

    # Second SQP map: (P2, Q2) = F(p1, Q1), returning ll1 = log L(p1, Q1) for free
    ll1 = sqpStep(P if fixed else p1, Q1, P2, Q2, ctx, ws, score=True, norm=norm)

    # Update depth-3 ZAL ring buffer and form Gram matrix in fixed reduction order
    slot = ws["slot"]
    count = min(ws["count"] + 1, ws["depth"])
    admix_cy.zalInsert(P, p1, P2, Q, Q1, Q2, ws["up"], ws["vp"], ws["uq"], ws["vq"], slot)
    ws["count"] = count
    ws["slot"] = (slot + 1) % ws["depth"]
    admix_cy.zalGram(ws["up"], ws["vp"], ws["uq"], ws["vq"], count, slot, ws["A"], ws["b"])

    # Accept damped ZAL only if it improves on both the current state and F(x)
    # Screen candidates by likelihood before solving the coupled QPs
    thresh = ll1 if np.isfinite(ll1) and ll1 > ll_cur else ll_cur
    coeff = _zalSolve(ws["A"], ws["b"], count)
    if coeff is not None:
        q_obs = None if weights is not None else qo
        q_obs_w = qo if weights is not None else None
        scale = 1.0
        for _ in range(damp + 1):
            c_try = coeff if scale == 1.0 else np.ascontiguousarray(coeff * scale, dtype=np.float64)
            if not fixed:
                admix_cy.zalApplyP(p1, Pz, ws["vp"], c_try, k, c, K)
            admix_cy.zalApplyQ(Q1, Qz, ws["vq"], c_try, y, q_obs, q_obs_w)
            ll_z = score(P if fixed else Pz, Qz)
            if np.isfinite(ll_z) and ll_z > thresh:
                if ll_z - ll_cur <= tol:
                    ll2 = score(P if fixed else P2, Q2)
                    if np.isfinite(ll2) and ll2 > ll_z:
                        commit(P2, Q2, ready=False)
                        return ll2, False, False
                commit(Pz, Qz, ready=False)
                return ll_z, False, False
            scale *= damp_factor

    # Score the second SQP map via sqpP (non-speculative pipelining) and accept best base step
    if fixed:
        ll2 = score(P, Q2)
        p_pipe = None
    else:
        p_pipe = P1 if p1 is p_next else p_next
        ll2 = sqpStepP(P2, Q2, p_pipe, ctx, ws, score=True, norm=norm)
    if np.isfinite(ll2) and (not np.isfinite(ll1) or ll2 >= ll1):
        best_p, best_q, best_ll = P2, Q2, ll2
        best_ready = not fixed
    else:
        best_p, best_q, best_ll = p1, Q1, ll1
        best_ready = not fixed
    if np.isfinite(best_ll) and best_ll >= ll_cur:
        if best_q is Q1:
            zalReset(ws)
        commit(best_p, best_q, ready=best_ready)
        if not fixed:
            if best_q is Q1:
                admix_cy.copyF64(p_next, P2)
            elif p_pipe is not p_next:
                admix_cy.copyF64(p_next, p_pipe)
        return best_ll, False, False

    # Safeguard: reset ZAL and rescue from the current checkpoint with one EM step
    zalReset(ws)
    ws["p_ready"] = False
    emStep(P, Q, P1, Q1, ctx, qo=qo)
    ll_e = score(P if fixed else P1, Q1)
    if np.isfinite(ll_e) and ll_e >= ll_cur:
        commit(P1, Q1, ready=False)
        return ll_e, True, False
    return ll_cur, True, True


### Centered label products for SVD/ALS initialization, without dosage expansion
def centerSVD(Z, p_vec, c_vec, W, K, chunk, power, rng, obs=None, weights=None):
    from hapla import struct, struct_cy

    N, D, M = Z.shape[1] // 2, K - 1, int(c_vec[W])
    L = min(max(D + 10, 20), N - 1, M)
    if D > L:
        raise ValueError("K exceeds the centered SVD dimensions. Use --random-init")
    c = np.ascontiguousarray(c_vec[: W + 1], dtype=np.int64)
    o = None if obs is None else np.ascontiguousarray(obs[:W], dtype=np.int64)
    data = [(Z[:W], c, o)]
    p = np.ascontiguousarray(p_vec[:M], dtype=float)
    a = np.ones(M) if weights is None else np.sqrt(weights[:M])
    Q = struct.subspace(data, p, a, L, chunk, power, rng)
    A = np.empty((M, L))
    sums = admix_cy.colSums(Q)
    for z, c, s, o in struct.blocks(data, chunk):
        struct_cy.leftProduct(z, c, p[s], a[s], Q, sums, A[s], o)
    # Thin Gram eigendecomposition with exact SVD fallback for near-rank-deficient inputs
    vals, vecs = np.linalg.eigh(admix_cy.gramCol(A))
    vals, vecs = vals[::-1], vecs[:, ::-1]
    if np.isfinite(vals[0]) and vals[0] > 0.0 and vals[D - 1] > 1e-10 * vals[0]:
        S = np.sqrt(vals[:D])
        rank = np.count_nonzero(S > np.finfo(float).eps * max(M, N) * S[0])
        if rank < D:
            raise ValueError("Insufficient variation for SVD initialization. Use --random-init")
        W_u = np.ascontiguousarray(vecs[:, :D] / S, dtype=np.float64)
        R_T = np.ascontiguousarray(vecs[:, :D], dtype=np.float64)
        U_f32 = admix_cy.matMulF32(A, W_u, None if weights is None else a)
        return U_f32, S.astype(np.float32), admix_cy.matMulF32(Q, R_T)
    U, S, R = np.linalg.svd(A, full_matrices=False)
    rank = np.count_nonzero(S > np.finfo(float).eps * max(M, N) * S[0])
    if rank < D:
        raise ValueError("Insufficient variation for SVD initialization. Use --random-init")
    U, S, R_T = U[:, :D], S[:D], np.ascontiguousarray(R[:D].T, dtype=np.float64)
    if weights is not None:
        U /= a[:, None]
    return (
        np.ascontiguousarray(U, dtype=np.float32),
        S.astype(np.float32),
        admix_cy.matMulF32(Q, R_T),
    )


### Update Q from P, or both parameters after initialization
def alsStep(Y, V, p_vec, k_vec, c_vec, Q, P=None, weights=None, write_p=True):
    Y32 = np.ascontiguousarray(Y, dtype=np.float32)
    V32 = np.ascontiguousarray(V, dtype=np.float32)
    p32 = np.ascontiguousarray(p_vec, dtype=np.float32)
    w32 = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    if Q is not None:
        Q32 = np.ascontiguousarray(Q, dtype=np.float32)
        QtQ, VtQ, q_sum = admix_cy.alsStatsQ(V32, Q32)
        pinv_q = np.linalg.pinv(QtQ)
        M1 = np.ascontiguousarray(np.dot(VtQ, pinv_q), dtype=np.float32)
        M1 *= 0.5
        shift = np.ascontiguousarray(np.dot(q_sum, pinv_q), dtype=np.float32)
        if write_p and P is None:
            P = np.empty((Y32.shape[0], Q32.shape[1]), dtype=np.float32)
    else:
        M1 = shift = None
    PtP, YtP, pP = admix_cy.alsStepP(
        Y32,
        P if write_p or M1 is None else None,
        k_vec,
        c_vec,
        p32,
        M1,
        shift,
        w32,
        write_p=write_p,
    )
    pinv_p = np.linalg.pinv(PtP)
    W_q = np.ascontiguousarray(np.dot(YtP, pinv_p), dtype=np.float32)
    W_q *= 0.5
    bias_q = np.ascontiguousarray(np.dot(pP, pinv_p), dtype=np.float32)
    Q_out = np.empty((V32.shape[0], PtP.shape[0]), dtype=np.float32)
    admix_cy.alsUpdateQ(V32, W_q, bias_q, Q_out)
    return P, Q_out


### Alternating least square (ALS) for initializing Q and P
def factorALS(
    U, S, V, p_vec, k_vec, c_vec, iter, tole, rng, weights=None, return_p=True, inplace=False
):
    M, K = U.shape[0], len(S) + 1
    if inplace and U.dtype == np.float32 and U.flags.c_contiguous and U.flags.writeable:
        U *= S.astype(np.float32, copy=False)
        Y = U
    else:
        Y = np.ascontiguousarray(U * S, dtype=np.float32)
    V32 = np.ascontiguousarray(V, dtype=np.float32)
    p32 = np.ascontiguousarray(p_vec, dtype=np.float32)
    w32 = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
    P = rng.random(size=(M, K), dtype=np.float32)
    admix_cy.projectP(P, k_vec, c_vec)
    PtP, YtP, pP = admix_cy.alsStepP(Y, P, k_vec, c_vec, p32, None, None, w32, write_p=False)
    pinv_p = np.linalg.pinv(PtP)
    W_q = np.ascontiguousarray(np.dot(YtP, pinv_p), dtype=np.float32)
    W_q *= 0.5
    bias_q = np.ascontiguousarray(np.dot(pP, pinv_p), dtype=np.float32)
    Q = np.empty((V32.shape[0], K), dtype=np.float32)
    admix_cy.alsUpdateQ(V32, W_q, bias_q, Q)
    if not return_p:
        P = None
    Q_next = np.empty_like(Q)
    M1_last = shift_last = None

    # Perform ALS iterations in L1 without rewriting P to DRAM on intermediate steps
    for _ in range(iter):
        QtQ, VtQ, q_sum = admix_cy.alsStatsQ(V32, Q)
        pinv_q = np.linalg.pinv(QtQ)
        M1 = np.ascontiguousarray(np.dot(VtQ, pinv_q), dtype=np.float32)
        M1 *= 0.5
        shift = np.ascontiguousarray(np.dot(q_sum, pinv_q), dtype=np.float32)
        M1_last, shift_last = M1, shift
        PtP, YtP, pP = admix_cy.alsStepP(Y, None, k_vec, c_vec, p32, M1, shift, w32, write_p=False)
        pinv_p = np.linalg.pinv(PtP)
        W_q = np.ascontiguousarray(np.dot(YtP, pinv_p), dtype=np.float32)
        W_q *= 0.5
        bias_q = np.ascontiguousarray(np.dot(pP, pinv_p), dtype=np.float32)
        err = admix_cy.alsUpdateQ(V32, W_q, bias_q, Q_next, Q)
        Q, Q_next = Q_next, Q
        if err < tole:
            break
    if return_p and M1_last is not None:
        admix_cy.alsWriteP(Y, P, k_vec, c_vec, p32, M1_last, shift_last)
    return P, Q


### Project the remaining centered labels onto the initialization basis
def centerSub(Z, S, V, p_vec, c_vec, W_sub, chunk, obs=None):
    from hapla import struct, struct_cy

    beg = int(c_vec[W_sub])
    p = np.ascontiguousarray(p_vec[beg:], dtype=float)
    a = np.ones(len(p))
    Q = np.ascontiguousarray(V / S, dtype=float)
    sums = admix_cy.colSums(Q)
    U = np.empty((len(p), Q.shape[1]), dtype=np.float32)
    c = np.ascontiguousarray(c_vec[W_sub:] - beg, dtype=np.int64)
    o = None if obs is None else np.ascontiguousarray(obs[W_sub:], dtype=np.int64)
    data = [(Z[W_sub:], c, o)]
    buf = np.empty((min(len(p), max(chunk, 255)), Q.shape[1]))
    for z, c, s, o in struct.blocks(data, chunk):
        A = buf[: c[-1]]
        struct_cy.leftProduct(z, c, p[s], a[s], Q, sums, A, o)
        U[s] = A
    return U
