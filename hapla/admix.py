"""Ancestry estimation with categorical SQP and bounded native updates."""

__author__ = "Jonas Meisner"

import os
from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from time import perf_counter as time

from hapla.runtime import (
    blasThreads,
    checkOutputs,
    commitOutputs,
    configureThreads,
    printDone,
    printHeader,
    printMissing,
    printTiming,
    resolveOutput,
    stageOutputs,
    writeLog,
)


### Append SNP labels using bounded input blocks and vectorized window lookup
def readSnps(Z, paths, sizes, ids, vcf, threads, meta=None):
    import numpy as np

    from hapla.formats import readWindows
    from hapla.vcf_cy import Reader

    intervals, off = {}, 0
    for j, (pfx, n) in enumerate(zip(paths, sizes)):
        rows = readWindows(pfx) if meta is None else meta[j]
        if len(rows) != n:
            raise ValueError("Cluster window metadata does not match assignments")
        for w, row in enumerate(rows):
            intervals.setdefault(row[0].removeprefix("chr"), []).append((row[1], row[2], off + w))
        off += n
    for chrom, rows in intervals.items():
        beg, end, idx = (np.asarray(x) for x in zip(*sorted(rows)))
        if np.any(beg[1:] <= end[:-1]):
            raise ValueError("Hybrid SNP input requires nonoverlapping cluster windows")
        intervals[chrom] = beg, end, idx
    # BGZF adds a coordinator plus the requested decompression pool on top of the caller
    with Reader(vcf, max(0, threads - 2)) as src:
        hsel = None
        if not np.array_equal(src.samples, ids):
            index = {sample: i for i, sample in enumerate(src.samples)}
            try:
                sel = np.array([index[sample] for sample in ids], dtype=np.int64)
            except KeyError:
                raise ValueError("Cluster samples are missing from the SNP VCF/BCF") from None
            hsel = np.column_stack((2 * sel, 2 * sel + 1)).ravel()
        size = min(65536, max(1, 16 * 1024**2 // (2 * len(src.samples))))
        raw = np.empty((size, 2 * len(src.samples)), np.uint8)
        pos, chrom, missing = (
            np.empty(size, np.int64),
            np.empty(size, np.int32),
            np.empty(size, np.uint8),
        )
        blocks, parents = [], []
        n_snps = 0
        while not src.finished:
            n = src.readInto(raw, pos, chrom, missing)
            if not n:
                break
            parent = np.full(n, -1, np.int64)
            for rid in np.unique(chrom[:n]):
                interval = intervals.get(src.contigs[rid].removeprefix("chr"))
                if interval is None:
                    continue
                rows = np.flatnonzero(chrom[:n] == rid)
                beg, end, idx = interval
                j = np.maximum(0, np.searchsorted(beg, pos[rows], side="right") - 1)
                keep = (pos[rows] >= beg[j]) & (pos[rows] <= end[j])
                parent[rows[keep]] = idx[j[keep]]
            rows = np.flatnonzero(parent >= 0)
            if len(rows):
                view = raw[:n] if len(rows) == n else raw[rows]
                block = view.copy() if hsel is None else np.take(view, hsel, axis=1)
                blocks.append(block)
                parents.append(parent[rows])
                n_snps += len(rows)
    if not parents:
        raise ValueError("No SNPs overlap the cluster windows")
    parent = np.concatenate(parents)
    counts = np.bincount(parent, minlength=len(Z))
    weights = np.concatenate((np.ones(len(Z)), 1.0 / counts[parent]))
    out = np.empty((len(Z) + n_snps, Z.shape[1]), dtype=np.uint8)
    out[: len(Z)] = Z
    off = len(Z)
    for block in blocks:
        out[off : off + len(block)] = block
        off += len(block)
    return out, weights, len(parent)


### Estimate ancestry proportions and cluster frequencies
def main(args):
    snp_vcf = getattr(args, "snp_vcf", None)
    hybrid_init = snp_vcf is not None

    if args.supervised is not None and args.projection is not None:
        raise ValueError("Choose either --supervised or --projection")
    if (args.filelist is None) == (args.clusters is None):
        raise ValueError("Provide exactly one of --clusters or --filelist")
    if not args.prefix or "/" in args.prefix:
        raise ValueError("Output chromosome prefix must be a filename component")
    if args.K is None or not 1 < args.K <= 46340:
        raise ValueError("Please select 1 < K <= 46340 (a 1e-5 probability floor is used)!")
    if args.keep is not None and not os.path.isfile(args.keep):
        raise ValueError("Keep file doesn't exist!")
    if args.threads < 1:
        raise ValueError("Please select a valid number of threads!")
    if args.seed < 0:
        raise ValueError("Please select a valid seed!")
    if args.iter < 1:
        raise ValueError("Please select a valid number of iterations!")
    if not isfinite(args.tole) or args.tole < 0:
        raise ValueError("Please select a valid tolerance!")
    if args.batches < 1:
        raise ValueError("Please select a valid number of mini-batches!")
    if args.power < 1:
        raise ValueError("Please select a valid number of power iterations!")
    if args.chunk < 1:
        raise ValueError("Please select a valid SVD chunk size!")
    if args.als_iter < 1:
        raise ValueError("Please select a valid number of iterations in ALS!")
    if not isfinite(args.als_tole) or args.als_tole < 0:
        raise ValueError("Please select a valid tolerance in ALS!")
    if args.subsampling < 2:
        raise ValueError("Please select a valid subsampling factor!")
    resolveOutput(args.out)

    # Configure numerical pools before importing kernels
    configureThreads(args.threads, blas=1)
    printHeader("admix", args)
    p_out = f"{args.out}.proj" if args.projection is not None else f"{args.out}"
    f_out = f"{p_out}.K{args.K}.s{args.seed}"
    start = time()

    from math import ceil

    import numpy as np

    from hapla import admix_cy, functions, struct_cy
    from hapla.formats import (
        mapLabels,
        readMatrix,
        readMetadata,
        readPaths,
        sampleIndices,
        writeMatrix,
    )

    blasThreads(1)

    # Read ordered cluster metadata
    meta = [] if hybrid_init else None
    Z_list, z_ids, k_vec, w_vec = readMetadata(args.clusters, args.filelist, meta=meta)
    F = len(Z_list)
    N_all, W = len(z_ids), len(k_vec)
    f_vec = np.insert(np.cumsum(w_vec, dtype=np.uint32), 0, 0)

    M = int(np.sum(k_vec, dtype=np.uint64))
    if M == 0:
        raise ValueError("No observed cluster alleles for ancestry estimation")
    if M * args.K > np.iinfo(np.uint32).max:
        raise ValueError("Too many cluster parameters for the native index range")
    M_clusters = M

    # Select samples from keep file
    if args.keep is not None:
        keep_ord = sampleIndices(z_ids, args.keep, ordered=True)
        keep = np.sort(keep_ord)
        hap_idx = np.empty(keep.shape[0] * 2, dtype=np.uint32)
        hap_idx[0::2] = 2 * keep
        hap_idx[1::2] = 2 * keep + 1
        N = keep.shape[0]
        print(f"Selected samples: {N:,}/{N_all:,}", flush=True)
    else:
        keep = None
        keep_ord = None
        hap_idx = None
        N = N_all
    q_ids = z_ids if keep is None else z_ids[keep]
    print("Reading clusters.", flush=True)

    # Keep a single unfiltered chromosome mapped and concatenate only when needed
    B = 0
    Z = None if F == 1 and hap_idx is None else np.empty((W, 2 * N), dtype=np.uint8)
    for z in range(F):
        z_tmp = mapLabels(Z_list[z], w_vec[z], N_all)
        if hap_idx is not None:
            admix_cy.validateLabels(z_tmp, k_vec[B : B + w_vec[z]], 1 if snp_vcf is not None else 0)
        if Z is None:
            Z = z_tmp
        elif hap_idx is None:
            Z[B : B + w_vec[z]] = z_tmp
        else:
            # Write validated indices directly without an intermediate chromosome copy
            np.take(z_tmp, hap_idx, axis=1, out=Z[B : B + w_vec[z]], mode="clip")
        B += w_vec[z]
    del z_tmp

    # Give every cluster window one unit of total SNP weight
    W_clusters = int(f_vec[-1])
    weights = None
    snp_count = 0
    if snp_vcf is not None:
        Z, weights, snp_count = readSnps(Z, Z_list, w_vec, q_ids, snp_vcf, args.threads, meta)
        M += 2 * snp_count
        if M * args.K > np.iinfo(np.uint32).max:
            raise ValueError("Too many cluster parameters for the native index range")
        k_vec = np.concatenate((k_vec, np.full(snp_count, 2, dtype=np.uint32)))
        W = Z.shape[0]
        print(
            f"Added {snp_count:,} SNPs ({weights[f_vec[-1] :].sum():,.1f} window equivalents).",
            flush=True,
        )

    del meta

    # Histogram validation also supplies observed-only means and window counts
    c_tmp = np.insert(np.cumsum(k_vec, dtype=np.uint32), 0, 0)
    p_vec = (
        np.empty(M)
        if not args.random_init and args.supervised is None and args.projection is None
        else None
    )
    obs = np.empty(W, dtype=np.int64)
    struct_cy.frequencies(Z, c_tmp.astype(np.int64), p_vec, obs)
    n_obs = int(obs.sum())
    if n_obs == 0:
        raise ValueError("No observed cluster assignments for ancestry estimation")
    n_miss = W * 2 * N - n_obs
    if n_miss:
        w_obs = obs.astype(np.uint32)
        miss_rows = np.flatnonzero(obs != 2 * N).astype(np.uint32)
    else:
        w_obs = miss_rows = None

    # Count haplotype cluster alleles
    if weights is None:
        if n_miss:
            if len(miss_rows) < W:
                q_obs = admix_cy.observedCounts(Z, miss_rows)
                q_obs += np.uint32(2 * (W - len(miss_rows)))
            else:
                q_obs = admix_cy.observedCounts(Z)
        else:
            q_obs = None
        L_nrm = 2.0 * float(M) * float(N)
    else:
        if n_miss:
            if len(miss_rows) < W:
                q_obs = admix_cy.weightedCounts(Z, weights, miss_rows)
                q_obs += 2.0 * float(weights[obs == 2 * N].sum())
            else:
                q_obs = admix_cy.weightedCounts(Z, weights)
        else:
            q_obs = np.full(N, 2.0 * float(weights.sum()), dtype=np.float64)
        L_nrm = 2.0 * float(N) * float(np.dot(weights, k_vec))
    del obs, miss_rows
    c_vec = c_tmp * args.K

    print(f"Data size: {N:,} samples, {W_clusters:,} windows, {M_clusters:,} clusters", flush=True)
    printMissing(n_miss, W * 2 * N)
    print("\nInitialization:", flush=True)

    t_read = time() - start
    t_init = time()
    y = None
    snp_path = None

    rng = np.random.default_rng(args.seed)
    if args.supervised is not None:
        if not os.path.isfile(args.supervised):
            raise ValueError("Population assignment file doesn't exist!")
        y = readMatrix(args.supervised, ndmin=1)
        if y.ndim != 1 or not np.all(np.isfinite(y)) or np.any(y != np.floor(y)):
            raise ValueError("Population assignments require one integer per sample")
        if args.keep is not None and y.shape[0] == N_all:
            y = y[keep]
        elif args.keep is not None and y.shape[0] == N and not np.array_equal(keep_ord, keep):
            raise ValueError(
                "Subsetted --supervised requires --keep IDs in input order. "
                "Provide assignments for all input samples instead"
            )
        if y.shape[0] != N:
            raise ValueError("Number of samples differ between files!")
        if np.max(y) > args.K:
            raise ValueError("Wrong number of ancestral sources!")
        if np.min(y) < 0:
            raise ValueError("Wrong format for population assignments!")
        if np.any(y > 255):
            raise ValueError("Supervised source labels must fit 0..255")
        y = y.astype(np.uint8)
        print(f"Fixed ancestry: {np.sum(y > 0):,}/{N:,} samples", flush=True)

        P = rng.random(size=(M, args.K))
        P.clip(min=1e-5, max=1 - (1e-5), out=P)
        P[:, np.unique(y[y > 0]) - 1] = 0.0
        admix_cy.superP(Z, P, k_vec, c_tmp, y)
        P = P.ravel()
    elif args.projection is not None:
        print("Projecting onto reference frequencies.", flush=True)
        if not os.path.isfile(args.projection):
            raise ValueError("P matrix file/filelist doesn't exist!")
        if F > 1:
            P_list = readPaths(args.projection)
            if len(P_list) != F:
                raise ValueError("Number of files doesn't match!")

            P = np.empty(M * args.K)
            for p in range(F):
                p_tmp = readMatrix(P_list[p], ndmin=2)
                shape = (int(c_vec[f_vec[p + 1]] - c_vec[f_vec[p]]) // args.K, args.K)
                if p_tmp.size == 0 and shape[0] == 0:
                    p_tmp = p_tmp.reshape(shape)
                if p_tmp.shape != shape:
                    raise ValueError("Reference P rows/columns do not match clusters and K")
                p_tmp = p_tmp.ravel()
                P[c_vec[f_vec[p]] : c_vec[f_vec[p + 1]]] = p_tmp
            del p_tmp
        else:
            P = readMatrix(args.projection, ndmin=2)
            if P.shape != (M_clusters, args.K):
                raise ValueError("Number of haplotype clusters doesn't match!")
            P = P.ravel()

        if snp_vcf is not None:
            snp_path = Path(args.projection).with_suffix(".snp.P")
            if not snp_path.is_file():
                raise ValueError("Hybrid projection requires the reference .snp.P frequency file")
            p_tmp = readMatrix(snp_path, ndmin=2)
            if p_tmp.shape != (snp_count * 2, args.K):
                raise ValueError("Reference SNP P rows/columns do not match the BCF input and K")
            if F == 1:
                P = np.concatenate((P, p_tmp.ravel()))
            else:
                P[M_clusters * args.K :] = p_tmp.ravel()
            del p_tmp

        if not np.all(np.isfinite(P)) or np.any(P < 0):
            raise ValueError("Reference frequencies must be finite and nonnegative")

        # Check that cluster frequencies sum to one
        p_sum = np.zeros((W, args.K))
        admix_cy.checkP(P, p_sum, k_vec, c_vec, args.K)
        if not np.allclose(p_sum[k_vec > 0], 1.0, atol=1e-3):
            raise ValueError("Wrong format for haplotype cluster alleles!")
        admix_cy.normalizeP(P, p_sum, k_vec, c_vec, args.K)
        del p_sum

    elif args.random_init:  # Random initialization
        print("Random initialization.", flush=True)
        P = rng.random(size=(M * args.K))
        P.clip(min=1e-5, max=1 - (1e-5), out=P)
    else:  # SVD/ALS initialization
        print("Computing SVD/ALS estimates.", flush=True)
        ts = time()

        # Include all weighted SNP rows in the hybrid SVD basis
        W_s = W if hybrid_init else (f_vec[ceil(F / args.subsampling)] if F > 1 else W)
        init_weights = np.repeat(weights, k_vec) if hybrid_init else None
        if init_weights is not None:
            print("Applying SNP weights to all hybrid SVD/ALS markers.", flush=True)
        try:
            U, S, V = functions.centerSVD(
                Z, p_vec, c_tmp, W_s, args.K, args.chunk, args.power, rng, w_obs, init_weights
            )
        except ValueError:
            if W_s == W:
                raise
            print("SVD subset lacks rank. Using all windows.", flush=True)
            W_s = W
            U, S, V = functions.centerSVD(
                Z, p_vec, c_tmp, W_s, args.K, args.chunk, args.power, rng, w_obs, init_weights
            )
        U_r = (
            functions.centerSub(Z, S, V, p_vec, c_tmp, W_s, args.chunk, w_obs) if W_s < W else None
        )
        p = p_vec.astype(np.float32)
        P, Q = functions.factorALS(
            U,
            S,
            V,
            p[: len(U)],
            k_vec[:W_s],
            c_tmp[: W_s + 1],
            args.als_iter,
            args.als_tole,
            rng,
            None if init_weights is None else init_weights[: len(U)],
            return_p=W_s == W,
            inplace=W_s == W,
        )
        if U_r is not None:
            Y = np.empty((M, len(S)), dtype=np.float32)
            Y[: len(U)] = U
            Y[len(U) :] = U_r
            Y *= S
            P, Q = functions.alsStep(Y, V, p, k_vec, c_tmp, Q, weights=init_weights)
            del Y
        del U, U_r, p
        printTiming("SVD/ALS complete.", time() - ts)
        del S, V

    if args.supervised is not None or args.projection is not None or args.random_init:
        Q = rng.random(size=(N, args.K))
        Q.clip(min=1e-5, max=1 - (1e-5), out=Q)
        Q /= np.sum(Q, axis=1, keepdims=True)

    # Enforce one probability domain for initialization, EM, and acceleration
    P = np.ascontiguousarray(P, dtype=float).ravel()
    Q = np.ascontiguousarray(Q, dtype=float)
    if args.projection is None:
        admix_cy.createP(P, k_vec, c_vec, args.K)
    admix_cy.createQ(Q)
    if q_obs is not None:
        Q[q_obs == 0] = 1.0 / args.K
    if y is not None:
        admix_cy.superQ(Q, y)
    del c_tmp, p_vec

    stats = dict(
        samples=N,
        windows=W_clusters,
        clusters=int(M_clusters),
        K=args.K,
        threads=args.threads,
        missing_assignments=int(n_miss),
        empty_windows=int(np.count_nonzero(k_vec == 0)),
        unobserved_samples=0 if q_obs is None else int(np.count_nonzero(q_obs == 0)),
        read_seconds=t_read,
        initialization_seconds=time() - t_init,
    )
    if snp_count:
        stats["snp_markers"] = snp_count

    # Validate output targets and input collisions before running estimation
    sfxs = [".Q", ".ids", ".log"]
    p_sfxs = [f".{args.prefix}{f + 1}.P" for f in range(F)] if F > 1 else [".P"]
    freqs = not args.no_freqs and args.projection is None
    if freqs:
        sfxs += p_sfxs + ([".plist"] if F > 1 else [])
        if snp_vcf is not None:
            sfxs += [".snp.P"]
    inputs = [f"{p}{s}" for p in Z_list for s in (".bca", ".win", ".ids")]
    inputs += [
        p
        for p in (args.filelist, args.keep, args.supervised, args.projection, snp_vcf, snp_path)
        if p is not None
    ]
    if args.projection is not None and F > 1:
        inputs += P_list
    stale = (".P", ".plist", ".snp.P") + tuple(p_sfxs if F > 1 else ())
    checkOutputs(f_out, sfxs, inputs, stale=stale)

    # Reuse scratch across batches and keep float64 Hessians during warm-up
    batches = (
        1
        if args.projection is not None or snp_vcf is not None
        else min(args.batches, max(1, W // 32))
    )
    Q1, Q2, Qz, T = (np.empty_like(Q) for _ in range(4))
    P1, P2, Pz = (
        (None, None, None) if args.projection is not None else (np.empty_like(P) for _ in range(3))
    )
    pt, qt = functions.emWorkspace(N, args.K, k_vec)
    ctx = (Z, k_vec, c_vec, T, pt, qt, w_obs, y, weights)
    sqp_ws = functions.sqpWorkspace(
        N, args.K, k_vec, fixed=args.projection is not None, f32_hess=batches == 1
    )
    like = sqp_ws["like"]

    def score(p=P, q=Q):
        return admix_cy.likelihood(Z, p, q, c_vec, like, w_obs, weights, L_nrm)

    L_pre = score()
    if not np.isfinite(L_pre):
        raise ValueError("The initial model assigns zero probability to an observed cluster")
    stats["initial_loglike"] = L_pre * L_nrm
    print(f"Initial log-like: {L_pre * L_nrm:,.1f}", flush=True)
    n_retry = 0
    ts = time()
    functions.emStep(P, Q, P1, Q1, ctx, qo=q_obs)
    functions.emStep(P if P1 is None else P1, Q1, P2, Q2, ctx, qo=q_obs)
    L_cur = score(P if P2 is None else P2, Q2)
    if np.isfinite(L_cur) and L_cur >= L_pre:
        if P2 is not None:
            P[:] = P2
        Q[:] = Q2
    else:
        L1 = score(P if P1 is None else P1, Q1)
        if np.isfinite(L1) and L1 >= L_pre:
            if P1 is not None:
                P[:] = P1
            Q[:] = Q1
            L_cur = L1
        else:
            L_cur = L_pre
        n_retry += 1
    L_pre = L_cur
    stats["priming_seconds"] = time() - ts
    printTiming("Warm-up complete.", stats["priming_seconds"])

    # Run mini-batch warm-up with immediate halving, then pipelined full-data QN
    s_win = np.arange(W, dtype=np.uint32) if batches > 1 else None
    L_bat = L_pre
    conv, stalled = False, False
    history = []
    ts = time()
    lap = ts
    print("\nAncestry estimation:", flush=True)
    for it in range(1, args.iter + 1):
        if batches > 1:
            rng.shuffle(s_win)
            for b in range(batches):
                rows = s_win[(b * W) // batches : ((b + 1) * W) // batches]
                functions.sqpStep(P, Q, P, Q, ctx, sqp_ws, rows)
            L_cur = score()
            if not np.isfinite(L_cur):
                raise ValueError("Non-finite ancestry log-likelihood during estimation")
            halved = False
            if L_cur <= L_bat + args.tole:
                batches //= 2
                halved = True
                print(f"Mini-batches: {batches}", flush=True)
                if batches == 1:
                    if it < args.iter:
                        functions.sqpSetPrecision(sqp_ws, N, args.K, k_vec, f32_hess=True)
                    functions.zalReset(sqp_ws)
                    L_pre = L_cur
            L_bat = L_cur
            if it % 5 and it != args.iter and not halved:
                continue
        else:
            L_cur, recovered, stalled = functions.sqpQuasi(
                P, Q, P1, P2, Pz, Q1, Q2, Qz, ctx, sqp_ws, L_pre, L_nrm, qo=q_obs, tol=args.tole
            )
            if recovered:
                n_retry += 1
            if not np.isfinite(L_cur):
                raise ValueError("Non-finite ancestry log-likelihood during estimation")
            conv = not stalled and 0.0 <= L_cur - L_pre <= args.tole
            if conv:
                # Confirm the stopping decision with one constrained SQP step
                if P1 is not None and sqp_ws["p_ready"]:
                    p_chk = sqp_ws["p_next"]
                    sqp_ws["p_ready"] = False
                    functions.sqpStepQ(p_chk, Q, Q1, ctx, sqp_ws)
                else:
                    p_chk = P1
                    functions.sqpStep(P, Q, p_chk, Q1, ctx, sqp_ws)
                check = score(P if p_chk is None else p_chk, Q1)
                if not np.isfinite(check) or check < L_cur:
                    # Confirm with a guaranteed-monotone EM step before declaring convergence
                    p_chk = P1
                    functions.emStep(P, Q, p_chk, Q1, ctx, qo=q_obs)
                    check = score(P if p_chk is None else p_chk, Q1)
                if not np.isfinite(check) or check < L_cur:
                    stalled = not np.isfinite(check) or L_cur - check > args.tole
                    conv = not stalled
                else:
                    if p_chk is not None:
                        admix_cy.copyF64(P, p_chk)
                    admix_cy.copyF64(Q.ravel(), Q1.ravel())
                    conv = check - L_cur <= args.tole
                    L_cur = check
                    if not conv:
                        functions.zalReset(sqp_ws)
            L_pre = L_cur
            if it % 5 and it != args.iter and not conv and not stalled:
                continue
        history.append(dict(iteration=it, batches=batches, loglike=L_cur * L_nrm))
        now = time()
        printTiming(f"({it:,})  Log-like: {L_cur * L_nrm:,.1f}", now - lap)
        lap = now
        if conv or stalled:
            break
    stats.update(
        iterations=it,
        converged=conv,
        stalled=stalled,
        recoveries=n_retry,
        final_batches=batches,
        sqp_seconds=time() - ts,
        final_loglike=L_cur * L_nrm,
        history=history,
    )
    print(
        "Converged."
        if conv
        else ("Stopped without an improving step." if stalled else "Iteration limit reached."),
        flush=True,
    )

    # Publish all requested files together after successful calculation
    ts = time()
    with ExitStack() as stack:
        out = stageOutputs(stack, f_out, sfxs, inputs, stale=stale)
        writeMatrix(out[".Q"], Q)
        np.savetxt(out[".ids"], q_ids, fmt="%s")
        if freqs:
            if F > 1:
                for f, sfx in enumerate(p_sfxs):
                    part = P[c_vec[f_vec[f]] : c_vec[f_vec[f + 1]]].reshape(-1, args.K)
                    writeMatrix(out[sfx], part)
                pfx = resolveOutput(f_out)
                out[".plist"].write_text(
                    "".join(f"{pfx}{sfx}\n" for sfx in p_sfxs), encoding="utf-8"
                )
            else:
                writeMatrix(out[".P"], P[: M_clusters * args.K].reshape(M_clusters, args.K))
            if snp_vcf is not None:
                writeMatrix(out[".snp.P"], P[M_clusters * args.K :].reshape(-1, args.K))
        stats.update(output_seconds=time() - ts, elapsed_seconds=time() - start)
        writeLog(out, "admix", args, stats, f_out)
        commitOutputs(f_out, out, stale=stale)
    printDone(f_out, out, stats["elapsed_seconds"])
    return stats
