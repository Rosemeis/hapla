"""Bounded local ancestry inference with an exact linear-time haploid HMM."""

__author__ = "Jonas Meisner"

from contextlib import ExitStack
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from hapla.runtime import (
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


### Default to estimated weight, dating, and regularized refinement; constant alpha keeps weight 1
def resolveDefaults(args):
    has_alpha = (
        args.alpha is not None
        or args.alpha_ensemble
        or any(v is not None for v in (args.alpha_min, args.alpha_max, args.alpha_num))
    )
    if (
        args.medians
        and not has_alpha
        and args.time is None
        and args.map is None
        and not args.dating
    ):
        args.alpha_ensemble = True
        has_alpha = True
    if getattr(args, "dating", None) is None:
        args.dating = not (has_alpha or args.time is not None or args.medians)
    if getattr(args, "emission_weight", None) is None:
        args.emission_weight = 1.0 if has_alpha or args.medians else "auto"
    if getattr(args, "regularized", None) is None:
        args.regularized = not args.fixed_model


### Resolve distance-scaled single-time vs constant-alpha transition mode and validate options
def transitionArgs(args):
    has_grid = any(v is not None for v in (args.alpha_min, args.alpha_max, args.alpha_num))
    if args.map == "":
        raise ValueError("Genetic map path must not be empty")
    want_alpha = args.alpha is not None or args.alpha_ensemble or has_grid
    want_dist = args.map is not None or args.time is not None or args.dating
    if want_alpha and want_dist:
        raise ValueError(
            "Cannot combine distance-scaled options (--map/--time/--dating) "
            "with constant-alpha options (--alpha/--alpha-ensemble)"
        )
    if args.alpha is not None and (args.alpha_ensemble or has_grid):
        raise ValueError("Choose either --alpha or --alpha-ensemble")
    if args.dating and args.time is not None:
        raise ValueError("Cannot combine --dating with --time")
    if args.alpha is not None and (not isfinite(args.alpha) or args.alpha <= 0):
        raise ValueError("Alpha must be finite and positive")
    if args.time is not None and (not isfinite(args.time) or args.time <= 0):
        raise ValueError("Time must be finite and positive")
    if want_alpha:
        a_min = 4 if args.alpha_min is None else args.alpha_min
        a_max = 9 if args.alpha_max is None else args.alpha_max
        a_num = 5 if args.alpha_num is None else args.alpha_num
        if a_min >= a_max or not 1 <= a_num <= 100000:
            raise ValueError("Use increasing alpha exponents and 1..100000 alpha values")
        return True, (a_min, a_max, a_num)
    if not args.dating and args.time is None:
        raise ValueError("--medians with --map requires --time")
    return False, None


### Reject invalid combinations before reading data or opening outputs
def checkArgs(args):
    if (args.clusters is None) == (args.filelist is None):
        raise ValueError("Provide exactly one of --clusters or --filelist")
    if (args.pfile is None) == (args.pfilelist is None) or args.qfile is None:
        raise ValueError("Provide --qfile and exactly one of --pfile or --pfilelist")
    if args.threads < 1 or args.buffer_mb < 1:
        raise ValueError("Threads and buffer size must be positive")
    if args.phase_correct is not None and args.phase_correct < 0:
        raise ValueError("Phase correction distance must be nonnegative")
    if args.viterbi and args.save_posteriors:
        raise ValueError("--save-posteriors requires posterior decoding")
    resolveDefaults(args)
    transitionArgs(args)
    auto = args.emission_weight == "auto"
    if args.dating and args.medians:
        raise ValueError("Dating uses hard cluster emissions, not --medians")
    if (
        not all(isfinite(v) and v > 0 for v in (args.date_min, args.date_max))
        or args.date_min >= args.date_max
    ):
        raise ValueError("Date bounds must be finite, positive, and increasing")
    if args.date_samples == "":
        raise ValueError("Date sample path must not be empty")
    if not args.dating and (
        args.date_samples is not None
        or args.date_jackknife
        or args.date_min != 1
        or args.date_max != 500
    ):
        raise ValueError(
            "Date options require dating, which --time and constant-alpha options turn off"
        )
    if args.regularized and args.fixed_model:
        raise ValueError("--regularized requires P/Q refinement, not --fixed-model")
    w = args.emission_weight
    if auto and args.medians:
        raise ValueError("--emission-weight auto uses hard cluster emissions, not --medians")
    if not auto and (
        isinstance(w, bool) or not isinstance(w, (int, float)) or not isfinite(w) or not 0 < w <= 1
    ):
        raise ValueError("--emission-weight must be in (0, 1] or auto")
    if not auto:
        args.emission_weight = float(w)
    if args.iter < 1 or not all(
        isfinite(v) and v >= 0 for v in (args.tole, args.p_prior, args.q_prior)
    ):
        raise ValueError("Use positive HMM iterations and finite nonnegative tolerance and priors")
    if not (args.fixed_model or args.dating) and args.medians:
        raise ValueError(
            "HMM fitting requires hard cluster emissions. Use --fixed-model for --medians"
        )
    for value in (args.min_length, args.max_length):
        if value is not None and value < 1:
            raise ValueError("Window length bounds must be positive")
    if (
        args.min_length is not None
        and args.max_length is not None
        and args.min_length > args.max_length
    ):
        raise ValueError("Minimum window length exceeds maximum length")
    if args.quantile is not None and not 0 < args.quantile < 1:
        raise ValueError("Window length quantile must lie strictly between zero and one")
    if args.quantile is not None and (args.min_length is not None or args.max_length is not None):
        raise ValueError("Choose either a quantile or explicit window length bounds")
    if not args.prefix or any(x in args.prefix for x in ("/", "\\")):
        raise ValueError("Output chromosome prefix must be a filename component")


### Keep HMM chains inside chromosomes
def readWindows(rows, counts, args):
    import numpy as np

    if len(rows) != len(counts):
        raise ValueError("Window metadata and cluster counts differ")
    regions, lengths, seen = [], [], set()
    prev, start = None, 0
    for w, row in enumerate(rows):
        chrom, beg, _, length, _, count = row
        if count != counts[w]:
            raise ValueError("Window cluster counts differ")
        if prev is None or chrom != prev[0]:
            if chrom in seen:
                raise ValueError("Chromosome windows must be contiguous")
            if prev is not None:
                regions.append((start, w))
            start = w
            seen.add(chrom)
        elif beg < prev[1]:
            raise ValueError("Windows must be ordered within each chromosome")
        prev = chrom, beg
        lengths.append(length)
    regions.append((start, len(rows)))
    lengths = np.asarray(lengths, np.int64)
    use = np.ones(len(rows), bool)
    if args.quantile is not None:
        lo, hi = np.quantile(lengths, [(1 - args.quantile) / 2, (1 + args.quantile) / 2])
        use &= (lengths >= lo) & (lengths <= hi)
    else:
        if args.min_length is not None:
            use &= lengths >= args.min_length
        if args.max_length is not None:
            use &= lengths <= args.max_length
    return regions, use.astype(np.uint8)


### Read and normalize cluster frequencies within each window and ancestry
def readP(pth, c, K):
    import numpy as np

    from hapla.formats import readMatrix

    if c[-1] == 0:
        if Path(pth).read_text(encoding="utf-8").strip():
            raise ValueError("A file with no cluster alleles requires an empty P file")
        return np.empty(0)
    P = readMatrix(pth, ndmin=2)
    if P.shape != (c[-1], K) or not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("P dimensions or finite nonnegative cluster probabilities do not match")
    from hapla import local_cy as cy

    cy.normalizeP(P, c)
    return P.ravel()


### Budget emissions, per-thread scratch, and paired output rows
def batchSize(N, W, regions, K, A, args, decode=False):
    Bs = [end - beg for beg, end in regions]
    B = max(Bs)
    viterbi = args.viterbi and (decode or args.fixed_model)
    stream = decode and not viterbi
    budget = args.buffer_mb * 1024**2
    nt = min(N, args.threads)
    if not decode and A == 1 and not viterbi:
        K_pad = (K + 3) & ~3
        w_chk = min(B, 512)
        n_chk = (B + 511) // 512
        tile_cap = max(2 * nt, (8 * 1024**2) // max(1, w_chk * K_pad * 8)) // 2 * 2
        T_h = min(N, max(2, tile_cap))
        per_tile = (w_chk * K_pad + n_chk * (K_pad + 3) + 3 * K_pad) * 8
        fixed_buf = T_h * per_tile
        scratch = 2 * w_chk * K_pad * 8 + K * 40
        row = W + 8 * (3 * K + 1)
        n = (budget - fixed_buf - nt * scratch) // row
        if n < nt:
            n = budget // (row + min(per_tile, scratch))
    else:
        row = W * (2 + 8 * args.save_posteriors) if decode else W + B * 8 * K
        row += 8 * (3 * K + A)

        # Account for per-region lockstep scratch (smaller regions can widen b_max)
        scratch = 0
        for Br in Bs:
            if Br * K > 262144:
                b_max = 1
            elif A == 5:
                b_max = 5
            elif A >= 4:
                b_max = 4
            elif A >= 2:
                b_max = 2
            else:
                b_max = 1
            if viterbi:
                votes = 0 if A == 1 or b_max == A else (1 if A <= 255 else 4)
                state = b_max + votes
                win_scratch = 1
            elif stream:
                state = 8 * (b_max + 2)
                win_scratch = 8 * (b_max + 3)
            else:
                state = 8 * (b_max + 2)
                win_scratch = 8 * (2 * b_max + 3)
            scratch = max(scratch, Br * K * state + Br * win_scratch + K * 40)
        n = (budget - nt * scratch) // row
        if n < nt:
            n = budget // (row + scratch)
    n = min(N, n) // 2 * 2
    if n < 2:
        raise ValueError("The HMM workspace cannot hold two haplotypes. Increase --buffer-mb")
    step = nt if nt % 2 == 0 else 2 * nt
    if n < N and n >= step:
        n = n // step * step
    return n


### Transpose bounded batches while keeping each sample's haplotypes together
def haplotypes(Z, size, buf=None):
    import numpy as np

    from hapla import local_cy as cy

    n_cols, W = Z.shape[1], Z.shape[0]
    if n_cols == 0:
        return
    if buf is None:
        buf = np.empty((min(size, n_cols), W), np.uint8)
    for beg in range(0, n_cols, size):
        end = min(n_cols, beg + size)
        z = buf[: end - beg]
        cy.transposeBatch(Z, beg, end, z)
        yield beg, end, z


### Fit window frequencies and one individual Q across all chromosome chains
def refine(data, P, Q, rates, args, dist=None, ew=None, iters=None):
    import numpy as np

    from hapla import local_cy as cy

    tick = perf_counter()
    K = Q.shape[1]
    tp, tq = (args.p_prior, args.q_prior) if args.regularized else (0.0, 0.0)
    # Emissions raised to the power ew (composite likelihood), so M-steps use ew * loglik + prior
    if ew is None:
        ew = getattr(args, "emission_weight", 1.0)
    iters = args.iter if iters is None else iters
    baseP, baseQ = P, Q
    obs = np.zeros(len(Q), np.int64)
    for Z, _, use, _, _ in data:
        obs += cy.observations(Z, use)
    n = int(obs.sum())
    history, prev = [], None
    lap = tick
    label = "Objective" if args.regularized else "Log-like"
    stop = "no_observations" if n == 0 else "iteration_limit"
    z_pool = np.empty(0, np.uint8)
    cached_z = len(data) == 1 and data[0][4] >= data[0][0].shape[1] and data[0][0].shape[1] > 0
    z_ready = False
    work = {}
    for it in range(iters + 1 if n else 0):
        finish = it == iters
        nextP = []
        countQ = None if finish else np.zeros_like(Q)
        ll, prior = 0.0, 0.0 if Q is baseQ else cy.penalty(baseQ.ravel(), Q.ravel(), tq)
        for f, ((Z, c, use, regions, size), p, base) in enumerate(zip(data, P, baseP)):
            d = dist[f] if dist is not None else None
            table = cy.emissionTable(p, c, K)
            if p is not base:
                prior += cy.penalty(base, p, tp, table)
            if ew != 1.0:
                table *= ew
            cache = cy.scaleTable(table, c, Q)
            countP = None if finish else np.zeros_like(p)
            llf = np.zeros(Z.shape[1])
            batch_rows = min(size, Z.shape[1])
            need = batch_rows * Z.shape[0]
            if z_pool.size < need:
                z_pool = np.empty(need, np.uint8)
            z_buf = z_pool[:need].reshape(batch_rows, Z.shape[0])
            if cached_z and z_ready:
                batches = ((0, batch_rows, z_buf),)
            else:
                batches = haplotypes(Z, size, z_buf)
            for i, j, z in batches:
                q_sub = Q[i // 2 : j // 2]
                cq_sub = None if finish else countQ[i // 2 : j // 2]
                ll_sub = llf[i:j]
                for beg, end in regions:
                    step = d[beg:end] if d is not None else None
                    cy.refineRegion(
                        z,
                        table,
                        cache,
                        q_sub,
                        c,
                        use,
                        beg,
                        end,
                        rates,
                        step,
                        finish,
                        countP,
                        cq_sub,
                        ll_sub,
                        work,
                    )
            if cached_z:
                z_ready = True

            # Reduce haplotypes once per file, independent of batch and thread budgets
            ll += float(llf.sum())
            if not finish:
                nextP.append(cy.refineP(base, countP, c, K, tp / ew))
            del table, cache
        obj = ll + prior
        gain = obj - history[-1]["objective"] if history else None
        if not isfinite(obj) or (gain is not None and gain < -1e-10 * max(1.0, abs(obj))):
            if prev is None:
                raise ValueError("Initial HMM objective is not finite")
            P, Q = prev
            stop = "objective_decreased"
            break
        history.append(
            dict(
                iteration=it,
                log_likelihood=ll,
                objective=obj,
                improvement=None if gain is None else gain / n,
            )
        )
        if it == 0:
            print(f"Initial {label.lower()}: {obj:,.1f}", flush=True)
            lap = perf_counter()
        elif it % 5 == 0:
            now = perf_counter()
            printTiming(f"({it:,})  {label}: {obj:,.1f}", now - lap)
            lap = now
        if gain is not None and gain / n <= args.tole:
            stop = "converged"
            break
        if finish:
            break
        prev = P, Q
        P = nextP
        countQ += tq * baseQ
        total = countQ.sum(axis=1, keepdims=True)
        Q = baseQ.copy()
        np.divide(countQ, total, out=Q, where=total > 0)
        Q[obs == 0] = baseQ[obs == 0]

    # Report a final partial block using only accepted updates, including after rollback
    it = max(0, len(history) - 1)
    if it % 5:
        printTiming(f"({it:,})  {label}: {history[-1]['objective']:,.1f}", perf_counter() - lap)
    info = dict(
        mode="regularized" if args.regularized else "baum-welch",
        emission_weight=ew,
        p_prior=tp,
        q_prior=tq,
        iterations=it,
        stop=stop,
        observed_assignments=n,
        unobserved_samples=int(np.count_nonzero(obs == 0)),
        history=history,
        seconds=perf_counter() - tick,
    )
    status = {
        "converged": "Converged.",
        "iteration_limit": "Iteration limit reached.",
        "no_observations": "No observed assignments. Retained input P/Q.",
        "objective_decreased": "Objective decreased. Restored the last accepted P/Q.",
    }
    print(status[stop], flush=True)
    return P, Q, info


### Decode batches and write haplotypes in sample order without a full posterior cube
def decode(Z, table, Q, c, use, regions, size, rates, args, path, prob, dist=None):
    import numpy as np

    from hapla import local_cy as cy

    n_fix = 0
    cache = None if args.viterbi else cy.scaleTable(table, c, Q)
    ll = None if args.viterbi else np.zeros(Z.shape[1])
    batch_rows = min(size, Z.shape[1])
    z_buf = np.empty((batch_rows, Z.shape[0]), np.uint8)
    D_buf = np.empty((batch_rows, Z.shape[0]), np.uint8)
    P_buf = np.empty((batch_rows, Z.shape[0])) if prob else None
    work = {}
    with ExitStack() as stack:
        dst = stack.enter_context(Path(path).open("w", buffering=1024**2))
        conf = stack.enter_context(Path(prob).open("w", buffering=1024**2)) if prob else None
        for i, j, z in haplotypes(Z, size, z_buf):
            D = D_buf[: j - i]
            probs = P_buf[: j - i] if conf else None
            q_sub = Q[i // 2 : j // 2]
            ll_sub = None if args.viterbi else ll[i:j]
            for beg, end in regions:
                step = dist[beg:end] if dist is not None else None
                cy.decodeRegion(
                    z,
                    table,
                    cache,
                    q_sub,
                    c,
                    use,
                    beg,
                    end,
                    rates,
                    step,
                    args.viterbi,
                    D,
                    probs,
                    ll_sub,
                    work,
                )
                if args.phase_correct is not None:
                    n_fix += cy.phaseCorrect(D, args.phase_correct, probs, beg, end)
            cy.writeRows(dst.fileno(), D=D)
            if conf:
                cy.writeRows(conf.fileno(), P=probs)
    key = "log_likelihood" if len(rates) == 1 else "mean_log_likelihood"
    return dict(phase_corrections=n_fix, **{key: None if args.viterbi else float(ll.sum())})


### Restrict the data to m individuals spread evenly over the input order
def subset(data, Q, ids, m, A, args):
    import numpy as np

    from hapla.weight import spread

    pick = spread(len(ids), m)
    cols = (2 * pick[:, None] + [0, 1]).ravel()
    part = [
        (
            np.ascontiguousarray(Z[:, cols]),
            c,
            use,
            regions,
            batchSize(len(cols), len(Z), regions, len(Q[0]), A, args),
        )
        for Z, c, use, regions, _ in data
    ]
    return part, np.ascontiguousarray(Q[pick]), [ids[i] for i in pick]


### Validate inputs, estimate priors, and publish the complete result set atomically
def main(args):
    checkArgs(args)
    configureThreads(args.threads, blas=1)
    import numpy as np

    from hapla import local_cy as cy
    from hapla.formats import (
        MAGIC,
        checkQIds,
        readHeader,
        readMetadata,
        readPaths,
        readQ,
        sampleIndices,
        writeMatrix,
    )
    from hapla.struct import readData

    tick = perf_counter()
    printHeader("local", args)
    print("Reading clusters and P/Q estimates.", flush=True)
    meta = []
    paths, ids, counts, sizes = readMetadata(
        args.clusters, args.filelist, likes=args.medians, meta=meta
    )
    pfiles = readPaths(args.pfilelist, args.pfile)
    if len(pfiles) != len(paths):
        raise ValueError("Assignment and P file counts differ")
    q_ids = checkQIds(args.qfile, ids)
    Q = readQ(args.qfile, len(ids))
    K, N = Q.shape[1], 2 * len(Q)
    from hapla import weight

    if K == 1:  # one ancestry never switches, so dating and emission weighting do not apply
        if args.dating:
            print("One ancestry: dating skipped.", flush=True)
            args.dating, args.time = False, weight.PILOT
        if args.emission_weight == "auto":
            args.emission_weight = 1.0
    auto = args.emission_weight == "auto"
    ew = 1.0 if auto else args.emission_weight
    if args.dating and args.date_samples:
        sampleIndices(ids, args.date_samples, ordered=True)
    fixed = args.fixed_model
    use_alpha, grid = transitionArgs(args)
    if use_alpha:
        if args.alpha is not None:
            rates = np.array([args.alpha])
        else:
            with np.errstate(over="ignore", under="ignore"):
                rates = np.logspace(-grid[1], -grid[0], grid[2])
    else:
        rates = np.array([args.time if args.time is not None else 1.0])
    if not np.all(np.isfinite(rates)) or np.any(rates <= 0):
        raise ValueError("Transition rates must be finite and positive")
    stems = [f".{args.prefix}{i + 1}" if len(paths) > 1 else "" for i in range(len(paths))]
    sfxs = [".log", ".Q", ".ids"] + [f"{s}{x}" for s in stems for x in (".path", ".P")]
    if len(paths) > 1:
        sfxs.append(".plist")
    stale = [f"{s}.prob" for s in stems]
    if args.save_posteriors:
        sfxs += stale
    stale.append(".date")
    if args.dating:
        sfxs.append(".date")
    if len(paths) == 1:
        stale.append(".plist")
    inputs = [
        args.filelist,
        args.pfilelist,
        args.qfile,
        q_ids,
        args.map,
        args.date_samples,
        *pfiles,
    ] + [
        f"{p}{s}"
        for p in paths
        for s in ((".bca", ".ids", ".win", ".blk") if args.medians else (".bca", ".ids", ".win"))
    ]
    stats = dict(
        samples=len(ids),
        windows=len(counts),
        ancestries=K,
        threads=args.threads,
        decoding="Viterbi" if args.viterbi else "posterior",
        ensemble=("Viterbi plurality" if args.viterbi else "mean posterior")
        if len(rates) > 1
        else None,
        emission_weight=ew,
    )
    print(f"Data size: {len(ids):,} samples, {len(counts):,} windows, {K:,} ancestries", flush=True)
    offset, data, P, chroms, spacing = 0, [], [], [], []
    dist, gmap = None, None
    if use_alpha:
        stats["alpha"] = rates.tolist()
        print("Transitions: constant per window", flush=True)
    elif args.map is not None:
        from hapla.maps import distances, readMap

        gmap, dist = readMap(args.map), []
        stats.update(map=str(args.map), distance_unit="Morgans")
        print("Distance: Morgans (genetic map)", flush=True)
    else:
        from hapla.maps import physicalDistances

        dist = []
        stats["distance_unit"] = "Morgans (1 cM/Mb)"
        print("Distance: Morgans (1 cM/Mb physical)", flush=True)
    stats["files"] = []
    with ExitStack() as stack:
        out = stageOutputs(stack, args.out, sfxs, inputs, stale=stale)
        for pfx, pfile, W, rows in zip(paths, pfiles, sizes, meta):
            W = int(W)
            k = counts[offset : offset + W]
            offset += W
            mapped, _ = readData([pfx], k, [W], len(ids), freq=False)
            Z, c, obs = mapped[0]
            regions, use = readWindows(rows, k, args)
            if args.dating:
                chroms.append([rows[beg][0] for beg, _ in regions])
            if auto:
                from hapla.weight import gaps

                spacing.append(gaps(rows, regions))
            if dist is not None:
                dist.append(
                    distances(rows, regions, gmap)
                    if gmap is not None
                    else physicalDistances(rows, regions)
                )
            size = batchSize(N, W, regions, K, len(rates), args, decode=fixed)
            data.append((Z, c, use, regions, size))
            P.append(readP(pfile, c, K))
            stats["files"].append(
                dict(
                    input=str(pfx),
                    windows=W,
                    chains=len(regions),
                    batch_haplotypes=size,
                    excluded_windows=int(W - use.sum()),
                    missing_assignments=int((N - obs).sum()) if obs is not None else 0,
                )
            )
        del gmap, rows, meta, mapped, obs
        if args.dating and args.date_jackknife:
            from hapla.maps import chromosome

            if len({chromosome(c) for cs in chroms for c in cs}) < 3:
                raise ValueError("Date jackknife requires at least three chromosomes")
        printMissing(sum(row["missing_assignments"] for row in stats["files"]), N * len(counts))
        last = None  # latest weight fit, reused for dating
        # Fits before dating use a pilot time; otherwise the requested transitions
        rate0 = np.array([weight.PILOT]) if args.dating else rates
        # Large cohorts fit the weight and/or date on an even spread of individuals
        sub_w = auto and len(ids) > weight.SUBSET
        sub_d = args.dating and not args.date_samples and len(ids) > weight.SUBSET
        dataS, QS, idsS = data, Q, ids
        if sub_w or sub_d:
            dataS, QS, idsS = subset(data, Q, ids, weight.SUBSET, len(rate0), args)
            stats["subset_samples"] = len(idsS)
            kind = (
                "Weight and date" if (sub_w and sub_d) else ("Emission weight" if sub_w else "Date")
            )
            print(f"{kind} from {len(idsS):,} of {len(ids):,} samples.", flush=True)
        dataW, QW = (dataS, QS) if sub_w else (data, Q)
        dataD, QD_in, idsD = (dataS, QS, idsS) if sub_d else (data, Q, ids)
        if auto:

            def fitted(w, iters):
                return (P, QW) if fixed else refine(dataW, P, QW, rate0, args, dist, w, iters)[:2]

            L = weight.horizon(spacing)
            ew, stats["weight_estimate"], last = weight.estimate(
                dataW, P, QW, rate0, dist, args, L, fitted
            )
            if sub_w != sub_d:
                last = None
            stats["emission_weight"] = ew
        if args.dating:
            from hapla.dating import fit, writeDate

            # Reuse step-2 weight fit at the pilot time when available on the same sample set
            if not fixed:
                stats["pilot_generations"] = weight.PILOT
            if fixed:
                PD, QD = P, QD_in
            elif last is not None:
                PD, QD = last
            else:
                mode = "Regularized Baum-Welch" if args.regularized else "Baum-Welch"
                print(f"\n{mode} before dating:", flush=True)
                PD, QD, _ = refine(dataD, P, QD_in, rate0, args, dist, ew)
            print(f"\nDating with {'supplied' if fixed else 'refined'} P/Q:", flush=True)
            with TemporaryDirectory(prefix="hapla-date-") as tmp:
                PW = PD if ew == 1.0 else [p**ew for p in PD]
                stats["dating"] = fit(dataD, PW, QD, chroms, idsD, dist, args, tmp)
            del PD, QD, PW
            rates = np.array([stats["dating"]["generations"]])
            writeDate(out[".date"], stats["dating"])
        dataS = QS = idsS = dataW = QW = dataD = QD_in = idsD = last = None  # release before refit
        if not use_alpha:
            stats["generations"] = float(rates[0])
        if fixed:
            stats["fit"] = dict(mode="fixed", iterations=0, stop="fixed_model")
            print("\nFixed model.", flush=True)
        else:
            mode = "Regularized Baum-Welch" if args.regularized else "Baum-Welch"
            print(f"\n{mode}:", flush=True)
            P, Q, stats["fit"] = refine(data, P, Q, rates, args, dist, ew)
        writeMatrix(out[".Q"], Q)
        out[".ids"].write_text("".join(f"{x}\n" for x in ids), encoding="utf-8")
        if len(paths) > 1:
            pfx = resolveOutput(args.out)
            out[".plist"].write_text("".join(f"{pfx}{s}.P\n" for s in stems), encoding="utf-8")
        mode = "Viterbi" if args.viterbi else ("Mean posterior" if len(rates) > 1 else "Posterior")
        print(f"\n{mode} decoding:", flush=True)
        for index, (pfx, stem, (Z, c, use, regions, _), p) in enumerate(zip(paths, stems, data, P)):
            start = perf_counter()
            row = stats["files"][index]
            size = batchSize(N, len(Z), regions, K, len(rates), args, decode=True)
            row["batch_haplotypes"] = size
            likes = None
            if args.medians:
                pth = Path(f"{pfx}.blk")
                with pth.open("rb") as src:
                    readHeader(src)
                length = int(np.sum(np.diff(c) ** 2))
                if pth.stat().st_size != len(MAGIC) + 4 * length:
                    raise ValueError("Median likelihood payload does not match the windows")
                likes = (
                    np.memmap(pth, mode="r", dtype=np.float32, offset=len(MAGIC), shape=(length,))
                    if length
                    else np.empty(0, np.float32)
                )
            table = cy.emissionTable(p, c, K, likes)
            if ew != 1.0:
                table *= ew
            writeMatrix(out[f"{stem}.P"], p.reshape(-1, K))
            row.update(
                decode(
                    Z,
                    table,
                    Q,
                    c,
                    use,
                    regions,
                    size,
                    rates,
                    args,
                    out[f"{stem}.path"],
                    out.get(f"{stem}.prob"),
                    dist[index] if dist is not None else None,
                )
            )
            row["seconds"] = perf_counter() - start
            label = (
                f"File {index + 1:,}/{len(paths):,} decoded."
                if len(paths) > 1
                else "Decoding complete."
            )
            printTiming(label, row["seconds"])
            del table, likes
        stats["elapsed_seconds"] = perf_counter() - tick
        writeLog(out, "local", args, stats)
        commitOutputs(args.out, out, stale=stale)
    printDone(args.out, out, stats["elapsed_seconds"])
    return stats
