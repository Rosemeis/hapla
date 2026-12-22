"""Population structure from direct products of haplotype cluster labels."""

__author__ = "Jonas Meisner"

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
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


### Give constant cluster alleles zero standardization weight
def scale(p):
    import numpy as np

    v = 2.0 * p * (1.0 - p)
    if not np.any(v > 0):
        raise ValueError("Population structure requires variable cluster alleles")
    a = np.zeros_like(p)
    np.divide(1.0, np.sqrt(np.maximum(v, 0)), out=a, where=v > 0)
    return a


### Map assignments and count frequencies without expanding dosages
def readData(paths, k, sizes, N, *, freq=True, levels=None, var=None):
    import numpy as np

    from hapla import struct_cy as cy
    from hapla.formats import mapLabels

    if np.any((k < 0) | (k > 255)):
        raise ValueError("Population structure requires 0..255 clusters per window")
    if len(paths) != len(sizes) or sum(map(int, sizes)) != len(k):
        raise ValueError("Assignment file and window counts differ")
    if levels is not None and (levels.shape != k.shape or levels.dtype != np.uint8):
        raise ValueError("Observed category counts must be uint8, one per window")
    M = int(k.sum(dtype=np.int64))
    if var is not None and (not freq or var.shape != (M,) or var.dtype != np.float64):
        raise ValueError("Invalid dosage variation dimensions")
    data, beg, off = [], 0, 0
    p = np.empty(M) if freq else None
    for pfx, W in zip(paths, sizes):
        W = int(W)
        Z = mapLabels(pfx, W, N)
        c = np.r_[0, np.cumsum(k[beg : beg + W], dtype=np.int64)]
        end = off + c[-1]
        obs = np.empty(W, dtype=np.int64)
        cy.frequencies(
            Z,
            c,
            p[off:end] if freq else None,
            obs,
            levels[beg : beg + W] if levels is not None else None,
            var[off:end] if var is not None else None,
        )
        data.append((Z, c, obs if np.any(obs != 2 * N) else None))
        beg += W
        off = end
    return data, p


### Measure empirical dosage variation directly, including imputed haplotypes
def variation(data, p):
    import numpy as np

    from hapla import struct_cy as cy

    v, off = np.empty_like(p), 0
    for Z, c, _ in data:
        end = off + c[-1]
        cy.variation(Z, c, p[off:end], v[off:end])
        off = end
    if not np.any(v > 0):
        raise ValueError("Population structure requires positive empirical dosage variation")
    return v


### Keep whole windows within the target cluster block size
def blocks(data, chunk):
    import numpy as np

    off = 0
    for Z, c, obs in data:
        beg = 0
        while beg < len(Z):
            end = max(beg + 1, int(np.searchsorted(c, c[beg] + chunk, side="right")) - 1)
            yield (
                Z[beg:end],
                c[beg : end + 1] - c[beg],
                slice(off + c[beg], off + c[end]),
                None if obs is None else obs[beg:end],
            )
            beg = end
        off += c[-1]


### Apply X' to a random sketch or to X Q, keeping only one block in memory
def product(data, p, a, L, chunk, *, Q=None, rng=None, check=True):
    import numpy as np

    from hapla import struct_cy as cy

    H = np.zeros((data[0][0].shape[1] // 2, L), dtype=np.float64)
    buf = np.empty((min(len(p), max(chunk, 255)), L))
    shift = np.zeros(L)
    sums = None if Q is None else Q.sum(axis=0)
    for Z, c, s, obs in blocks(data, chunk):
        A = buf[: c[-1]]
        if Q is None:
            A[:] = rng.standard_normal(A.shape, dtype=np.float32)
            A *= a[s, None]
            shift += 2.0 * (p[s] @ A)
        else:
            cy.leftProduct(Z, c, p[s], a[s], Q, sums, A, obs, True, shift, check)
        cy.rightProduct(Z, c, A, H, p[s], obs, check)
    H -= shift
    return H


### Build a shared randomized subspace for PCA and ancestry initialization
def subspace(data, p, a, L, chunk, power, rng, *, check=True):
    import numpy as np

    Q, _ = np.linalg.qr(product(data, p, a, L, chunk, rng=rng, check=check), mode="reduced")
    shift = 0.0
    for _ in range(power):
        H = product(data, p, a, L, chunk, Q=np.ascontiguousarray(Q), check=False)
        H -= shift * Q
        Q, R = np.linalg.qr(H, mode="reduced")
        low = np.linalg.svd(R, compute_uv=False)[-1]
        if low > shift:
            shift = 0.5 * (low + shift)
    return np.ascontiguousarray(Q)


### Solve the small final PCA problem within the estimated subspace
def pca(data, p, K, chunk, power, seed, v=None, *, check=True):
    import numpy as np

    from hapla import admix_cy
    from hapla import struct_cy as cy

    a = scale(p)
    if v is None:
        v = variation(data, p)
        check = False
    a[v == 0] = 0
    energy = float(np.dot(v, a * a))
    if energy <= 0:
        raise ValueError("PCA requires positive empirical dosage variation")
    N, M = data[0][0].shape[1] // 2, len(p)
    L = min(max(K + 10, 20), N - 1, int(np.count_nonzero(a)))
    if not 1 <= K <= L:
        raise ValueError(
            "PCA components must fit the centered sample and variable-cluster dimensions"
        )
    Q = subspace(data, p, a, L, chunk, power, np.random.default_rng(seed), check=check)

    # Accumulate (X Q)' (X Q) without storing all cluster loadings
    T, sums = np.zeros((L, L)), Q.sum(axis=0)
    buf = np.empty((min(M, max(chunk, 255)), L))
    for Z, c, s, obs in blocks(data, chunk):
        A = buf[: c[-1]]
        cy.leftProduct(Z, c, p[s], a[s], Q, sums, A, obs, check=False)
        T += admix_cy.gramCol(A) if A.shape[1] <= 64 else A.T @ A
    vals, R = np.linalg.eigh(T)
    vals, R = vals[::-1], R[:, ::-1]
    tol = np.finfo(float).eps * max(M, N) * energy
    rank = int(np.count_nonzero(vals > tol))
    if K > rank:
        raise ValueError(f"Requested {K} PCs but the data support only {rank} nonzero components")
    V = np.ascontiguousarray(Q @ R[:, :K])
    S = np.sqrt(vals[:K])
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(K)])
    V *= signs
    return V, S, a


### Project standardized labels using fixed reference loadings
def project(data, p, U, vals, chunk, *, check=True):
    import numpy as np

    from hapla import struct_cy as cy

    if U.ndim != 2:
        raise ValueError("Reference frequency, loading, and eigenvalue dimensions differ")
    M, K = U.shape
    if p.shape != (M,) or vals.shape != (K,) or K < 1:
        raise ValueError("Reference frequency, loading, and eigenvalue dimensions differ")
    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        raise ValueError("Reference loadings and positive eigenvalues must be finite")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Reference frequencies must lie between zero and one")
    a = scale(p)
    V = np.zeros((data[0][0].shape[1] // 2, K))
    shift = np.zeros(K)
    inv = 1.0 / np.sqrt(vals * M)
    buf = np.empty((min(M, max(chunk, 255)), K))
    for Z, c, s, obs in blocks(data, chunk):
        A = buf[: c[-1]]
        np.multiply(a[s, None], inv, out=A)
        A *= U[s]
        shift += 2.0 * (p[s] @ A)
        cy.rightProduct(Z, c, A, V, p[s], obs, check)
    V -= shift
    return V


### Accumulate the exact categorical GRM via SIMD byte-IBS
def grm(data, p, chunk, center=True, tile=None, info=None, threads=1):
    import numpy as np

    from hapla import struct_cy as cy

    N = data[0][0].shape[1] // 2
    den = float(np.sum(p * (1.0 - p)))
    if den <= 0:
        raise ValueError("GRM estimation requires variable cluster alleles")
    G = np.zeros(N * (N + 1) // 2)
    M_acc = np.zeros(N, dtype=np.float64)
    P2_acc = np.zeros(1, dtype=np.float64)
    off = 0
    for Z, c, obs in data:
        end = off + c[-1]
        cy.gram(Z, c, p[off:end], G, threads, obs, M_acc, P2_acc)
        off = end
    cy.addGramRank1(G, M_acc, float(P2_acc[0]), threads)
    scale = cy.normalizeGram(G, den, N, center, threads)
    if info is not None:
        info.update(
            frequency_sum=den,
            normalization_denominator=2 * den,
            gower_scale=scale,
            centered=bool(center),
        )
    return G, den


### Stream optional loadings from the final sample vectors
def writeLoadings(pth, data, p, a, V, S, chunk, *, hasher=None, check=True):
    import numpy as np

    from hapla import struct_cy as cy

    sums = V.sum(axis=0)
    buf = np.empty((min(len(p), max(chunk, 255)), V.shape[1]))
    with Path(pth).open("wb", buffering=1024**2) as dst:
        for Z, c, s, obs in blocks(data, chunk):
            A = buf[: c[-1]]
            cy.leftProduct(Z, c, p[s], a[s], V, sums, A, obs, check=check)
            A /= S
            raw = cy.formatMatrix(A)
            if hasher is not None:
                hasher.update(raw)
            dst.write(raw)


### Write numeric PC columns directly, with optional sample identifiers
def writeVectors(pth, V, ids, raw, dup, label="PC"):
    import numpy as np

    from hapla import struct_cy as cy
    from hapla.formats import writeMatrix

    if raw:
        writeMatrix(pth, V)
        return
    V = np.ascontiguousarray(V, dtype=np.float64)
    formatted = cy.formatMatrix(V, b"\t").splitlines()
    header = "#FID\tIID\t" + "\t".join(f"{label}{k + 1}" for k in range(V.shape[1])) + "\n"
    with Path(pth).open("wb", buffering=1024**2) as dst:
        dst.write(header.encode())
        for name, line in zip(ids, formatted):
            fid = name if dup else "0"
            dst.write(f"{fid}\t{name}\t".encode() + line + b"\n")


### Run requested analyses with one mapped, validated input set
def main(args):
    hsm = args.hsm or args.hsm_svd is not None or args.hsm_groups is not None
    if (args.clusters is None) == (args.filelist is None):
        raise ValueError("Provide exactly one of --clusters or --filelist")
    if not args.grm and args.pca is None and args.projection is None and not hsm:
        raise ValueError("Select --grm, --pca, --projection, --hsm, --hsm-svd, or --hsm-groups")
    if args.grm_no_center and not args.grm:
        raise ValueError("--grm-no-center requires --grm")
    if hsm:
        if args.grm or args.pca is not None or args.projection is not None or args.loadings:
            raise ValueError("HSM is a separate analysis from PCA, GRM, and projection")
        if (
            (args.hsm_svd is not None and args.hsm_svd < 1)
            or (args.hsm_groups is not None and args.hsm_groups < 1)
            or args.hsm_matches < 1
            or args.hsm_gap < 1
        ):
            raise ValueError("Sharing components, groups, matches, and gap must be positive")
        if args.map == "":
            raise ValueError("Genetic map path must not be empty")
    elif args.map is not None or args.hsm_sqrt or args.hsm_matches != 32 or args.hsm_gap != 1000000:
        raise ValueError("Sharing options require --hsm, --hsm-svd, or --hsm-groups")
    if args.threads < 1 or args.chunk < 1 or args.power < 1 or args.seed < 0:
        raise ValueError(
            "Threads, chunk size, and power must be positive. Seed must be nonnegative"
        )
    if args.pca is not None and args.pca < 1:
        raise ValueError("PCA components must be positive")
    if args.loadings and args.pca is None:
        raise ValueError("--loadings requires --pca")
    if args.projection == "":
        raise ValueError("Projection prefix must not be empty")
    configureThreads(args.threads, blas=1)
    import numpy as np

    from hapla.formats import readMetadata, writeMatrix
    from hapla.identity import checkModel, featureKeys, writeModel

    blasThreads(1)
    start = perf_counter()
    printHeader("struct", args)
    print("Reading clusters.", flush=True)
    meta = [] if hsm else None
    paths, ids, k, sizes = readMetadata(args.clusters, args.filelist, meta=meta)
    if args.hsm_svd is not None and args.hsm_svd >= len(ids):
        raise ValueError("Sharing components must be between one and samples minus one")
    if args.hsm_groups is not None and args.hsm_groups >= len(ids):
        raise ValueError("Sharing groups must be between one and samples minus one")
    M = int(k.sum(dtype=np.int64))
    keys = (
        featureKeys(paths, k, sizes, threads=args.threads)
        if args.loadings or args.projection
        else None
    )
    if args.projection:
        checkModel(args.projection, keys, threads=args.threads)
    levels = np.empty(len(k), np.uint8) if args.grm or hsm else None
    v = np.empty(M, dtype=np.float64) if args.pca is not None else None
    data, p = readData(
        paths, k, sizes, len(ids), freq=args.grm or args.pca is not None, levels=levels, var=v
    )
    if v is not None and not np.any(v > 0):
        raise ValueError("Population structure requires positive empirical dosage variation")
    stats = dict(
        samples=len(ids),
        windows=len(k),
        clusters=M,
        threads=args.threads,
        missing_assignments=sum(int((2 * len(ids) - o).sum()) for _, _, o in data if o is not None),
        empty_windows=int(np.count_nonzero(k == 0)),
        read_seconds=perf_counter() - start,
    )
    print(f"Data size: {len(ids):,} samples, {len(k):,} windows, {M:,} clusters", flush=True)
    printMissing(stats["missing_assignments"], 2 * len(ids) * len(k))
    sfxs = [".log"]
    stale = (".load", ".freq", ".pca") if args.pca is not None else ()
    if args.grm:
        sfxs += [".grm.bin", ".grm.N.bin", ".grm.id"]
        stale += (".grm.meta.json",)
    if args.pca is not None:
        sfxs += [".vec", ".val"]
        if args.loadings:
            sfxs += [".load", ".freq", ".pca"]
    if args.projection is not None:
        sfxs += [".proj.vec"]
    if hsm:
        sfxs += [".hsm.cov"]
        stale = (
            ".hsm.json",
            ".hsm.grm.bin",
            ".hsm.grm.id",
            ".hsm.grm.N.bin",
            ".hsm.vec",
            ".hsm.val",
            ".hsm.grp",
        )
        if args.hsm:
            sfxs += [".hsm.grm.bin", ".hsm.grm.id"]
        if args.hsm_svd is not None:
            sfxs += [".hsm.vec", ".hsm.val"]
        if args.hsm_groups is not None:
            sfxs += [".hsm.grp"]
    inputs = [f"{pth}{s}" for pth in paths for s in (".bca", ".win", ".ids")]
    inputs += [args.filelist, args.map, *[f"{pth}.ref" for pth in paths]]
    if args.projection:
        inputs += [f"{args.projection}{s}" for s in (".freq", ".load", ".val", ".pca")]
    with ExitStack() as stack:
        out = stageOutputs(stack, args.out, sfxs, inputs, stale=stale)
        if hsm:
            from hapla import sharing
            from hapla.maps import readMap

            gmap = readMap(args.map) if args.map is not None else None
            print("\nComputing HSM.", flush=True)
            print(
                "Distance: Morgans (genetic map)"
                if gmap is not None
                else "Distance: Mb (physical distance proxy)",
                flush=True,
            )
            print(f"Transform: {'sqrt' if args.hsm_sqrt else 'linear'}", flush=True)
            with TemporaryDirectory(prefix="hapla-hsm-") as tmp:
                cache = None
                try:
                    cache, cov, info = sharing.build(
                        paths,
                        data,
                        levels,
                        ids,
                        tmp,
                        args.hsm_matches,
                        args.hsm_gap,
                        args.threads,
                        args.seed,
                        root=args.hsm_sqrt,
                        transpose=args.hsm_svd is not None or (args.hsm_groups or 0) > 1,
                        gmap=gmap,
                        meta=meta,
                    )
                    step = perf_counter()
                    mean, ss = sharing.moments(cache)
                    scale = (len(ids) - 1) / ss
                    info["normalization_seconds"] = perf_counter() - step
                    scores = None
                    if args.hsm:
                        step = perf_counter()
                        sharing.grm(out[".hsm.grm.bin"], cache, mean, ss, threads=args.threads)
                        with out[".hsm.grm.id"].open("w", encoding="utf-8") as dst:
                            dst.writelines(
                                f"{s if args.duplicate_fid else '0'}\t{s}\n" for s in ids
                            )
                        info["matrix_seconds"] = perf_counter() - step
                        printTiming("HSM matrix complete.", info["matrix_seconds"])
                    if args.hsm_svd is not None:
                        step = perf_counter()
                        K, extra = args.hsm_svd, 0
                        if (args.hsm_groups or 0) > 1:
                            # Reuse the decomposition only when both sketches are identical
                            r = min(max(args.hsm_groups, 10), 20, len(ids) - 1)
                            if min(max(K + 10, 20), len(ids) - 1) == min(r + 10, len(ids) - 1):
                                extra = r
                        cur = sharing.pca(cache, K, args.power, args.seed, extra=extra)
                        V, S = cur[:2]
                        scores = cur[2] if extra else None
                        writeVectors(out[".hsm.vec"], V, ids, args.raw, args.duplicate_fid, "HC")
                        writeMatrix(out[".hsm.val"], S * S * scale)
                        info["svd_seconds"] = perf_counter() - step
                        printTiming("HSM components complete.", info["svd_seconds"])
                    if args.hsm_groups is not None:
                        from hapla import grouping

                        step = perf_counter()
                        labels, gap, groups = grouping.fit(
                            cache,
                            args.hsm_groups,
                            args.power,
                            args.seed,
                            scores=scores,
                            mom=(mean, ss),
                        )
                        with out[".hsm.grp"].open("w", encoding="utf-8") as dst:
                            dst.write("#FID\tIID\tGROUP\tMARGIN\n")
                            for name, label, val in zip(ids, labels, gap):
                                dst.write(
                                    f"{name if args.duplicate_fid else '0'}\t{name}\t"
                                    f"{label + 1}\t{val:.10g}\n"
                                )
                        groups["seconds"] = perf_counter() - step
                        info["groups"] = groups
                        printTiming(
                            f"Grouping complete ({args.hsm_groups:,} groups).", groups["seconds"]
                        )
                        if not groups["converged"]:
                            print("Grouping iteration limit reached.", flush=True)
                finally:
                    cache = None
            with out[".hsm.cov"].open("w", encoding="utf-8") as dst:
                dst.write("#IID\tLENGTH\tFRACTION\n")
                for name, val in zip(ids, cov):
                    dst.write(f"{name}\t{val:.10g}\t{val / info['available_length']:.10g}\n")
            info.update(
                method="set-maximal cluster sharing",
                match_limit=args.hsm_matches,
                max_gap_bp=args.hsm_gap,
                profile_transform="sqrt" if args.hsm_sqrt else "linear",
                normalization="centered profile Gram, trace N-1",
                profile_sum_squares=ss,
                gower_scale=scale,
                matrix_exported=args.hsm,
                matrix_format="GCTA lower triangle, float32 LE" if args.hsm else None,
                snp_counts_available=False,
                components=args.hsm_svd,
                component_scaling="unit norm eigenvectors" if args.hsm_svd is not None else None,
                projection_supported=False,
            )
            stats["hsm"] = info
        if args.grm:
            tick = perf_counter()
            print("\nComputing GRM.", flush=True)

            # One represented categorical contrast per additional observed cluster allele
            count = int(np.maximum(levels.astype(np.int64) - 1, 0).sum())
            info = dict(
                count_unit="categorical contrasts",
                count=count,
                windows=len(k),
                polymorphic_windows=int(np.count_nonzero(levels > 1)),
                missingness="haplotype mean imputation",
                count_is_pairwise_observed=False,
            )
            G, _ = grm(data, p, args.chunk, not args.grm_no_center, info=info, threads=args.threads)
            fill = np.full(min(262144, len(G)), count, dtype="<f4")
            with out[".grm.bin"].open("wb") as dst, out[".grm.N.bin"].open("wb") as cnt:
                for beg in range(0, len(G), 262144):
                    n = min(262144, len(G) - beg)
                    dst.write(G[beg : beg + n].astype("<f4"))
                    cnt.write(fill[:n])
            with out[".grm.id"].open("w", encoding="utf-8") as dst:
                dst.writelines(f"{s if args.duplicate_fid else '0'}\t{s}\n" for s in ids)
            stats["grm"] = info
            stats["grm_seconds"] = perf_counter() - tick
            printTiming("GRM complete.", stats["grm_seconds"])
            del G
        if args.pca is not None:
            from hashlib import sha256

            tick = perf_counter()
            print(f"\nComputing {args.pca} principal components.", flush=True)
            V, S, a = pca(data, p, args.pca, args.chunk, args.power, args.seed, v, check=False)
            writeVectors(out[".vec"], V, ids, args.raw, args.duplicate_fid)
            h_val = sha256() if args.loadings else None
            writeMatrix(out[".val"], S * S / len(p), hasher=h_val)
            if args.loadings:
                h_load, h_freq = sha256(), sha256()
                writeLoadings(
                    out[".load"], data, p, a, V, S, args.chunk, hasher=h_load, check=False
                )
                writeMatrix(out[".freq"], p, hasher=h_freq)
                writeModel(out, keys, hashes={".val": h_val, ".load": h_load, ".freq": h_freq})
            stats["pca_seconds"] = perf_counter() - tick
            printTiming("PCA complete.", stats["pca_seconds"])
            del V, S, a
        if args.projection is not None:
            from hapla.formats import readMatrix

            tick = perf_counter()
            print("\nProjecting samples.", flush=True)
            vals = readMatrix(f"{args.projection}.val", ndmin=1)
            U = readMatrix(f"{args.projection}.load", ndmin=2)
            freq = readMatrix(f"{args.projection}.freq", ndmin=1)
            if len(freq) != M:
                raise ValueError("Number of clusters does not match the reference")
            V = project(data, freq, U, vals, args.chunk, check=False)
            writeVectors(out[".proj.vec"], V, ids, args.raw, args.duplicate_fid)
            stats["projection_seconds"] = perf_counter() - tick
            printTiming("Projection complete.", stats["projection_seconds"])
        stats["elapsed_seconds"] = perf_counter() - start
        writeLog(out, "struct", args, stats)
        commitOutputs(args.out, out, stale=stale)
    printDone(args.out, out, stats["elapsed_seconds"])
    return stats
