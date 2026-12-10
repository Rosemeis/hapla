"""Stream phased GT through exact packed haplotype clustering on CPU workers."""

__author__ = "Jonas Meisner"

import sys
from collections import deque
from contextlib import ExitStack
from copy import copy
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import local
from time import perf_counter

from hapla.runtime import (
    batchSize,
    blasThreads,
    checkOutputs,
    commitOutputs,
    configureThreads,
    openReader,
    printDone,
    printHeader,
    printMissing,
    resolveOutput,
    runBatches,
    stageOutputs,
    threadPlan,
    writeLog,
)

_WORKER = local()
_LITTLE = sys.byteorder == "little"


### Reuse one native clustering workspace per worker thread
def workerScratch():
    sc = getattr(_WORKER, "scratch", None)
    if sc is None:
        from hapla import packed_cy

        sc = _WORKER.scratch = packed_cy.ClusterScratch()
    return sc


### Reuse one PLINK dosage staging buffer per worker thread
def workerBed(row_bytes):
    buf = getattr(_WORKER, "bed", None)
    if buf is None or buf.shape[1] != row_bytes:
        import numpy as np

        buf = _WORKER.bed = np.empty((255, row_bytes), dtype=np.uint8)
    return buf


### Validate clustering and input limits before allocating buffers
def checkArgs(args):
    if args.vcf is None or not Path(args.vcf).is_file():
        raise ValueError("Provide an existing phased VCF/BCF with --bcf or --vcf")
    if (
        sum(value is not None for value in (args.size, args.length, args.windows)) + args.adaptive
        != 1
    ):
        raise ValueError("Select exactly one of --size, --length, --windows, or --adaptive")
    if args.windows is not None and not Path(args.windows).is_file():
        raise ValueError(f"Window-start file does not exist: {args.windows}")
    if args.size is not None and args.size < 1:
        raise ValueError("--size must be positive")
    if args.length is not None and args.length < 1:
        raise ValueError("--length must be positive")
    if args.step is not None and (args.size is None or not 1 <= args.step <= args.size):
        raise ValueError("--step requires --size and must lie between 1 and the window size")
    if not 0 <= args.lmbda < 1:
        raise ValueError("--lmbda must be in [0, 1)")
    if not 0 <= args.min_freq < 1:
        raise ValueError("--min-freq must be in [0, 1)")
    if args.min_mac < 1:
        raise ValueError("--min-mac must be positive")
    if not 1 <= args.max_clusters <= 255:
        raise ValueError(
            "--max-clusters must be between 1 and 255. Byte 255 is reserved for missing"
        )
    if not 1 <= args.max_iterations <= 2**31 - 1:
        raise ValueError("--max-iterations must be between 1 and 2147483647")
    if args.buffer_mb < 1 or args.batch_windows < 1:
        raise ValueError("--buffer-mb and --batch-windows must be positive")
    if args.tail != "include" and args.size is None:
        raise ValueError("--tail drop requires --size")
    if args.adaptive:
        args.min_size = 8 if args.min_size is None else args.min_size
        args.max_size = 64 if args.max_size is None else args.max_size
        args.max_length = 100000 if args.max_length is None else args.max_length
        if not 1 <= args.min_size <= args.max_size or args.max_length < 1:
            raise ValueError(
                "Adaptive bounds require 1 <= --min-size <= --max-size and positive --max-length"
            )
        if args.map is not None:
            if args.map == "":
                raise ValueError("Genetic map path must not be empty")
            args.max_cm = 0.1 if args.max_cm is None else args.max_cm
            from math import isfinite

            if not isfinite(args.max_cm) or args.max_cm <= 0:
                raise ValueError("--max-cm must be finite and positive")
        elif args.max_cm is not None:
            raise ValueError("--max-cm requires --map")
    elif any(
        value is not None
        for value in (args.min_size, args.max_size, args.max_length, args.map, args.max_cm)
    ):
        raise ValueError("Adaptive size, span, and map options require --adaptive")


### Choose fitted medians or smaller pieces by complete-data coding cost
def adaptiveFit(meta, G, missing, opt, minimum, pos, scratch=None):
    from hapla import packed_cy

    if scratch is None:
        scratch = workerScratch()
    native = ("cython_function_or_method", "builtin_function_or_method")
    if all(
        type(fn).__name__ in native
        for fn in (
            packed_cy.windowCost,
            packed_cy.fitWindow,
            packed_cy.packWindow,
            packed_cy.observedWindow,
        )
    ):
        return packed_cy.adaptiveCluster(meta, G, missing, pos, minimum, scratch=scratch, **opt)

    fits = 0
    packed = packed_cy.packWindow(G, missing)

    def fit(beg, end):
        nonlocal fits
        B = end - beg
        x = G[beg:end]
        obs = packed_cy.observedWindow(packed[1], beg, end) if missing else x.shape[1]
        res = None
        cost = lost = float("inf")
        if not 0 < obs < opt["min_mac"]:
            res = packed_cy.fitWindow(
                x, missing=obs < x.shape[1], packed=packed, offset=beg, scratch=scratch, **opt
            )
            fits += 1
            cost, lost = packed_cy.windowCost(
                x, res["labels"], res["medians"], res["counts"], res["sizes"]
            )
            res["window"] = (meta[0] + beg, meta[1], int(pos[beg]), int(pos[end - 1]), B)

            # A single exact pattern cannot benefit from another dictionary
            if obs == x.shape[1] and res["stats"]["exact"] and res["stats"]["K"] == 1:
                return cost, lost, [res]
        if B >= 2 * minimum:
            mid = beg + B // 2
            lc, ll, left = fit(beg, mid)
            rc, rl, right = fit(mid, end)
            if left and right and (res is None or (cost, lost) > (lc + rc, ll + rl)):
                return lc + rc, ll + rl, left + right
        return cost, lost, [res] if res is not None else []

    cost, lost, out = fit(0, len(G))
    if not out:
        raise ValueError("Minimum cluster count exceeds the observed haplotypes in this window")
    return cost, lost, out, fits


### Acquire a reusable array from a thread-safe pool with at least rows leading entries
def _acquireBuf(pool, rows, cols, dtype):
    import numpy as np

    buf = None
    if pool is not None:
        try:
            buf = pool.pop()
        except IndexError:
            buf = None
    if buf is None or buf.shape[0] < rows:
        shape = (rows,) if cols is None else (rows, cols)
        buf = np.empty(shape, dtype=dtype)
    return buf


### Copy arr[b0:b1] into a pooled buffer when parallel, or return a zero-copy view
def _copySlice(arr, b0, b1, copy_block, pool):
    import numpy as np

    view = arr[b0:b1]
    if not copy_block:
        return view, None
    if pool is None:
        return view.copy(), None
    cols = None if arr.ndim == 1 else arr.shape[1]
    dst = _acquireBuf(pool, b1 - b0, cols, arr.dtype)
    block = dst[: b1 - b0]
    np.copyto(block, view)
    return block, dst


### Format PLINK .bim lines for one window's clusters
def _formatBim(chrom, beg, B, K, w):
    pre = f"{chrom}\t{chrom}_W{w}_K"
    suf = f"_B{B}\t0\t{beg}\tK\t0\n"
    return "".join([f"{pre}{k}{suf}" for k in range(1, K + 1)])


### Pack contiguous fixed SNP windows into one shared slice per batch
def fixedBatches(buf, size, step, tail, count, *, copy_block=True, pool=None):
    import numpy as np

    from hapla.windows import advanceBuffer, fillBuffer

    step = size if step is None else step
    chroms, pos_arr, rid_arr, miss_arr, G_arr = (
        buf["chroms"],
        buf["pos"],
        buf["rid"],
        buf["miss"],
        buf["G"],
    )
    covered, w_num = 0, 1

    while fillBuffer(buf, size):
        b0 = b1 = cur = buf["beg"]
        cur_idx, end, eof = buf["idx"], buf["end"], buf["eof"]
        adv, w_start, specs = 0, w_num, []

        while len(specs) < count and cur < end:
            avail = end - cur
            if specs and avail < size and not eof:
                break
            r0 = int(rid_arr[cur])
            n_chr = (
                avail
                if int(rid_arr[end - 1]) == r0
                else int(np.searchsorted(rid_arr[cur:end], r0, side="right"))
            )
            if n_chr >= size:
                s0 = cur - b0
                meta = (cur_idx, chroms[r0], int(pos_arr[cur]), int(pos_arr[cur + size - 1]), size)
                specs.append((meta, s0, s0 + size))
                b1 = max(b1, cur + size)
                covered = cur_idx + size
                cur += step
                cur_idx += step
                adv += step
                w_num += 1
            else:
                if n_chr == avail and not eof:
                    break
                if tail == "include" and cur_idx + n_chr > covered:
                    s0 = cur - b0
                    meta = (
                        cur_idx,
                        chroms[r0],
                        int(pos_arr[cur]),
                        int(pos_arr[cur + n_chr - 1]),
                        n_chr,
                    )
                    specs.append((meta, s0, s0 + n_chr))
                    b1 = max(b1, cur + n_chr)
                    w_num += 1
                cur += n_chr
                cur_idx += n_chr
                adv += n_chr

        if specs:
            block, dst = _copySlice(G_arr, b0, b1, copy_block, pool)
            miss_block = miss_arr[b0:b1]
            miss_flags = (
                [bool(miss_block[s0:s1].any()) for _, s0, s1 in specs]
                if bool(miss_block.any())
                else None
            )
            yield block.nbytes, w_start, block, dst, specs, miss_flags, None, None
        advanceBuffer(buf, adv)


### Pack contiguous adaptive search blocks into one shared slice per batch
def adaptiveBatches(
    buf, size, length, data, cm, count, *, copy_block=True, pool=None, pos_pool=None
):
    import numpy as np

    from hapla.maps import chromosome
    from hapla.windows import advanceBuffer, fillBuffer

    chroms, pos_arr, rid_arr, miss_arr, G_arr = (
        buf["chroms"],
        buf["pos"],
        buf["rid"],
        buf["miss"],
        buf["G"],
    )
    prev = None

    while fillBuffer(buf, size):
        b0 = cur = buf["beg"]
        cur_idx, end, eof, specs = buf["idx"], buf["end"], buf["eof"], []

        while len(specs) < count and cur < end:
            avail = end - cur
            if specs and avail < size and not eof:
                break
            r0 = int(rid_arr[cur])
            n_chr = (
                avail
                if int(rid_arr[end - 1]) == r0
                else int(np.searchsorted(rid_arr[cur:end], r0, side="right"))
            )
            n = min(size, n_chr)
            pos_v = pos_arr[cur : cur + n]
            n = int(np.searchsorted(pos_v, int(pos_v[0]) + length, side="right"))
            if data is not None:
                chrom = chromosome(chroms[r0])
                if chrom not in data:
                    raise ValueError(f"Chromosome {chrom} is absent from the genetic map")
                if chrom != prev:
                    # Interpolation otherwise copies the entire strided map for every block
                    bp, cm_pos = (np.ascontiguousarray(data[chrom][:, i]) for i in (0, 1))
                    prev = chrom
                if pos_v[0] < bp[0] or pos_v[n - 1] > bp[-1]:
                    raise ValueError(
                        f"Variant coordinates on chromosome {chrom} exceed map coverage"
                    )
                x = np.interp(pos_v[:n], bp, cm_pos)
                n = int(np.searchsorted(x, x[0] + cm, side="right"))
            s0 = cur - b0
            meta = (cur_idx, chroms[r0], int(pos_arr[cur]), int(pos_arr[cur + n - 1]), n)
            specs.append((meta, s0, s0 + n))
            cur += n
            cur_idx += n

        b1 = cur
        block, dst = _copySlice(G_arr, b0, b1, copy_block, pool)
        pos_block, pos_dst = _copySlice(pos_arr, b0, b1, copy_block, pos_pool)
        miss_block = miss_arr[b0:b1]
        miss_flags = (
            [bool(miss_block[s0:s1].any()) for _, s0, s1 in specs]
            if bool(miss_block.any())
            else None
        )
        yield (
            block.nbytes + pos_block.nbytes,
            0,
            block,
            dst,
            specs,
            miss_flags,
            pos_block,
            pos_dst,
        )
        advanceBuffer(buf, b1 - b0)


### Wrap single variable-width windows into the pooled batch tuple layout
def singleBatches(windows):
    for w_num, (meta, G, miss) in enumerate(windows, 1):
        yield G.nbytes, w_num, G, None, [(meta, 0, meta[4])], [True] if miss else None, None, None


### Fit a contiguous batch into pooled output buffers and formatted text chunks
def fitBatch(
    item,
    opt,
    medians,
    missing,
    minimum=None,
    plink=False,
    block_pool=None,
    pos_pool=None,
    z_pool=None,
):
    import numpy as np

    from hapla import packed_cy

    _, w_start, block, dst, specs, miss_flags, pos_block, pos_dst = item
    H = block.shape[1]
    sc = workerScratch()
    bed_tmp = workerBed(((H >> 1) + 3) >> 2) if plink else None
    win_parts, fit_key_buf = [], bytearray()
    bcm_buf = bytearray() if medians else None
    blk_buf = bytearray() if medians else None
    wix_parts = [] if medians else None
    bed_buf = bytearray() if plink else None
    n_win = n_clus = n_miss = n_all_miss = n_cap = n_exact = n_fits = max_B = 0
    min_B = 1 << 30
    z_raw = None

    try:
        if minimum is None:
            W_b = len(specs)
            z_raw = _acquireBuf(z_pool, W_b, H, np.uint8) if z_pool is not None else None
            z_buf = np.empty((W_b, H), dtype=np.uint8) if z_raw is None else z_raw[:W_b]
            bim_parts = [] if plink else None
            for i, (meta, s0, s1) in enumerate(specs):
                idx, chrom, beg, end, B = meta
                miss = False if miss_flags is None else miss_flags[i]
                try:
                    if miss and missing == "error":
                        raise ValueError("Missing GT encountered with --missing error")
                    K, win_miss, capped, exact, R, C, sizes = packed_cy.fitWindowInto(
                        block[s0:s1], z_buf[i], missing=miss, scratch=sc, **opt
                    )
                except (ValueError, RuntimeError) as err:
                    cls = RuntimeError if isinstance(err, RuntimeError) else ValueError
                    raise cls(f"{chrom}:{beg}-{end}: {err}") from err
                h = sha256(R)
                h.update(C if _LITTLE else C.astype("<u8", copy=False))
                h.update(sizes if _LITTLE else sizes.astype("<u8", copy=False))
                fit_key_buf += int(idx).to_bytes(8, "little")
                fit_key_buf += h.digest()
                n_win += 1
                n_clus += K
                n_miss += win_miss
                n_all_miss += K == 0
                n_cap += capped
                n_exact += exact
                win_parts.append(f"{chrom}\t{beg}\t{end}\t{end - beg}\t{B}\t{K}\n")
                if medians:
                    if K:
                        bcm_buf += memoryview(R).cast("B")
                        blk_buf += memoryview(packed_cy.likelihoods(R, C, sizes)).cast("B")
                    wix_parts.append(f"{idx}\n")
                if plink and K:
                    packed_cy.plinkWindowInto(z_buf[i], K, bed_tmp[:K], missing=(win_miss > 0))
                    bed_buf += memoryview(bed_tmp[:K]).cast("B")
                    bim_parts.append(_formatBim(chrom, beg, B, K, w_start + i))
            bim_data = "".join(bim_parts) if plink and bim_parts else None
        else:
            z_buf = bytearray()
            bim_data = [] if plink else None
            for i, (meta, s0, s1) in enumerate(specs):
                miss = False if miss_flags is None else miss_flags[i]
                try:
                    if miss and missing == "error":
                        raise ValueError("Missing GT encountered with --missing error")
                    _, _, results, fits = adaptiveFit(
                        meta, block[s0:s1], miss, opt, minimum, pos_block[s0:s1], scratch=sc
                    )
                except (ValueError, RuntimeError) as err:
                    _, chrom, beg, end, _ = meta
                    cls = RuntimeError if isinstance(err, RuntimeError) else ValueError
                    raise cls(f"{chrom}:{beg}-{end}: {err}") from err
                n_fits += fits
                for res in results:
                    idx, chrom, beg, end, B = res["window"]
                    info = res["stats"]
                    K, win_miss = info["K"], info["missing"]
                    R, C, sizes = res["medians"], res["counts"], res["sizes"]
                    h = sha256(R)
                    h.update(C if _LITTLE else C.astype("<u8", copy=False))
                    h.update(sizes if _LITTLE else sizes.astype("<u8", copy=False))
                    fit_key_buf += int(idx).to_bytes(8, "little")
                    fit_key_buf += h.digest()
                    z_buf += memoryview(res["labels"]).cast("B")
                    n_win += 1
                    n_clus += K
                    n_miss += win_miss
                    n_all_miss += K == 0
                    n_cap += info["capped"]
                    n_exact += info["exact"]
                    min_B, max_B = min(min_B, B), max(max_B, B)
                    win_parts.append(f"{chrom}\t{beg}\t{end}\t{end - beg}\t{B}\t{K}\n")
                    if medians:
                        if K:
                            bcm_buf += memoryview(R).cast("B")
                            blk_buf += memoryview(packed_cy.likelihoods(R, C, sizes)).cast("B")
                        wix_parts.append(f"{idx}\n")
                    if plink:
                        if K:
                            packed_cy.plinkWindowInto(
                                res["labels"], K, bed_tmp[:K], missing=(win_miss > 0)
                            )
                            bed_buf += memoryview(bed_tmp[:K]).cast("B")
                        bim_data.append((chrom, beg, B, K))
    finally:
        if block_pool is not None and dst is not None:
            block_pool.append(dst)
        if pos_pool is not None and pos_dst is not None:
            pos_pool.append(pos_dst)

    counts = (n_win, n_clus, n_miss, n_all_miss, n_cap, n_exact, n_fits, min_B, max_B)
    win_bytes = "".join(win_parts).encode("utf-8")
    wix_bytes = "".join(wix_parts).encode("utf-8") if medians else None
    return (
        (
            counts,
            z_buf,
            z_raw,
            win_bytes,
            fit_key_buf,
            bcm_buf,
            blk_buf,
            wix_bytes,
            bed_buf,
            bim_data,
        ),
    )


### Validate paired inputs and run each file with the full thread budget
def main(args):
    if not args.vcf:
        raise ValueError("Provide an existing phased VCF/BCF with --bcf or --vcf")
    if not args.prefix or "/" in args.prefix:
        raise ValueError("Output chromosome prefix must be a filename component")
    n = len(args.vcf)
    out = args.out
    if out is None:
        out = ["hapla.cluster"] if n == 1 else [Path(p).name for p in args.vcf]
        for sfx in (".gz", ".bgz", ".bcf", ".vcf"):
            out = [p.removesuffix(sfx) for p in out]
    elif len(out) == 1 and n > 1:
        resolveOutput(out[0])
        out = [f"{out[0]}.{args.prefix}{i}" for i in range(1, n + 1)]
    if len(out) != n:
        raise ValueError(
            "--out requires one shared prefix or one per VCF/BCF input. "
            "Input and output counts differ"
        )
    if args.windows is not None and len(args.windows) != n:
        raise ValueError(
            "--windows requires one file per VCF/BCF input. Input and window counts differ"
        )
    if len({resolveOutput(p) for p in out}) != n:
        raise ValueError("Output prefixes must be distinct")
    jobs = []
    for pth, pfx, win in zip(args.vcf, out, args.windows or [None] * n):
        cur = copy(args)
        cur.vcf, cur.out, cur.windows = pth, pfx, win
        checkArgs(cur)
        jobs.append(cur)
    nt, nio = threadPlan(args.threads, args.io_threads)
    configureThreads(1)
    from hapla.formats import outputSuffixes

    blasThreads(1)

    # Check every output against all inputs before reading maps or opening inputs
    inputs = [*args.vcf, *(args.windows or []), args.map]
    sfxs = outputSuffixes(args.medians, args.plink)
    for cur in jobs:
        checkOutputs(cur.out, sfxs, inputs)
    if args.map is not None:
        from hapla.maps import readMap

        data = readMap(args.map)
    else:
        data = None
    printHeader("cluster", jobs[0])
    stats = []
    for i, cur in enumerate(jobs, 1):
        if n > 1:
            print(("\n" if i > 1 else "") + f"File {i}/{n}: {cur.vcf}", flush=True)
        try:
            stats.append(clusterFile(cur, nt, nio, data, inputs))
        except (ValueError, OSError, RuntimeError) as err:
            if n == 1:
                raise
            cls = (
                OSError
                if isinstance(err, OSError)
                else RuntimeError
                if isinstance(err, RuntimeError)
                else ValueError
            )
            raise cls(f"{cur.vcf}: {err}") from err
    return stats[0] if n == 1 else stats


### Cluster bounded batches and publish one complete output set
def clusterFile(args, nt, nio, data, inputs):
    from hapla.formats import openOutputs, outputSuffixes
    from hapla.identity import writeIdentity
    from hapla.windows import createBuffer, physicalWindows, predefinedWindows, readStarts

    # Prepare options and output statistics
    start = perf_counter()
    mem = args.buffer_mb * 1024**2
    idx = readStarts(args.windows) if args.windows is not None else None
    opt = dict(
        alpha=args.lmbda,
        min_freq=args.min_freq,
        min_mac=args.min_mac,
        K_max=args.max_clusters,
        n_iter=args.max_iterations,
    )
    stats = dict(
        input=args.vcf,
        windows=0,
        clusters=0,
        missing_assignments=0,
        all_missing_windows=0,
        capped_windows=0,
        exact_windows=0,
    )
    if args.adaptive:
        stats.update(candidate_fits=0, smallest_window=args.max_size, largest_window=0)
    par = args.threads > 1
    with ExitStack() as stack:
        src, stats["diagnostics"] = openReader(stack, args.vcf, nio)
        print(f"Samples: {len(src.samples):,}\nClustering windows.", flush=True)
        out = stageOutputs(stack, args.out, outputSuffixes(args.medians, args.plink), inputs=inputs)
        buf = createBuffer(src.readInto, src.samples, src.contigs, mem // 4)

        # Select window boundaries and leave room for all workers
        block_pool = deque() if par else None
        pos_pool = deque() if (par and args.adaptive) else None
        z_pool = deque() if not args.adaptive else None
        if args.adaptive:
            n = batchSize(
                args.max_size * (2 * len(src.samples) + 8),
                args.batch_windows,
                mem // 4,
                mem // 2,
                nt,
            )
            jobs = adaptiveBatches(
                buf,
                args.max_size,
                args.max_length,
                data,
                args.max_cm,
                n,
                copy_block=par,
                pool=block_pool,
                pos_pool=pos_pool,
            )
        elif args.size is not None:
            n = batchSize(
                args.size * 2 * len(src.samples), args.batch_windows, mem // 4, mem // 2, nt
            )
            jobs = fixedBatches(
                buf, args.size, args.step, args.tail, n, copy_block=par, pool=block_pool
            )
        elif args.length is not None:
            n = 1
            jobs = singleBatches(physicalWindows(buf, args.length, copy=par))
        else:
            n = 1
            jobs = singleBatches(predefinedWindows(buf, idx, copy=par))
        digests = {}
        with ExitStack() as io:
            files = openOutputs(io, out, src.samples, args.duplicate_fid, hashes=digests)
            site_id, fit_key = sha256(), sha256()

            def sites(_):
                site_id.update(src.sites)
                if args.medians:
                    files[".sites"].write(src.sites)

            buf["sites"] = sites

            # Write pooled batches in input order while other workers continue fitting
            def write(res):
                (
                    counts,
                    z_buf,
                    z_raw,
                    win_bytes,
                    fit_key_bytes,
                    bcm_buf,
                    blk_buf,
                    wix_bytes,
                    bed_buf,
                    bim_data,
                ) = res
                n_win, n_clus, n_miss, n_all_miss, n_cap, n_exact, n_fits, min_B, max_B = counts
                w0 = stats["windows"]
                stats["windows"] = w0 + n_win
                stats["clusters"] += n_clus
                stats["missing_assignments"] += n_miss
                stats["all_missing_windows"] += n_all_miss
                stats["capped_windows"] += n_cap
                stats["exact_windows"] += n_exact
                if args.adaptive:
                    stats["candidate_fits"] += n_fits
                    stats["smallest_window"] = min(stats["smallest_window"], min_B)
                    stats["largest_window"] = max(stats["largest_window"], max_B)
                fit_key.update(fit_key_bytes)
                files[".bca"].write(memoryview(z_buf).cast("B"))
                if z_pool is not None and z_raw is not None:
                    z_pool.append(z_raw)
                files[".win"].write(win_bytes)
                if args.medians:
                    if bcm_buf:
                        files[".bcm"].write(bcm_buf)
                    if blk_buf:
                        files[".blk"].write(blk_buf)
                    files[".wix"].write(wix_bytes)
                if args.plink:
                    if bed_buf:
                        files[".bed"].write(bed_buf)
                    if bim_data:
                        if isinstance(bim_data, str):
                            files[".bim"].write(bim_data)
                        else:
                            parts = [
                                _formatBim(chrom, beg, B, K, w_idx)
                                for w_idx, (chrom, beg, B, K) in enumerate(bim_data, w0 + 1)
                                if K
                            ]
                            if parts:
                                files[".bim"].write("".join(parts))

            try:
                runBatches(
                    jobs,
                    partial(
                        fitBatch,
                        opt=opt,
                        medians=args.medians,
                        missing=args.missing,
                        minimum=args.min_size if args.adaptive else None,
                        plink=args.plink,
                        block_pool=block_pool,
                        pos_pool=pos_pool,
                        z_pool=z_pool,
                    ),
                    write,
                    workers=nt,
                    par=par,
                    b_buf=mem // 2,
                    size_of=lambda item: item[0],
                )
            finally:
                if block_pool is not None:
                    block_pool.clear()
                if pos_pool is not None:
                    pos_pool.clear()
                if z_pool is not None:
                    z_pool.clear()
                if not par:
                    _WORKER.scratch = None
                    _WORKER.bed = None
        if not stats["windows"]:
            raise ValueError("No windows were produced. Check the input and window/tail settings")
        key = sha256(site_id.digest() + fit_key.digest() + digests[".win"].digest())
        writeIdentity(out, key.hexdigest(), stats["windows"], stats["clusters"], hashes=digests)

        # Record run statistics and publish staged outputs
        stats.update(
            samples=len(src.samples),
            variants=buf["variants"],
            haplotypes=2 * len(src.samples),
            read_seconds=buf["time"],
            elapsed_seconds=perf_counter() - start,
            input_buffer_mib=mem / 1024**2,
            workers=nt,
            batch_windows=n,
            io_threads=nio,
            htslib_version=src.htslib_version,
        )
        writeLog(out, "cluster", args, stats)
        commitOutputs(args.out, out)
    print(
        f"Clustered {stats['variants']:,} variants into:\n"
        f"- {stats['windows']:,} windows\n"
        f"- {stats['clusters']:,} clusters",
        flush=True,
    )
    printMissing(stats["missing_assignments"], stats["windows"] * stats["haplotypes"])
    if stats["capped_windows"]:
        print(
            f"Cluster cap reached during growth: {stats['capped_windows']:,} windows.", flush=True
        )
    printDone(args.out, out, stats["elapsed_seconds"])
    return stats
