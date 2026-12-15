"""Stream phased GT through exact packed haplotype clustering on CPU workers."""

__author__ = "Jonas Meisner"

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
from functools import partial
from hashlib import sha256
from pathlib import Path
from queue import Empty, Full, Queue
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
    stageOutputs,
    threadPlan,
    writeLog,
)

_WORKER = threading.local()


### Reuse one native clustering workspace per worker thread
def workerScratch():
    sc = getattr(_WORKER, "scratch", None)
    if sc is None:
        from hapla import packed_cy

        sc = _WORKER.scratch = packed_cy.ClusterScratch()
    return sc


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


### Copy input only when the reader and workers run in parallel
def batchSlice(arr, b0, b1, pool):
    from hapla.windows import acquireBuffer

    view = arr[b0:b1]
    if pool is None:
        return view, None
    cols = None if arr.ndim == 1 else arr.shape[1]
    dst = acquireBuffer(pool, len(view), cols, arr.dtype)
    block = dst[: len(view)]
    block[:] = view
    return block, dst


### Pack windows and flag only batches with missing calls
def packBatch(buf, b0, b1, specs, pool, pos_pool=None, adaptive=False):
    block, dst = batchSlice(buf["G"], b0, b1, pool)
    size = block.nbytes
    pos = pos_dst = None
    if adaptive:
        pos, pos_dst = batchSlice(buf["pos"], b0, b1, pos_pool)
        size += pos.nbytes
    miss = buf["miss"][b0:b1]
    flags = [bool(miss[i:j].any()) for _, i, j in specs] if miss.any() else None
    return size, block, dst, specs, flags, pos, pos_dst


### Pack contiguous fixed SNP windows into one shared slice per batch
def fixedBatches(buf, size, step, tail, count, pool=None, *, fill=None):
    import numpy as np

    from hapla.windows import advanceBuffer, fillBuffer

    fill_fn = fillBuffer if fill is None else fill
    step = size if step is None else step
    chroms, pos_arr, rid_arr = buf["chroms"], buf["pos"], buf["rid"]
    cap = len(pos_arr)
    need = size if size > cap else min(cap, size + (count - 1) * step)
    covered = 0

    while fill_fn(buf, need):
        b0 = b1 = cur = buf["beg"]
        cur_idx, end, eof = buf["idx"], buf["end"], buf["eof"]
        specs = []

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
                cur += n_chr
                cur_idx += n_chr

        if specs:
            yield packBatch(buf, b0, b1, specs, pool)
        advanceBuffer(buf, cur - b0)


### Pack contiguous adaptive search blocks into one shared slice per batch
def adaptiveBatches(buf, size, length, data, cm, count, pool=None, pos_pool=None, *, fill=None):
    import numpy as np

    from hapla.maps import chromosome
    from hapla.windows import advanceBuffer, fillBuffer

    fill_fn = fillBuffer if fill is None else fill
    chroms, rid_arr = buf["chroms"], buf["rid"]
    cap = len(buf["pos"])
    need = size if size > cap else min(cap, size * count)
    prev = None

    while fill_fn(buf, need):
        pos_arr = buf["pos"]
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

        yield packBatch(buf, b0, cur, specs, pool, pos_pool, adaptive=True)
        advanceBuffer(buf, cur - b0)


### Pack contiguous physical-span windows into one shared slice per batch
def physicalBatches(buf, length, count, *, fill=None):
    import numpy as np

    from hapla.windows import _probeFull, advanceBuffer, chromosomeEnd, fillBuffer

    fill_fn = fillBuffer if fill is None else fill
    chroms, pos_arr, rid_arr = buf["chroms"], buf["pos"], buf["rid"]
    cap = len(pos_arr)

    while fill_fn(buf, 1):
        limit = int(pos_arr[buf["beg"]]) + length
        while True:
            end = chromosomeEnd(buf)
            pos = pos_arr[buf["beg"] : buf["beg"] + end]
            n = int(np.searchsorted(pos, limit, side="right"))
            if n < end or end < buf["end"] - buf["beg"] or buf["eof"]:
                break
            if buf["end"] - buf["beg"] == cap:
                nxt = _probeFull(buf)
                if nxt is None:
                    break
                if int(nxt[2][0]) != int(rid_arr[buf["beg"]]) or int(nxt[1][0]) > limit:
                    break
                raise ValueError("A window exceeds the input buffer. Increase --buffer-mb")
            fill_fn(buf, buf["end"] - buf["beg"] + 1)

        b0 = buf["beg"]
        r0 = int(rid_arr[b0])
        meta = (buf["idx"], chroms[r0], int(pos_arr[b0]), int(pos_arr[b0 + n - 1]), n)
        specs = [(meta, 0, n)]
        cur = b0 + n
        cur_idx = buf["idx"] + n
        buf_end, eof = buf["end"], buf["eof"]

        # Append further complete physical windows already resident in the input buffer
        while len(specs) < count and cur < buf_end:
            avail = buf_end - cur
            r0 = int(rid_arr[cur])
            n_chr = (
                avail
                if int(rid_arr[buf_end - 1]) == r0
                else int(np.searchsorted(rid_arr[cur:buf_end], r0, side="right"))
            )
            limit = int(pos_arr[cur]) + length
            wn = int(np.searchsorted(pos_arr[cur : cur + n_chr], limit, side="right"))
            if wn == n_chr and n_chr == avail and not eof:
                break
            s0 = cur - b0
            meta = (cur_idx, chroms[r0], int(pos_arr[cur]), int(pos_arr[cur + wn - 1]), wn)
            specs.append((meta, s0, s0 + wn))
            cur += wn
            cur_idx += wn

        yield packBatch(buf, b0, cur, specs, None)
        advanceBuffer(buf, cur - b0)


### Pack contiguous predefined windows into one shared slice per batch
def predefinedBatches(buf, idx, count, *, fill=None):
    from hapla.windows import _probeFull, advanceBuffer, chromosomeEnd, fillBuffer

    fill_fn = fillBuffer if fill is None else fill
    chroms, pos_arr, rid_arr = buf["chroms"], buf["pos"], buf["rid"]
    cap = len(pos_arr)
    p, total = 0, len(idx)

    while p < total:
        beg = idx[p]
        if not fill_fn(buf, 1):
            if p == total - 1 and beg == buf["idx"]:
                return  # Optional EOF sentinel
            raise ValueError("Window start index exceeds the genotype record count")
        if beg != buf["idx"]:
            raise ValueError("Window start indices do not match the input")
        if p + 1 < total:
            n = idx[p + 1] - beg
            if fill_fn(buf, n) < n:
                raise ValueError("Window boundary exceeds the genotype record count")
        else:
            while not buf["eof"]:
                if chromosomeEnd(buf) < buf["end"] - buf["beg"]:
                    raise ValueError("A predefined window crosses a chromosome boundary")
                if buf["end"] - buf["beg"] == cap:
                    nxt = _probeFull(buf)
                    if nxt is None:
                        break
                    if int(nxt[2][0]) != int(rid_arr[buf["beg"]]):
                        raise ValueError("A predefined window crosses a chromosome boundary")
                    raise ValueError("A window exceeds the input buffer. Increase --buffer-mb")
                fill_fn(buf, buf["end"] - buf["beg"] + 1)
            n = buf["end"] - buf["beg"]
        if chromosomeEnd(buf) < n:
            raise ValueError("A predefined window crosses a chromosome boundary")

        b0 = buf["beg"]
        r0 = int(rid_arr[b0])
        meta = (beg, chroms[r0], int(pos_arr[b0]), int(pos_arr[b0 + n - 1]), n)
        specs = [(meta, 0, n)]
        cur = b0 + n
        cur_idx = beg + n
        buf_end = buf["end"]
        p += 1

        # Append further non-final predefined windows already resident in the input buffer
        while len(specs) < count and p + 1 < total:
            wn = idx[p + 1] - idx[p]
            if cur + wn > buf_end:
                break
            r0 = int(rid_arr[cur])
            if r0 != int(rid_arr[cur + wn - 1]):
                raise ValueError("A predefined window crosses a chromosome boundary")
            s0 = cur - b0
            meta = (cur_idx, chroms[r0], int(pos_arr[cur]), int(pos_arr[cur + wn - 1]), wn)
            specs.append((meta, s0, s0 + wn))
            cur += wn
            cur_idx += wn
            p += 1

        yield packBatch(buf, b0, cur, specs, None)
        advanceBuffer(buf, cur - b0)


### Fit a contiguous batch into pooled output buffers and formatted text chunks
def fitBatch(item, opt, medians, missing, minimum, plink, z_pool):
    import numpy as np

    from hapla import packed_cy
    from hapla.windows import acquireBuffer

    _, block, _, specs, flags, pos, _ = item
    H = block.shape[1]
    sc = workerScratch()
    err_miss = missing == "error"

    if minimum is None:
        z_raw = acquireBuffer(z_pool, len(specs), H, np.uint8)
        z_buf = z_raw[: len(specs)]
        counts, win, fit_key, bcm, blk, wix, bed, bim = packed_cy.fitBatchInto(
            block,
            specs,
            flags,
            z_buf,
            err_on_miss=err_miss,
            do_medians=medians,
            do_plink=plink,
            scratch=sc,
            **opt,
        )
        return counts, z_buf, z_raw, win, fit_key, bcm, blk, wix, bed, bim

    return packed_cy.adaptiveBatchInto(
        block,
        pos,
        specs,
        flags,
        minimum,
        err_on_miss=err_miss,
        do_medians=medians,
        do_plink=plink,
        z_pool=z_pool,
        scratch=sc,
        **opt,
    )


### Execute parallel zero-copy slab clustering with an ordered writer within the thread budget
def _runParallel(buf, make_batches, fit, write, workers, max_slabs, *, adaptive=False):
    import numpy as np

    from hapla.windows import fillBuffer, shiftBuffer

    H = buf["G"].shape[1]
    slab_rows = len(buf["pos"])
    # Each queued job holds its slab until its output batch is ready
    cur = [0, buf["G"], buf["pos"]] if adaptive else [0, buf["G"]]
    n_alloc = 1
    free_slabs = deque()
    async_writer = workers >= 4
    pool_workers = workers - 1 if async_writer else workers
    pending = deque()
    limit = 4 * pool_workers
    write_q = Queue(maxsize=max(4, 2 * pool_workers)) if async_writer else None
    write_err = None

    def writerLoop():
        nonlocal write_err
        try:
            while True:
                item = write_q.get()
                if item is None:
                    return
                write(item)
        except BaseException as exc:
            write_err = exc
            while True:
                try:
                    if write_q.get_nowait() is None:
                        break
                except Empty:
                    break

    def enqueueWrite(item):
        while True:
            if write_err is not None:
                raise write_err
            try:
                write_q.put(item, timeout=0.05)
                return
            except Full:
                pass

    def drainOne():
        fut, slab = pending.popleft()
        res = fut.result()
        slab[0] -= 1
        if not slab[0] and slab is not cur:
            free_slabs.append((slab[1], slab[2]) if adaptive else slab[1])
        if async_writer:
            enqueueWrite(res)
        else:
            write(res)

    def ensureRows(b, need):
        nonlocal cur, n_alloc
        left = b["end"] - b["beg"]
        if need > slab_rows:
            return fillBuffer(b, need)
        if left >= need or (b["eof"] and b["peek"] is None):
            return left
        while cur[0] and not free_slabs and n_alloc >= max_slabs:
            drainOne()
        if cur[0]:
            if free_slabs:
                if adaptive:
                    new_G, new_pos = free_slabs.pop()
                else:
                    new_G = free_slabs.pop()
            else:
                new_G = np.empty((slab_rows, H), np.uint8)
                if adaptive:
                    new_pos = np.empty(slab_rows, np.int64)
                n_alloc += 1
            if left:
                new_G[:left] = b["G"][b["beg"] : b["end"]]
                if adaptive:
                    new_pos[:left] = b["pos"][b["beg"] : b["end"]]
            if adaptive:
                shiftBuffer(b, ("rid", "miss"))
                b["G"], b["pos"] = new_G, new_pos
                cur = [0, new_G, new_pos]
            else:
                shiftBuffer(b, ("pos", "rid", "miss"))
                b["G"] = new_G
                cur = [0, new_G]
        return fillBuffer(b, need)

    writer = None
    if async_writer:
        writer = threading.Thread(target=writerLoop, name="hapla-writer", daemon=True)
        writer.start()
    primary_err = None
    try:
        with ThreadPoolExecutor(max_workers=pool_workers, thread_name_prefix="hapla") as pool:
            try:
                for batch in make_batches(ensureRows):
                    while pending and (pending[0][0].done() or len(pending) >= limit):
                        drainOne()
                    pending.append((pool.submit(fit, batch), cur))
                    cur[0] += 1
                while pending:
                    drainOne()
            except BaseException:
                for fut, _ in pending:
                    fut.cancel()
                raise
    except BaseException as exc:
        primary_err = exc
        raise
    finally:
        if writer is not None and writer.is_alive():
            while writer.is_alive() and write_err is None:
                try:
                    write_q.put(None, timeout=0.05)
                    break
                except Full:
                    if primary_err is not None:
                        try:
                            write_q.get_nowait()
                        except Empty:
                            pass
            writer.join()
        if primary_err is None and write_err is not None:
            raise write_err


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
    from hapla.packed_cy import formatBimBatch
    from hapla.windows import createBuffer, readStarts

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
        row_b = 2 * len(src.samples) + 13
        if par and (args.adaptive or args.size is not None):
            min_rows = args.max_size if args.adaptive else args.size
            buf_limit = min(mem // 4, max(16 * 1024**2, min_rows * row_b))
        else:
            buf_limit = mem // 4
        buf = createBuffer(src.readInto, src.samples, src.contigs, buf_limit)

        # Select window boundaries and leave room for all workers
        z_pool = deque(maxlen=2 * nt + 4 if par else 1)
        if args.adaptive:
            n = batchSize(
                args.max_size * (2 * len(src.samples) + 8),
                args.batch_windows,
                buf_limit,
                mem // 2,
                nt,
            )

            def makeBatches(fill):
                return adaptiveBatches(
                    buf, args.max_size, args.max_length, data, args.max_cm, n, fill=fill
                )

        elif args.size is not None:
            n = batchSize(
                args.size * 2 * len(src.samples), args.batch_windows, buf_limit, mem // 2, nt
            )

            def makeBatches(fill):
                return fixedBatches(buf, args.size, args.step, args.tail, n, fill=fill)

        elif args.length is not None:
            n = batchSize(64 * 2 * len(src.samples), args.batch_windows, buf_limit, mem // 2, nt)

            def makeBatches(fill):
                return physicalBatches(buf, args.length, n, fill=fill)

        else:
            est_B = max(1, idx[-1] // max(1, len(idx) - 1)) if len(idx) > 1 else 64
            n = batchSize(est_B * 2 * len(src.samples), args.batch_windows, buf_limit, mem // 2, nt)

            def makeBatches(fill):
                return predefinedBatches(buf, idx, n, fill=fill)

        digests = {}
        with ExitStack() as io:
            files = openOutputs(io, out, src.samples, args.duplicate_fid, hashes=digests)
            site_id, fit_key = sha256(), sha256()

            def sites(_):
                site_id.update(src.sites)
                if args.medians:
                    files[".sites"].write(src.sites)

            buf["sites"] = sites
            fit = partial(
                fitBatch,
                opt=opt,
                medians=args.medians,
                missing=args.missing,
                minimum=args.min_size if args.adaptive else None,
                plink=args.plink,
                z_pool=z_pool,
            )

            # Write pooled batches in input order while other workers continue fitting
            def write(res):
                counts, z_buf, z_raw, win, keys, bcm, blk, wix, bed, bim = res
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
                fit_key.update(keys)
                files[".bca"].write(memoryview(z_buf).cast("B"))
                if z_raw is not None:
                    z_pool.append(z_raw)
                files[".win"].write(win)
                if args.medians:
                    if bcm:
                        files[".bcm"].write(bcm)
                        files[".blk"].write(blk)
                    files[".wix"].write(wix)
                if bed:
                    files[".bed"].write(bed)
                    files[".bim"].write(formatBimBatch(bim, w0 + 1))

            try:
                if par:
                    slab_b = buf["G"].nbytes + (buf["pos"].nbytes if args.adaptive else 0)
                    max_slabs = max(2, min(8, (3 * mem // 4) // max(1, slab_b)))
                    _runParallel(
                        buf, makeBatches, fit, write, nt, max_slabs, adaptive=args.adaptive
                    )
                else:
                    for batch in makeBatches(None):
                        write(fit(batch))
            finally:
                z_pool.clear()
                if not par:
                    _WORKER.scratch = None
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
