"""Predict reference clusters with bounded native input and streamed output."""

__author__ = "Jonas Meisner"

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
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
    stageOutputs,
    threadPlan,
    writeLog,
)

_WORKER = threading.local()


### Return reusable per-worker scratch for packed prediction
def workerScratch():
    sc = getattr(_WORKER, "scratch", None)
    if sc is None:
        from hapla import packed_cy

        sc = _WORKER.scratch = packed_cy.PredictScratch()
    return sc


### Read reference tuples: (window metadata, cluster count, median offset)
def readReference(pfx):
    from hapla.formats import readMedians, readWindows

    with open(f"{pfx}.wix") as src:
        idx = [int(line) for line in src if line.strip()]
    rows = readWindows(pfx)
    if len(idx) != len(rows):
        raise ValueError("Reference window and index counts differ or are empty")
    ref, off, prev = [], 0, -1
    for i, row in zip(idx, rows):
        chrom, beg, end, _, B, K = row
        if i <= prev:
            raise ValueError("Reference window indices must be nonnegative and increasing")
        ref.append(((i, chrom, beg, end, B), K, off))
        off += K * B
        prev = i
    R = readMedians(pfx, [K for _, K, _ in ref], [meta[4] for meta, _, _ in ref])
    return ref, R


### Pack contiguous reference windows into one shared slice per batch
def predictionBatches(buf, ref, count, *, fill=None):
    from hapla.windows import advanceBuffer, chromosomeEnd, fillBuffer

    fill_fn = fillBuffer if fill is None else fill
    chroms = buf["chroms"]
    pos_arr = buf["pos"]
    rid_arr = buf["rid"]
    miss_arr = buf["miss"]
    p, total = 0, len(ref)

    while p < total:
        w_start = p + 1
        meta, K, off = ref[p]
        idx, chrom, beg_pos, end_pos, B = meta
        while buf["idx"] < idx:
            if not fill_fn(buf, 1):
                raise ValueError("Input ends before a reference window")
            advanceBuffer(buf, min(buf["end"] - buf["beg"], idx - buf["idx"]))
        if fill_fn(buf, B) < B or chromosomeEnd(buf) < B:
            raise ValueError("Reference window exceeds input or crosses chromosomes")
        b0 = buf["beg"]
        r0 = int(rid_arr[b0])
        if (
            chroms[r0] != chrom
            or int(pos_arr[b0]) != beg_pos
            or int(pos_arr[b0 + B - 1]) != end_pos
        ):
            raise ValueError("Input window coordinates differ from the reference")

        buf_idx = buf["idx"]
        buf_end = buf["end"]
        b1 = b0 + B
        specs = [(meta, 0, B, K, off)]
        p += 1

        # Append further reference windows already resident in the input buffer
        while len(specs) < count and p < total:
            n_meta, n_K, n_off = ref[p]
            n_idx, n_chrom, n_beg, n_end, n_B = n_meta
            shift = n_idx - buf_idx
            nb0 = b0 + shift
            nb1 = nb0 + n_B
            if nb0 > b1 or nb1 > buf_end:
                break
            nr0 = int(rid_arr[nb0])
            if nr0 != int(rid_arr[nb1 - 1]):
                raise ValueError("Reference window exceeds input or crosses chromosomes")
            if (
                chroms[nr0] != n_chrom
                or int(pos_arr[nb0]) != n_beg
                or int(pos_arr[nb1 - 1]) != n_end
            ):
                raise ValueError("Input window coordinates differ from the reference")
            if nb1 > b1:
                b1 = nb1
            specs.append((n_meta, shift, shift + n_B, n_K, n_off))
            p += 1

        miss_block = miss_arr[b0:b1]
        if bool(miss_block.any()):
            miss_flags = [bool(miss_block[s0:s1].any()) for _, s0, s1, _, _ in specs]
        else:
            miss_flags = None
        yield w_start, buf["G"][b0:b1], specs, miss_flags
        if p < total:
            next_shift = min(buf["end"] - buf["beg"], ref[p][0][0] - buf["idx"])
            if next_shift > 0:
                advanceBuffer(buf, next_shift)

    # Check the entire site set, including variants omitted by --tail drop
    while fill_fn(buf, 1):
        advanceBuffer(buf, buf["end"] - buf["beg"])


### Predict a contiguous batch into pooled output buffers and formatted text chunks
def predictBatch(item, *, R_arr, max_w, z_pool, bed_pool):
    import numpy as np

    from hapla import packed_cy
    from hapla.windows import acquireBuffer

    w_start, block, specs, miss_flags = item
    W_b = len(specs)
    H = block.shape[1]
    sc = workerScratch()
    z_raw = acquireBuffer(z_pool, max_w, H, np.uint8)
    z_buf = z_raw[:W_b]

    s0s = np.fromiter((sp[1] for sp in specs), dtype=np.int64, count=W_b)
    s1s = np.fromiter((sp[2] for sp in specs), dtype=np.int64, count=W_b)
    Ks = np.fromiter((sp[3] for sp in specs), dtype=np.int32, count=W_b)
    offs = np.fromiter((sp[4] for sp in specs), dtype=np.int64, count=W_b)
    mf = None if miss_flags is None else np.fromiter(miss_flags, dtype=np.uint8, count=W_b)

    bed_raw = bed_buf = bim = None
    if bed_pool is not None:
        total = int(Ks.sum())
        if total:
            bed_raw = acquireBuffer(bed_pool, total, ((H >> 1) + 3) >> 2, np.uint8)
            bed_buf = bed_raw[:total]
            bim = packed_cy.formatBimBatch(specs, w_start)

    n_miss = packed_cy.predictBatchInto(block, R_arr, s0s, s1s, Ks, offs, mf, z_buf, bed_buf, sc)
    win_bytes = "".join(
        f"{m[1]}\t{m[2]}\t{m[3]}\t{m[3] - m[2]}\t{m[4]}\t{K}\n" for m, _, _, K, _ in specs
    ).encode("utf-8")
    return n_miss, z_buf, z_raw, win_bytes, bed_buf, bed_raw, bim


### Execute parallel zero-copy slab prediction with an ordered writer within the thread budget
def _runParallel(buf, ref, count, fit, write, workers, max_slabs):
    import numpy as np

    from hapla.windows import fillBuffer, shiftBuffer

    H = buf["G"].shape[1]
    slab_rows = len(buf["pos"])
    # Each queued job holds its slab until its labels are ready
    cur = [0, buf["G"]]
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
            free_slabs.append(slab[1])
        if async_writer:
            enqueueWrite(res)
        else:
            write(res)

    def ensureRows(b, need):
        nonlocal cur, n_alloc
        left = b["end"] - b["beg"]
        if left >= need or (b["eof"] and b["peek"] is None):
            return left
        while cur[0] and not free_slabs and n_alloc >= max_slabs:
            drainOne()
        if cur[0]:
            if free_slabs:
                new_G = free_slabs.pop()
            else:
                new_G = np.empty((slab_rows, H), np.uint8)
                n_alloc += 1
            if left:
                new_G[:left] = b["G"][b["beg"] : b["end"]]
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
                for batch in predictionBatches(buf, ref, count, fill=ensureRows):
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


### Predict bounded batches and publish the complete output set
def main(args):
    if args.vcf is None or not Path(args.vcf).is_file():
        raise ValueError("Provide an existing phased VCF/BCF with --bcf or --vcf")
    if args.ref is None:
        raise ValueError("Provide a Hapla 1.x reference with --ref")
    if args.buffer_mb < 1 or args.batch_windows < 1:
        raise ValueError("--buffer-mb and --batch-windows must be positive")

    # Balance decompression with the cheaper nearest-median worker
    io = args.io_threads
    if io is None:
        io = min(3, max(0, (args.threads - 2) // 2))
    nt, nio = threadPlan(args.threads, io)
    configureThreads(1)
    from hapla.formats import openOutputs, outputSuffixes, readHeader
    from hapla.identity import readIdentity, writeIdentity
    from hapla.windows import createBuffer

    # Validate outputs before hashing the reference and open inputs before creating directories
    start = perf_counter()
    inputs = [args.vcf]
    inputs += [f"{args.ref}{s}" for s in (".bcm", ".win", ".wix", ".sites", ".ref")]
    sfxs = outputSuffixes(False, args.plink)
    checkOutputs(args.out, sfxs, inputs)
    ident = readIdentity(args.ref, (".bcm", ".win", ".wix", ".sites"), threads=args.threads)
    ref, R = readReference(args.ref)
    if ident["windows"] != len(ref) or ident["clusters"] != sum(k for _, k, _ in ref):
        raise ValueError("Reference identity dimensions do not match the medians")
    import numpy as np

    blasThreads(1)

    R_arr = R.view(np.ndarray) if isinstance(R, np.memmap) else R
    mem = args.buffer_mb * 1024**2
    stats = dict(windows=0, missing_assignments=0)
    printHeader("predict", args)
    with ExitStack() as stack:
        sites = stack.enter_context(open(f"{args.ref}.sites", "rb"))
        readHeader(sites)
        src, stats["diagnostics"] = openReader(stack, args.vcf, nio)
        out = stageOutputs(stack, args.out, sfxs, inputs)
        ids = src.samples
        print(
            f"Data size: {len(ids):,} samples, {len(ref):,} windows\nPredicting clusters.",
            flush=True,
        )

        # Require exact chromosome, position, REF and ALT order
        def checkSites(eof):
            if sites.read(len(src.sites)) != src.sites:
                raise ValueError(
                    "Input sites differ from the reference (chromosome, position, REF/ALT order)"
                )
            if eof and sites.read(1):
                raise ValueError("Input ends before the reference variant set")

        par = args.threads > 1
        max_B = max(meta[4] for meta, _, _ in ref)
        row_b = 2 * len(ids) + 13
        buf_limit = min(mem // 4, max(16 * 1024**2, max_B * row_b)) if par else mem // 4
        buf = createBuffer(src.readInto, ids, src.contigs, buf_limit, sites=checkSites)
        n = batchSize(max_B * len(ids) * 2, args.batch_windows, buf_limit, mem // 2, nt)
        digests = {}
        with ExitStack() as io_stack:
            files = openOutputs(io_stack, out, ids, args.duplicate_fid, hashes=digests)

            # Reuse buffers only after writing each batch in reference order
            cap = 2 * nt + 4 if par else 1
            z_pool = deque(maxlen=cap)
            bed_pool = deque(maxlen=cap) if args.plink else None
            fit = partial(predictBatch, R_arr=R_arr, max_w=n, z_pool=z_pool, bed_pool=bed_pool)

            def write(res):
                n_miss, z_buf, z_raw, win, bed, bed_raw, bim = res
                stats["windows"] += len(z_buf)
                stats["missing_assignments"] += n_miss
                files[".bca"].write(memoryview(z_buf).cast("B"))
                files[".win"].write(win)
                z_pool.append(z_raw)
                if bed is not None:
                    files[".bed"].write(memoryview(bed).cast("B"))
                    files[".bim"].write(bim)
                    bed_pool.append(bed_raw)

            try:
                if par:
                    # At least three slabs fit in the reserved input budget
                    max_slabs = min(8, (3 * mem // 4) // buf["G"].nbytes)
                    _runParallel(buf, ref, n, fit, write, nt, max_slabs)
                else:
                    for batch in predictionBatches(buf, ref, n):
                        write(fit(batch))
            finally:
                if not par:
                    _WORKER.scratch = None

        writeIdentity(out, ident["reference"], ident["windows"], ident["clusters"], hashes=digests)

        # Record run statistics and publish staged outputs
        stats.update(
            samples=len(ids),
            clusters=ident["clusters"],
            variants=buf["variants"],
            haplotypes=2 * len(ids),
            elapsed_seconds=perf_counter() - start,
            read_seconds=buf["time"],
            workers=nt,
            batch_windows=n,
            io_threads=nio,
            input_buffer_mib=mem / 1024**2,
            htslib_version=src.htslib_version,
        )
        writeLog(out, "predict", args, stats)
        commitOutputs(args.out, out)
    printMissing(stats["missing_assignments"], stats["windows"] * stats["haplotypes"])
    printDone(args.out, out, stats["elapsed_seconds"])
    return stats
