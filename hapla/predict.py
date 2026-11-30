"""Predict reference clusters with bounded native input and streamed output."""

__author__ = "Jonas Meisner"

import threading
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from time import perf_counter

from hapla.runtime import (
    batchSize,
    checkOutputs,
    commitOutputs,
    openReader,
    printDone,
    printHeader,
    printMissing,
    runBatches,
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

        sc = packed_cy.PredictScratch()
        _WORKER.scratch = sc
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
def predictionBatches(buf, ref, count, *, copy_block=True):
    from hapla.windows import advanceBuffer, chromosomeEnd, fillBuffer

    chroms = buf["chroms"]
    pos_arr = buf["pos"]
    rid_arr = buf["rid"]
    miss_arr = buf["miss"]
    G_arr = buf["G"]
    p, total = 0, len(ref)

    while p < total:
        w_start = p + 1
        meta, K, off = ref[p]
        idx, chrom, beg_pos, end_pos, B = meta
        while buf["idx"] < idx:
            if not fillBuffer(buf, 1):
                raise ValueError("Input ends before a reference window")
            advanceBuffer(buf, min(buf["end"] - buf["beg"], idx - buf["idx"]))
        if fillBuffer(buf, B) < B or chromosomeEnd(buf) < B:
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

        block = G_arr[b0:b1].copy() if copy_block else G_arr[b0:b1]
        miss_block = miss_arr[b0:b1]
        if bool(miss_block.any()):
            miss_flags = [bool(miss_block[s0:s1].any()) for _, s0, s1, _, _ in specs]
        else:
            miss_flags = None
        yield block.nbytes, w_start, block, specs, miss_flags
        if p < total:
            next_shift = min(buf["end"] - buf["beg"], ref[p][0][0] - buf["idx"])
            if next_shift > 0:
                advanceBuffer(buf, next_shift)

    # Check the entire site set, including variants omitted by --tail drop
    while fillBuffer(buf, 1):
        advanceBuffer(buf, buf["end"] - buf["beg"])


### Predict a contiguous batch into pooled output buffers and formatted text chunks
def predictBatch(item, *, R_arr, plink=False):
    import numpy as np

    from hapla import packed_cy

    _, w_start, block, specs, miss_flags = item
    W_b = len(specs)
    H = block.shape[1]
    sc = workerScratch()
    z_buf = np.empty((W_b, H), dtype=np.uint8)
    win_parts = []
    n_miss = 0
    if plink:
        N = H >> 1
        row_bytes = (N + 3) >> 2
        total_K = sum(sp[3] for sp in specs)
        bed_buf = np.empty((total_K, row_bytes), dtype=np.uint8)
        bim_parts = []
        k_off = 0
    else:
        bed_buf = None
        bim_parts = None

    for i, (meta, s0, s1, K, off) in enumerate(specs):
        _, chrom, beg, end, B = meta
        miss = False if miss_flags is None else miss_flags[i]
        Rm = R_arr[off : off + K * B].reshape(K, B)
        win_miss = packed_cy.predictWindow(block[s0:s1], Rm, z_buf[i], missing=miss, scratch=sc)
        n_miss += win_miss
        win_parts.append(f"{chrom}\t{beg}\t{end}\t{end - beg}\t{B}\t{K}\n")
        if plink and K:
            packed_cy.plinkWindowInto(
                z_buf[i], K, bed_buf[k_off : k_off + K], missing=(win_miss > 0)
            )
            k_off += K
            w = w_start + i
            pre = f"{chrom}\t{chrom}_W{w}_K"
            suf = f"_B{B}\t0\t{beg}\tK\t0\n"
            bim_parts.append("".join([f"{pre}{k}{suf}" for k in range(1, K + 1)]))

    win_bytes = "".join(win_parts).encode("utf-8")
    bim_str = "".join(bim_parts) if plink and bim_parts else None
    return ((W_b, n_miss, z_buf, win_bytes, bed_buf, bim_str),)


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
    from hapla.formats import openOutputs, outputSuffixes, readHeader
    from hapla.identity import readIdentity, writeIdentity
    from hapla.windows import createBuffer

    # Validate outputs before hashing the reference and open inputs before creating directories
    start = perf_counter()
    inputs = [args.vcf]
    inputs += [f"{args.ref}{s}" for s in (".bcm", ".win", ".wix", ".sites", ".ref")]
    sfxs = outputSuffixes(False, args.plink)
    checkOutputs(args.out, sfxs, inputs)
    ident = readIdentity(args.ref, (".bcm", ".win", ".wix", ".sites"))
    ref, R = readReference(args.ref)
    if ident["windows"] != len(ref) or ident["clusters"] != sum(k for _, k, _ in ref):
        raise ValueError("Reference identity dimensions do not match the medians")
    import numpy as np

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

        buf = createBuffer(src.readInto, ids, src.contigs, mem // 4, sites=checkSites)
        n = batchSize(
            max(meta[4] for meta, _, _ in ref) * len(ids) * 2,
            args.batch_windows,
            mem // 4,
            mem // 2,
            nt,
        )
        digests = {}
        with ExitStack() as io_stack:
            files = openOutputs(io_stack, out, ids, args.duplicate_fid, hashes=digests)

            # Publish each batch in reference order
            def write(res):
                n_win, n_miss, z_buf, win_bytes, bed_buf, bim_str = res
                stats["windows"] += n_win
                stats["missing_assignments"] += n_miss
                files[".bca"].write(memoryview(z_buf).cast("B"))
                files[".win"].write(win_bytes)
                if bed_buf is not None:
                    if bed_buf.size:
                        files[".bed"].write(memoryview(bed_buf).cast("B"))
                    if bim_str:
                        files[".bim"].write(bim_str)

            par = args.threads > 1
            try:
                runBatches(
                    predictionBatches(buf, ref, n, copy_block=par),
                    partial(predictBatch, R_arr=R_arr, plink=args.plink),
                    write,
                    workers=nt,
                    par=par,
                    b_buf=mem // 2,
                    size_of=lambda item: item[0],
                )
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
