"""Expand local ancestry paths into ancestry-specific cluster or SNP copies."""

__author__ = "Thomas Bøggild"

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from hapla.runtime import (
    commitOutputs,
    configureThreads,
    printDone,
    printHeader,
    printTiming,
    resolveOutput,
    stageOutputs,
    writeLog,
)

_PATH_MEM_LIMIT = 256 * 1024**2


### Check paired input lists and filtering choices
def checkArgs(args):
    from hapla.formats import readPaths

    if (args.clusters is None) == (args.filelist is None):
        raise ValueError("Provide exactly one cluster input form")
    if args.path_filelist is None or args.K is None:
        raise ValueError("Provide --path-filelist and --K")
    if not 1 <= args.K <= 255:
        raise ValueError("--K must lie between 1 and 255")
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    if not 0 <= args.min_fraction <= 1:
        raise ValueError("--min-fraction must lie between zero and one")
    if args.min_call_support is not None and not 0 <= args.min_call_support <= 1:
        raise ValueError("--min-call-support must lie between zero and one")
    if args.min_tract_windows is not None and args.min_tract_windows < 1:
        raise ValueError("--min-tract-windows must be positive")
    if getattr(args, "min_tract_bp", None) is not None and args.min_tract_bp < 1:
        raise ValueError("--min-tract-bp must be positive")
    paths, lai = readPaths(args.filelist, args.clusters), readPaths(args.path_filelist)
    if len(paths) != len(lai):
        raise ValueError("Cluster and path file lists must have the same number of rows")
    support = None if args.support_filelist is None else readPaths(args.support_filelist)
    if (support is None) != (args.min_call_support is None):
        raise ValueError("Provide both --support-filelist and --min-call-support")
    if support is not None and len(paths) != len(support):
        raise ValueError("Cluster and support file lists must have the same number of rows")
    bcf = None if args.bcf_filelist is None else readPaths(args.bcf_filelist)
    if args.format in ("bcf", "both") and bcf is None:
        raise ValueError("BCF output requires --bcf-filelist")
    if bcf is not None and len(paths) != len(bcf):
        raise ValueError("Cluster and genotype file lists must have the same number of rows")
    if not args.out or os.fspath(args.out).split(os.sep)[-1] in ("", ".", ".."):
        raise ValueError("Output prefix must include a filename")
    return paths, lai, support, bcf


### Run independent chromosome tasks serially or in a bounded thread pool
def _runJobs(fn, items, workers):
    if workers <= 1:
        for item in items:
            yield fn(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, item) for item in items]
        try:
            for fut in as_completed(futs):
                yield fut.result()
        except BaseException:
            for fut in futs:
                fut.cancel()
            raise


### Mask unsupported calls and short tracts within each chromosome
def filterPath(path, support, N, W, args, breaks=(), bounds=None, threads=1):
    from hapla.vcf_cy import applySupportFile, filterHomozygous, filterTracts, readPathFile

    arr = readPathFile(path, 2 * N, W, args.K, threads)
    if support is not None:
        applySupportFile(support, arr, args.min_call_support, threads)
    if args.homozygous_only:
        filterHomozygous(arr, threads)
    min_win, min_bp = args.min_tract_windows, getattr(args, "min_tract_bp", None)
    if min_win is not None or min_bp is not None:
        filterTracts(arr, min_win or 0, breaks, bounds, min_bp or 0, threads)
    return arr


### Give each chromosome a unique filename suffix
def suffixes(paths):
    seen, out = set(), []
    for i, path in enumerate(paths, 1):
        name = Path(path).name
        tag = name.rsplit(".", 1)[-1] if "." in name else str(i)
        tag = "".join(c if c.isalnum() or c in "_-" else "_" for c in tag) or str(i)
        while tag.casefold() in seen:
            tag = f"{tag}_{i}"
        seen.add(tag.casefold())
        out.append(tag)
    return out


### Stream expanded assignments through bounded window buffers and hash on write
def writeClusters(
    prefix, source, labels, path, selected, ids, rows, include_original, threads=1
):
    import numpy as np

    from hapla.formats import MAGIC, HashingWriter
    from hapla.identity import readIdentity, writeIdentity
    from hapla.vcf_cy import expandDeconv

    W = len(rows)
    files = {s: Path(f"{prefix}{s}") for s in (".bca", ".ids", ".win", ".ref")}
    chunk = min(W, max(1, 8 * 1024**2 // (2 * len(ids))))
    if threads <= 1 or W <= chunk:
        ref = readIdentity(source, (".bca", ".ids", ".win"))
        buf = np.empty((chunk, 2 * len(ids)), np.uint8)
        with files[".bca"].open("wb", buffering=1024**2) as raw_dst:
            dst = HashingWriter(raw_dst)
            dst.write(MAGIC)
            for beg in range(0, W, chunk):
                end = min(W, beg + chunk)
                out = buf[: end - beg]
                expandDeconv(labels[beg:end], path, selected, out, beg, include_original, threads)
                dst.write(memoryview(out).cast("B"))
            bca_hash = dst.hexdigest()
    else:
        bufs = (
            np.empty((chunk, 2 * len(ids)), np.uint8),
            np.empty((chunk, 2 * len(ids)), np.uint8),
        )
        nt_exp = max(1, threads - 1)
        h_obj = sha256(MAGIC)
        with (
            files[".bca"].open("wb", buffering=1024**2) as raw_dst,
            ThreadPoolExecutor(max_workers=3) as pool,
        ):
            ref_fut = pool.submit(readIdentity, source, (".bca", ".ids", ".win"))
            raw_dst.write(MAGIC)
            wr_fut = h_fut = None
            for idx, beg in enumerate(range(0, W, chunk)):
                end = min(W, beg + chunk)
                out = bufs[idx & 1][: end - beg]
                expandDeconv(labels[beg:end], path, selected, out, beg, include_original, nt_exp)
                if wr_fut is not None:
                    wr_fut.result()
                    h_fut.result()
                mv = memoryview(out).cast("B")
                wr_fut = pool.submit(raw_dst.write, mv)
                h_fut = pool.submit(h_obj.update, mv)
            if wr_fut is not None:
                wr_fut.result()
                h_fut.result()
            ref = ref_fut.result()
        bca_hash = h_obj.hexdigest()
    ids_bytes = "".join(f"{s}\n" for s in ids).encode("utf-8")
    files[".ids"].write_bytes(ids_bytes)
    shutil.copyfile(f"{source}.win", files[".win"])
    hashes = {".bca": bca_hash, ".ids": sha256(ids_bytes).hexdigest(), ".win": ref[".win"]}
    writeIdentity(files, ref["reference"], W, int(sum(row[5] for row in rows)), hashes=hashes)


### Time one native BCF writer within the shared worker pool
def writeBcf(*args):
    from hapla.vcf_cy import writeDeconvBcf

    start = perf_counter()
    writeDeconvBcf(*args)
    return perf_counter() - start


### Load a filtered ancestry matrix from memory or spilled temporary storage
def _loadPath(item):
    import numpy as np

    return item if isinstance(item, np.ndarray) else np.load(item, mmap_mode="r")


### Select ancestry copies globally and publish all chromosome outputs together
def main(args):
    configureThreads(args.threads, blas=1)
    import numpy as np

    from hapla.formats import mapLabels, readMetadata
    from hapla.vcf_cy import BcfThreadPool, deconvWeights, writePathFile

    paths, lai, support, bcf = checkArgs(args)
    start = perf_counter()
    printHeader("deconv", args)
    meta = []
    paths, ids, _, _ = readMetadata(paths, meta=meta)
    N = len(ids)
    weight = np.zeros((N, args.K), np.int64)
    base = resolveOutput(args.out)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="hapla-deconv-")))
        widths_list = [np.asarray([row[4] for row in rows], np.int64) for rows in meta]
        total_path_bytes = sum(2 * N * len(rows) * 2 for rows in meta)
        spill = len(paths) > 1 and total_path_bytes > _PATH_MEM_LIMIT

        filtered = [None] * len(paths)
        max_chrom_bytes = max(2 * N * len(rows) * 2 for rows in meta)
        p_workers = min(len(paths), args.threads)
        if spill:
            p_workers = max(1, min(p_workers, _PATH_MEM_LIMIT // max(1, max_chrom_bytes)))
        nt_prep = max(1, args.threads // p_workers)

        def prepareChrom(j):
            rows = meta[j]
            W = len(rows)
            breaks = [w for w in range(1, W) if rows[w][0] != rows[w - 1][0]]
            bounds = tuple(np.asarray([row[i] for row in rows], np.int64) for i in (1, 2))
            current = filterPath(
                lai[j], None if support is None else support[j], N, W, args, breaks, bounds, nt_prep
            )
            w_loc = np.zeros((N, args.K), np.int64)
            deconvWeights(current, widths_list[j], w_loc, nt_prep)
            if spill:
                saved = tmp / f"path{j}.npy"
                np.save(saved, current)
                return j, saved, w_loc
            return j, current, w_loc

        for j, item, w_loc in _runJobs(prepareChrom, range(len(paths)), p_workers):
            filtered[j] = item
            weight += w_loc

        total = sum(int(2 * w.sum()) for w in widths_list)
        selected = np.column_stack(np.nonzero(weight / total >= args.min_fraction)).astype(np.int32)
        del weight
        if not len(selected):
            raise ValueError("No ancestry copies satisfy --min-fraction")
        copy_ids = [f"{ids[i]}_{k}" for i, k in selected]
        if len(set(copy_ids)) != len(copy_ids) or (
            args.include_original and set(ids).intersection(copy_ids)
        ):
            raise ValueError("Ancestry copy IDs conflict with original sample IDs")
        print(f"Original samples: {N:,}\nAncestry copies retained: {len(selected):,}", flush=True)
        tags = suffixes(paths)
        sfxs = [".log"]
        stale = (".filelist", ".bcfs", ".paths") + tuple(
            f".{tag}{s}" for tag in tags for s in (".bca", ".ids", ".win", ".ref", ".bcf", ".path")
        )
        if args.format in ("clusters", "both"):
            sfxs += [".filelist"] + [
                f".{tag}{s}" for tag in tags for s in (".bca", ".ids", ".win", ".ref")
            ]
        if args.format in ("bcf", "both"):
            sfxs += [".bcfs"] + [f".{tag}.bcf" for tag in tags]
        if args.save_filtered_paths:
            sfxs += [".paths"] + [f".{tag}.path" for tag in tags]
        inputs = [f"{p}{s}" for p in paths for s in (".bca", ".ids", ".win", ".ref")]
        inputs += [
            *lai,
            *(support or []),
            *(bcf or []),
            args.filelist,
            args.path_filelist,
            args.support_filelist,
            args.bcf_filelist,
        ]
        out = stageOutputs(stack, base, sfxs, inputs, stale=stale)
        if args.format in ("clusters", "both"):
            out_ids = [*ids, *copy_ids] if args.include_original else copy_ids
            c_workers = min(len(paths), args.threads)
            nt_clu = max(1, args.threads // c_workers)

            def writeClu(j):
                prefix, rows, tag = paths[j], meta[j], tags[j]
                writeClusters(
                    out[f".{tag}.bca"].with_suffix(""),
                    prefix,
                    mapLabels(prefix, len(rows), N),
                    _loadPath(filtered[j]),
                    selected,
                    out_ids,
                    rows,
                    args.include_original,
                    nt_clu,
                )

            for _ in _runJobs(writeClu, range(len(paths)), c_workers):
                pass
            del out_ids
            out[".filelist"].write_text(
                "".join(f"{base}.{tag}\n" for tag in tags), encoding="utf-8"
            )
        if args.format in ("bcf", "both"):
            workers = min(4, len(bcf), args.threads)
            print(f"Writing {len(bcf):,} BCF outputs with {workers} workers.", flush=True)
            with ExitStack() as bcf_stack:
                tpool = (
                    bcf_stack.enter_context(BcfThreadPool(args.threads))
                    if args.threads > 1
                    else None
                )

                def runBcf(j):
                    tag = tags[j]
                    dt = writeBcf(
                        bcf[j],
                        out[f".{tag}.bcf"],
                        _loadPath(filtered[j]),
                        selected,
                        widths_list[j],
                        copy_ids,
                        args.include_original,
                        0,
                        ids,
                        meta[j],
                        tpool,
                    )
                    return tag, dt

                for tag, dt in _runJobs(runBcf, range(len(tags)), workers):
                    printTiming(f"BCF chromosome {tag}", dt)
            out[".bcfs"].write_text(
                "".join(f"{base}.{tag}.bcf\n" for tag in tags), encoding="utf-8"
            )
        if args.save_filtered_paths:
            s_workers = min(len(paths), args.threads)
            nt_save = max(1, args.threads // s_workers)

            def savePath(j):
                writePathFile(out[f".{tags[j]}.path"], _loadPath(filtered[j]), nt_save)

            for _ in _runJobs(savePath, range(len(tags)), s_workers):
                pass
            out[".paths"].write_text(
                "".join(f"{base}.{tag}.path\n" for tag in tags), encoding="utf-8"
            )
        stats = dict(
            inputs=len(paths),
            samples=N,
            ancestry_copies=len(selected),
            include_original=args.include_original,
            format=args.format,
            min_fraction=args.min_fraction,
            min_call_support=args.min_call_support,
            min_tract_windows=args.min_tract_windows,
            min_tract_bp=getattr(args, "min_tract_bp", None),
            homozygous_only=args.homozygous_only,
            saved_filtered_paths=args.save_filtered_paths,
            elapsed_seconds=perf_counter() - start,
        )
        writeLog(out, "deconv", args, stats, base)
        commitOutputs(base, out, stale=stale)
    printTiming("Deconvolution", stats["elapsed_seconds"])
    printDone(args.out, out, stats["elapsed_seconds"])
