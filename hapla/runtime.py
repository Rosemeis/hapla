"""Thread budgets, bounded scheduling, output publication, and run summaries."""

__author__ = "Jonas Meisner"

import os
import shlex
import sys
import tempfile
import textwrap
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path

from hapla import __version__

_OPTIONAL = (".bcm", ".blk", ".wix", ".sites", ".bed", ".bim", ".fam")
MAX_THREADS = 65536


### Set numerical thread pools before importing NumPy or native kernels
def configureThreads(n, blas=None):
    n = max(1, int(n))
    if n > MAX_THREADS:
        raise ValueError(f"--threads must be at most {MAX_THREADS}")
    nb = n if blas is None else max(1, int(blas))
    if nb > MAX_THREADS:
        raise ValueError(f"BLAS threads must be at most {MAX_THREADS}")
    os.environ["OMP_NUM_THREADS"] = os.environ["OMP_THREAD_LIMIT"] = str(n)
    nt = str(nb)
    for key in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OPENBLAS_DEFAULT_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
        "FLEXIBLAS_NUM_THREADS",
        "AOCL_NUM_THREADS",
        "NVPL_BLAS_NUM_THREADS",
    ):
        os.environ[key] = nt
    os.environ["OMP_DYNAMIC"] = os.environ["MKL_DYNAMIC"] = "FALSE"
    os.environ["OMP_MAX_ACTIVE_LEVELS"] = "1"
    for key in (
        "MKL_DOMAIN_NUM_THREADS",
        "KMP_ALL_THREADS",
        "KMP_DEVICE_THREAD_LIMIT",
        "KMP_TEAMS_THREAD_LIMIT",
        "OMP_NESTED",
        "BLIS_IC_NT",
        "BLIS_JC_NT",
        "BLIS_JR_NT",
        "BLIS_IR_NT",
    ):
        os.environ.pop(key, None)
    # Apply runtime setters if OpenMP or NumPy was already loaded in this process
    _applyLoadedOmp(n)
    if "numpy" in sys.modules:
        blasThreads(int(nt))


### Update already-loaded OpenMP runtimes without loading any library prematurely
def _applyLoadedOmp(n):
    from ctypes import CDLL, RTLD_LOCAL, c_int

    n = max(1, min(int(n), MAX_THREADS))

    libs = []
    for name, mod in list(sys.modules.items()):
        if name.startswith("hapla.") and name.endswith("_cy"):
            path = getattr(mod, "__file__", None)
            if path:
                try:
                    libs.append(CDLL(path))
                except OSError:
                    pass
    try:
        libs.append(CDLL(None))
    except OSError:
        pass
    # Probe RTLD_LOCAL OpenMP runtimes already loaded by other extensions without loading new
    noload = getattr(os, "RTLD_NOLOAD", 0)
    if noload:
        mode = RTLD_LOCAL | noload | getattr(os, "RTLD_NOW", 0)
        names = (
            ("libomp.dylib", "libiomp5.dylib")
            if sys.platform == "darwin"
            else ("libgomp.so.1", "libomp.so.5", "libomp.so", "libiomp5.so")
        )
        for soname in names:
            try:
                libs.append(CDLL(soname, mode=mode))
            except OSError:
                pass
    for lib in libs:
        fn = getattr(lib, "omp_set_num_threads", None)
        if fn is None:
            continue
        get_lim = getattr(lib, "omp_get_thread_limit", None)
        target = n
        if get_lim is not None:
            get_lim.argtypes, get_lim.restype = [], c_int
            lim = get_lim()
            if lim > 0 and target > lim:
                target = lim
        fn.argtypes, fn.restype = [c_int], None
        fn(target)
        dyn = getattr(lib, "omp_set_dynamic", None)
        if dyn is not None:
            dyn.argtypes, dyn.restype = [c_int], None
            dyn(0)
        lvl = getattr(lib, "omp_set_max_active_levels", None)
        if lvl is not None:
            lvl.argtypes, lvl.restype = [c_int], None
            lvl(1)


### Limit BLAS threads (OpenBLAS, MKL, FlexiBLAS, BLIS, Accelerate) without touching OpenMP
def blasThreads(n):
    from ctypes import CDLL, POINTER, byref, c_int, c_ssize_t

    n = max(1, min(int(n), MAX_THREADS))
    libs = []
    try:
        from numpy.linalg import _umath_linalg

        path = getattr(_umath_linalg, "__file__", None)
        if path:
            libs.append(CDLL(path))
    except (ImportError, AttributeError, OSError, TypeError):
        pass
    try:
        libs.append(CDLL(None))
    except OSError:
        pass
    for lib in libs:
        for name in (
            "openblas_set_num_threads",
            "openblas_set_num_threads64_",
            "scipy_openblas_set_num_threads",
            "scipy_openblas_set_num_threads64_",
            "flexiblas_set_num_threads",
        ):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes, fn.restype = [c_int], None
                fn(n)
        fn = getattr(lib, "bli_thread_set_num_threads", None)
        if fn is not None:
            fn.argtypes, fn.restype = [c_ssize_t], None
            fn(n)
        fn = getattr(lib, "MKL_Set_Dynamic", None)
        if fn is not None:
            fn.argtypes, fn.restype = [c_int], None
            fn(0)
        else:
            fn = getattr(lib, "mkl_set_dynamic", None)
            if fn is not None:
                fn.argtypes, fn.restype = [POINTER(c_int)], None
                fn(byref(c_int(0)))
        fn = getattr(lib, "MKL_Set_Num_Threads", None)
        if fn is not None:
            fn.argtypes, fn.restype = [c_int], None
            fn(n)
        else:
            fn = getattr(lib, "mkl_set_num_threads", None)
            if fn is not None:
                fn.argtypes, fn.restype = [POINTER(c_int)], None
                fn(byref(c_int(n)))
    if sys.platform == "darwin":
        try:
            acc = CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
            fn = getattr(acc, "BLASSetThreading", None)
            if fn is not None:
                fn.argtypes, fn.restype = [c_int], c_int
                fn(1 if n == 1 else 0)
        except OSError:
            pass


### Divide the CPU budget between input, decompression, and window workers
def threadPlan(threads, nio=None):
    if threads < 1 or threads > MAX_THREADS:
        raise ValueError(f"--threads must be between 1 and {MAX_THREADS}")
    if nio is None:
        nio = 2 if threads >= 8 else int(threads >= 6)
    if not 0 <= nio <= max(0, threads - 3):
        raise ValueError(
            "--io-threads must be nonnegative and leave threads for reading, window processing, "
            "and HTSlib's I/O coordinator (at least 4 total for threaded decompression)"
        )

    # The caller reads input. Workers run GIL-free serial kernels. No nested OpenMP
    # BGZF adds a coordinator thread as well as the requested decompression pool
    workers = max(1, threads - nio - 1 - bool(nio))
    return workers, nio


### Normalize an output prefix to match atomic staging and commit destinations
def resolveOutput(pfx):
    if os.fspath(pfx).split("/")[-1] in ("", ".", ".."):
        raise ValueError("Output prefix must include a filename")
    raw = Path(pfx)
    return raw.parent.resolve() / raw.name


### Validate destination files and input collisions without touching the filesystem
def checkOutputs(pfx, sfxs, inputs=(), *, stale=_OPTIONAL):
    pfx = resolveOutput(pfx)
    sources = dict.fromkeys(Path(p).resolve() for p in inputs if p is not None)
    for sfx in dict.fromkeys((*sfxs, *stale)):
        dst = Path(f"{pfx}{sfx}")
        if dst.is_symlink() or (dst.exists() and not dst.is_file()):
            raise ValueError(f"Output must be a regular file: {dst}")
        if dst.resolve() in sources or (
            dst.exists() and any(src.exists() and os.path.samefile(dst, src) for src in sources)
        ):
            raise ValueError(f"Output conflicts with input: {dst}")
    return pfx


### Stage all requested files beside their final destinations
def stageOutputs(stack, pfx, sfxs, inputs=(), *, stale=_OPTIONAL):
    sfxs = tuple(sfxs)
    pfx = checkOutputs(pfx, sfxs, inputs, stale=stale)
    pfx.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".hapla-", dir=pfx.parent)))
    return {sfx: tmp / f"output{sfx}" for sfx in sfxs}


### Publish outputs and remove stale optional files with rollback on failure
def commitOutputs(pfx, out, *, stale=_OPTIONAL):
    if not out:
        return
    pfx = resolveOutput(pfx)
    tmp = next(iter(out.values())).parent
    moved, saved = [], []
    try:
        for sfx, pth in out.items():
            if not pth.is_file():
                raise RuntimeError(f"Incomplete output set: {sfx}")
        for sfx in dict.fromkeys((*out, *stale)):
            dst = Path(f"{pfx}{sfx}")
            if dst.is_symlink() or (dst.exists() and not dst.is_file()):
                raise ValueError(f"Output must be a regular file: {dst}")
        for sfx in dict.fromkeys((*out, *stale)):
            dst = Path(f"{pfx}{sfx}")
            if dst.exists():
                old = tmp / f"previous{sfx}"
                os.replace(dst, old)
                saved.append((old, dst))
        for sfx, pth in out.items():
            dst = Path(f"{pfx}{sfx}")
            os.replace(pth, dst)
            moved.append(dst)
    except BaseException:
        for dst in reversed(moved):
            try:
                dst.unlink(missing_ok=True)
            except OSError:
                pass
        for old, dst in reversed(saved):
            try:
                os.replace(old, dst)
            except OSError:
                pass
        raise


### Use the same compact header in the console and log
def headerRows(cmd, args):
    rows = [f"hapla v{__version__}", f"hapla {cmd}"]
    if cmd == "cluster":
        size = (
            f"adaptive ({args.min_size:,}-{args.max_size:,})"
            if args.adaptive
            else (
                f"{args.size:,}"
                if args.size is not None
                else (f"{args.length:,} bp" if args.length is not None else "predefined")
            )
        )
        rows.append(f"Size: {size}")
    elif cmd == "admix":
        rows.append(f"K: {args.K:,}, Seed: {args.seed:,}")
    elif cmd == "deconv":
        rows.append(f"Ancestries: {args.K:,}")
    rows.append(f"Threads: {args.threads:,}")
    bar = "-" * max(64, *map(len, rows))
    return [bar, *rows, bar, ""]


### Print the command header before native diagnostics
def printHeader(cmd, args):
    print("\n".join(headerRows(cmd, args)), flush=True)


### Keep completed stage timings at a shared column
def printTiming(name, sec):
    print(f"{name:<48} ({sec:,.1f}s)", flush=True)


### Show missingness only when assignments are absent
def printMissing(n, total):
    if n:
        print(f"Missing assignments: {n:,} ({100 * n / total:.2f}%)", flush=True)


### Summarize runtime and actual files without repeating their prefix
def outputRows(pfx, out, sec):
    files = ", ".join([s for s in out if s != ".log"] + [".log"])
    return [
        f"\nTime elapsed: {sec:,.1f}s",
        f"Output prefix: {pfx}",
        textwrap.fill(
            f"Files: {files}", width=100, subsequent_indent="       ", break_on_hyphens=False
        ),
    ]


### Report the published outputs once
def printDone(pfx, out, sec):
    print("\n".join(outputRows(pfx, out, sec)), flush=True)


### Format plain log values without JSON punctuation or excessive precision
def logValue(val):
    if hasattr(val, "item") and getattr(val, "size", 1) == 1:
        val = val.item()
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, Integral):
        return f"{val:,}"
    if isinstance(val, Real):
        return f"{val:.12g}"
    if isinstance(val, (list, tuple)):
        return ", ".join(map(logValue, val))
    return str(val)


### Write readable statistics and compact iteration tables
def logRows(data, pad="  "):
    empty = {
        "missing_assignments",
        "all_missing_windows",
        "capped_windows",
        "empty_windows",
        "unobserved_samples",
        "excluded_windows",
        "phase_corrections",
        "recoveries",
        "stalled",
    }
    words = {
        "htslib": "HTSlib",
        "io": "I/O",
        "mib": "MiB",
        "em": "EM",
        "sqp": "SQP",
        "svd": "SVD",
        "snp": "SNP",
        "p": "P",
        "q": "Q",
        "pca": "PCA",
        "grm": "GRM",
        "hsm": "HSM",
        "loglike": "log-like",
    }
    for key, val in data.items():
        if val is None or (isinstance(val, list) and not val):
            continue
        if key in empty and not val:
            continue
        name = " ".join(
            words.get(s, s) for s in key.replace("log_likelihood", "loglike").split("_")
        )
        name = name[0].upper() + name[1:]
        if isinstance(val, dict):
            yield f"\n{pad}{name}:"
            yield from logRows(val, pad + "  ")
        elif key == "history":
            cols = [k for k in val[0] if any(row[k] is not None for row in val)]
            if "batches" in cols and all(r["batches"] == val[0]["batches"] for r in val):
                cols.remove("batches")
            ll = "log_likelihood" if "log_likelihood" in cols else "loglike"
            if "objective" in cols and all(r["objective"] == r[ll] for r in val):
                cols.remove("objective")
            labels = {
                "iteration": "Iteration",
                "loglike": "Log-like",
                "log_likelihood": "Log-like",
                "objective": "Objective",
                "improvement": "Gain/obs",
                "batches": "Batches",
            }
            rows = [[labels[k] for k in cols]] + [
                ["-" if r[k] is None else logValue(r[k]) for k in cols] for r in val
            ]
            widths = [max(len(row[i]) for row in rows) for i in range(len(cols))]
            yield f"\n{pad}History:"
            for row in rows:
                yield pad + "  ".join(s.rjust(w) for s, w in zip(row, widths))
            yield ""
        elif key == "chromosome_weights":
            yield f"\n{pad}Chromosome      Runs    Observations    Weight"
            for chrom, runs, obs, w in val:
                text = "NA" if w is None else f"{w:.4f}"
                yield f"{pad}{chrom:<10}  {runs:>8,}  {obs:>14,}  {text:>8}"
            yield ""
        elif key == "files":
            for i, row in enumerate(val, 1):
                yield f"\n{pad}File {i}:"
                yield from logRows(row, pad + "  ")
        elif key == "diagnostics":
            yield f"\n{pad}Input notes:"
            yield from (pad + "  " + line for line in val)
            yield ""
        else:
            text = f"{val:,.3f}" if key.endswith("seconds") else logValue(val)
            if key == "stop":
                text = text.replace("_", " ")
            yield f"{pad}{name + ':':<30} {text}"


### Record the command and results without duplicating all default options
def writeLog(out, cmd, args, stats, pfx=None):
    rows = headerRows(cmd, args)
    rows.append(f"Date: {datetime.now().astimezone().isoformat(timespec='seconds')}")
    rows.append(f"Directory: {os.getcwd()}")
    if hasattr(args, "_cmd"):
        rows.append(f"Command: {shlex.join(args._cmd)}")
    else:
        rows.append("\nOptions:")
        rows.extend(
            logRows({k: v for k, v in vars(args).items() if v is not None and v is not False})
        )
    rows.append("\nResults:")
    rows.extend(
        logRows({k: v for k, v in stats.items() if k not in ("threads", "elapsed_seconds")})
    )
    rows.extend(outputRows(args.out if pfx is None else pfx, out, stats["elapsed_seconds"]))
    Path(out[".log"]).write_text("\n".join(rows) + "\n", encoding="utf-8")


### Consolidate only the two known PP notices while preserving other diagnostics
def headerNotes(text):
    pp = {
        "[W::bcf_hdr_check_sanity] PP should be declared as Number=G",
        "[W::bcf_hdr_check_sanity] PP should be declared as Type=Integer",
    }
    notes = []
    for line in text.splitlines():
        if line in pp:
            line = "Note: Nonstandard FORMAT/PP header ignored. Only GT is read."
            if line in notes:
                continue
        notes.append(line)
    return notes


### Capture startup diagnostics before launching any window workers
def openReader(stack, path, threads):
    from hapla.vcf_cy import Reader

    # HTSlib has no per-reader log callback. Restore stderr even on header failure
    with tempfile.TemporaryFile() as tmp:
        sys.stdout.flush()
        sys.stderr.flush()
        fd = os.dup(2)
        try:
            os.dup2(tmp.fileno(), 2)
            src = stack.enter_context(Reader(path, threads, save=True))
        finally:
            try:
                os.dup2(fd, 2)
            finally:
                os.close(fd)
            tmp.seek(0)
            notes = headerNotes(tmp.read().decode("utf-8", errors="replace"))
            for line in notes:
                print(line, file=sys.stderr, flush=True)
    return src, notes


### Leave room for two tasks per worker within the input budget
def batchSize(b_win, n_req, b_in, b_buf, workers):
    return max(1, min(n_req, b_in // b_win, b_buf // (2 * workers * b_win)))


### Bound submitted inputs and write results in their original order
def runBatches(batches, fit, write, *, workers, par, b_buf):
    if not par:
        for batch in batches:
            write(fit(batch))
        return
    pending = deque()
    queued = 0
    limit = 4 * workers
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hapla") as pool:
        try:
            for batch in batches:
                size = batch[0]
                if size > b_buf:
                    raise ValueError("A task exceeds the input budget. Increase --buffer-mb")
                while pending and (
                    pending[0][0].done() or len(pending) >= limit or queued + size > b_buf
                ):
                    future, used = pending.popleft()
                    write(future.result())
                    queued -= used
                pending.append((pool.submit(fit, batch), size))
                queued += size
                del batch
            while pending:
                future, _ = pending.popleft()
                write(future.result())
        except BaseException:
            for future, _ in pending:
                future.cancel()
            raise
