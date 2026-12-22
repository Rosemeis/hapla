"""Parallel scheduling must respect memory limits without starving available workers."""

__author__ = "Jonas Meisner"

import json
import os
import subprocess
import sys
import threading
import unittest
from contextlib import ExitStack, nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from helpers import TemporaryTests, command, writeVcf

import hapla
from hapla.runtime import batchSize, openReader, runBatches


### Check reader diagnostics and command output
class OutputTests(TemporaryTests):
    def test_header_notes_preserve_other_diagnostics_and_restore_stderr(self):
        warning = "[W::bcf_hdr_check_sanity] PP should be declared as "
        other = "[W::vcf_parse] Undefined contig\n[E::bcf_hdr_read] Invalid header"

        def reader(*args, **kwargs):
            os.write(2, f"{warning}Number=G\n{warning}Type=Integer\n{other}\n".encode())
            if fail:
                raise ValueError("Invalid header")
            return nullcontext(None)

        for fail in (False, True):
            text, fd = StringIO(), os.fstat(2)
            with ExitStack() as stack, redirect_stderr(text), patch("hapla.vcf_cy.Reader", reader):
                if fail:
                    with self.assertRaisesRegex(ValueError, "Invalid header"):
                        openReader(stack, "fixture", 0)
                else:
                    _, notes = openReader(stack, "fixture", 0)
                    self.assertEqual("\n".join(notes) + "\n", text.getvalue())
            self.assertEqual((os.fstat(2).st_dev, os.fstat(2).st_ino), (fd.st_dev, fd.st_ino))
            self.assertEqual(text.getvalue().count("Only GT is read."), 1)
            self.assertIn(other, text.getvalue())

    def test_unused_pp_does_not_change_gt_results_or_crowd_output(self):
        src, pp = self.root / "gt.vcf", self.root / "pp.vcf"
        writeVcf(src, [("1", 1, ("0|0", "0|1", "1|1"))])
        txt = src.read_text().replace(
            "#CHROM", '##FORMAT=<ID=PP,Number=1,Type=Float,Description="PP">\n#CHROM'
        )
        txt = txt.replace("\tGT\t0|0\t0|1\t1|1", "\tGT:PP\t0|0:0.1\t0|1:0.2\t1|1:0.3")
        pp.write_text(txt)
        payloads = []
        for path in (src, pp):
            out = self.root / path.stem
            res = command("cluster", "--vcf", path, "--size", 1, "--out", out)
            self.assertIn("\nhapla cluster\nSize: 1\nThreads: 1\n", res.stdout)
            payloads.append(Path(f"{out}.bca").read_bytes())
            self.assertEqual(res.stdout.count("Time elapsed:"), 1)
            self.assertNotIn("\r", res.stdout)
            self.assertNotIn("Missing assignments", res.stdout)
            self.assertNotIn(".bcm", res.stdout)
            log = Path(f"{out}.log").read_text()
            self.assertIn("Command: hapla cluster", log)
            self.assertNotIn('"statistics"', log)
            if res.stderr:
                self.assertIn("Only GT is read.", res.stderr)
                self.assertIn(res.stderr.strip(), log)
        self.assertEqual(*payloads)

    def test_command_names_and_double_dash_prefix(self):
        self.assertIn("{cluster,predict,struct,admix,local,deconv,eval}", command("--help").stdout)
        self.assertIn(f"v{hapla.__version__}", command("--", "local", "--version").stdout)
        self.assertIn("usage: hapla local", command("--", "local").stdout)
        self.assertIn("invalid choice", command("--", "--version", success=False).stderr)

    def test_output_conflicts_and_rollback(self):
        from hapla.runtime import commitOutputs, stageOutputs

        # Path traversal through a nonexistent parent must not bypass conflict or regular checks
        inp = self.root / "input.vcf"
        inp.write_text("source\n")
        hard = self.root / "trav.bca"
        os.link(inp, hard)
        trav = self.root / "nonexistent" / ".." / "trav"
        with ExitStack() as stack:
            with self.assertRaisesRegex(ValueError, "conflicts with input"):
                stageOutputs(stack, trav, [".bca"], [inp])
        self.assertFalse((self.root / "nonexistent").exists())
        sym = self.root / "sym.bca"
        sym.symlink_to(inp)
        with ExitStack() as stack:
            with self.assertRaisesRegex(ValueError, "regular file"):
                stageOutputs(stack, self.root / "nonexistent" / ".." / "sym", [".bca"], [])
        self.assertFalse((self.root / "nonexistent").exists())

        # Rollback must still restore prior backups even if cleanup of a staged target fails
        pfx = self.root / "out"
        a, b = Path(f"{pfx}.a"), Path(f"{pfx}.b")
        a.write_text("old-a")
        b.write_text("old-b")
        real_replace = os.replace
        real_unlink = Path.unlink
        calls = [0]

        def fail_second_replace(src, dst):
            calls[0] += 1
            if calls[0] == 4 and Path(dst).resolve() == b.resolve():
                raise OSError("simulated replace failure")
            return real_replace(src, dst)

        def fail_target_unlink(self_path, missing_ok=False):
            if self_path.resolve() == a.resolve():
                raise OSError("simulated unlink failure")
            return real_unlink(self_path, missing_ok=missing_ok)

        with ExitStack() as stack:
            staged = stageOutputs(stack, pfx, [".a", ".b"], [])
            staged[".a"].write_text("new-a")
            staged[".b"].write_text("new-b")
            with (
                patch("hapla.runtime.os.replace", side_effect=fail_second_replace),
                patch.object(Path, "unlink", fail_target_unlink),
                self.assertRaisesRegex(OSError, "simulated replace failure"),
            ):
                commitOutputs(pfx, staged)
        self.assertEqual(a.read_text(), "old-a")
        self.assertEqual(b.read_text(), "old-b")


### Check thread budgets and bounded scheduling
class SchedulingTests(unittest.TestCase):
    def test_thread_budget_overrides_inherited_runtime_settings(self):
        code = """
import ctypes
import json
import os
import sys
from hapla.main import main
sys.argv = "hapla local --threads 3 --clusters a --qfile q --pfile p --min-length 1".split()
try:
    main()
except SystemExit as err:
    assert err.code == 2
from hapla import local_cy
lib = ctypes.CDLL(local_cy.__file__)
print(json.dumps([
    lib.omp_get_max_threads(), lib.omp_get_thread_limit(),
    lib.omp_get_dynamic(), lib.omp_get_max_active_levels(),
    [os.environ[k] for k in ('OPENBLAS_NUM_THREADS', 'OPENBLAS_DEFAULT_NUM_THREADS',
     'BLIS_NUM_THREADS', 'GOTO_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
     'NUMEXPR_MAX_THREADS', 'VECLIB_MAXIMUM_THREADS', 'FLEXIBLAS_NUM_THREADS',
     'AOCL_NUM_THREADS', 'NVPL_BLAS_NUM_THREADS')],
    any(k in os.environ for k in ('MKL_DOMAIN_NUM_THREADS', 'OMP_NESTED',
        'KMP_ALL_THREADS', 'KMP_DEVICE_THREAD_LIMIT', 'KMP_TEAMS_THREAD_LIMIT',
        'BLIS_IC_NT', 'BLIS_JC_NT', 'BLIS_JR_NT', 'BLIS_IR_NT')),
]))
"""
        env = dict(
            os.environ,
            PYTHONPATH=str(Path(hapla.__file__).resolve().parent.parent),
            OMP_THREAD_LIMIT="1",
            OMP_DYNAMIC="TRUE",
            OMP_MAX_ACTIVE_LEVELS="8",
            OMP_NESTED="TRUE",
            KMP_ALL_THREADS="64",
            KMP_DEVICE_THREAD_LIMIT="64",
            KMP_TEAMS_THREAD_LIMIT="64",
            MKL_DOMAIN_NUM_THREADS="MKL_DOMAIN_ALL=99",
            BLIS_NUM_THREADS="99",
            BLIS_IC_NT="64",
            BLIS_JC_NT="64",
            GOTO_NUM_THREADS="99",
            OPENBLAS_DEFAULT_NUM_THREADS="99",
            FLEXIBLAS_NUM_THREADS="99",
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        self.assertEqual(json.loads(res.stdout.splitlines()[-1]), [3, 3, 0, 1, ["1"] * 11, False])
        self.assertIn("bca file doesn't exist", res.stderr)
        self.assertNotIn("OMP:", res.stderr)
        self.assertNotIn("KMP:", res.stderr)

    def test_configure_threads_updates_loaded_openmp_and_blas_runtimes(self):
        code = """
import ctypes
import json
import numpy as np
from numpy.linalg import _umath_linalg
from hapla import sharing_cy
from hapla.runtime import configureThreads
before = sharing_cy.maxThreads()
configureThreads(2, blas=1)
after = sharing_cy.maxThreads()
lib = ctypes.CDLL(_umath_linalg.__file__)
get = None
for prefix in ('', 'scipy_'):
    for suffix in ('', '64_'):
        get = getattr(lib, prefix + 'openblas_get_num_threads' + suffix, None)
        if get is not None:
            break
    if get is not None:
        break
print(json.dumps([before, after, None if get is None else get()]))
"""
        env = dict(
            os.environ,
            PYTHONPATH=str(Path(hapla.__file__).resolve().parent.parent),
            OMP_NUM_THREADS="4",
            OMP_THREAD_LIMIT="4",
            OPENBLAS_NUM_THREADS="4",
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        before, after, blas = json.loads(res.stdout)
        self.assertEqual(before, 4)
        self.assertEqual(after, 2)
        self.assertIn(blas, (None, 1))

    def test_blas_limit_preserves_native_threads(self):
        code = """
import ctypes
import json
from hapla.runtime import blasThreads, configureThreads
configureThreads(3, blas=1)
blasThreads(1)
import numpy as np
from numpy.linalg import _umath_linalg
from hapla import admix_cy
lib = ctypes.CDLL(_umath_linalg.__file__)
get = None
for prefix in ('', 'scipy_'):
    for suffix in ('', '64_'):
        get = getattr(lib, prefix + 'openblas_get_num_threads' + suffix, None)
        if get is not None:
            break
    if get is not None:
        break
A = np.ones((32768, 6), np.float32)
A.T @ A
print(json.dumps([ctypes.CDLL(admix_cy.__file__).omp_get_max_threads(),
                  None if get is None else get()]))
"""
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=dict(os.environ, PYTHONPATH=str(Path(hapla.__file__).resolve().parent.parent)),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        native, blas = json.loads(res.stdout)
        self.assertEqual(native, 3)
        self.assertIn(blas, (None, 1))

    def test_adaptive_batches_allow_all_workers_to_run(self):
        workers, window_bytes, queue_bytes = 4, 4096, 65536
        count = batchSize(window_bytes, n_req=8, b_in=32768, b_buf=queue_bytes, workers=workers)
        ready = threading.Barrier(workers, timeout=5)
        threads, output = set(), []
        lock = threading.Lock()

        def fit(batch):
            with lock:
                threads.add(threading.get_ident())
            ready.wait()
            return batch[1]

        items = list(range(workers * 2))
        runBatches(
            ((count * window_bytes, i) for i in items),
            fit,
            output.append,
            workers=workers,
            par=True,
            b_buf=queue_bytes,
        )
        self.assertEqual(len(threads), workers)
        self.assertEqual(output, items)

    def test_queue_budget_bounds_prefetch_and_preserves_order(self):
        produced, peak = 0, 0
        output = []

        def inputs():
            nonlocal produced, peak
            for value in range(100):
                produced += 1
                peak = max(peak, produced - len(output))
                yield 4096, value

        runBatches(inputs(), lambda batch: batch[1], output.append, workers=4, par=True, b_buf=8192)

        # Two submitted batches and one producer batch may be retained
        self.assertLessEqual(peak, 3)
        self.assertEqual(output, list(range(100)))

    def test_thread_cap_overflow_and_check_args_order(self):
        from hapla.runtime import MAX_THREADS, configureThreads, threadPlan

        with self.assertRaises(ValueError):
            configureThreads(MAX_THREADS + 1)
        with self.assertRaises(ValueError):
            threadPlan(MAX_THREADS + 1, 4)

        # Excessive --threads and integer-overflow flags must fail cleanly with code 2
        for argv in (
            ("local", "--threads", "2147483648", "--clusters", "a", "--qfile", "q", "--pfile", "p"),
            (
                "deconv",
                "--threads",
                "2147483648",
                "--clusters",
                "a",
                "--path-filelist",
                "p",
                "--K",
                "2",
            ),
            ("struct", "--threads", "2147483648", "--clusters", "a", "--pca", "1"),
            ("cluster", "--threads", "2147483648", "--bcf", "a", "--size", "8"),
        ):
            res = command(*argv, success=False)
            self.assertEqual(res.returncode, 2)
            self.assertIn("error:", res.stderr)
            self.assertNotIn("Traceback", res.stderr)

        # Invalid arguments in local and deconv must reject before mutating OMP_NUM_THREADS
        for cmd_str in (
            "hapla local --threads 3 --clusters a --qfile q --pfile p --min-length 0",
            "hapla deconv --threads 3 --clusters a --path-filelist p --K 0",
        ):
            code = (
                "import os, sys\n"
                "from hapla.main import main\n"
                f"sys.argv = {cmd_str!r}.split()\n"
                "try:\n"
                "    main()\n"
                "except SystemExit as err:\n"
                "    assert err.code == 2\n"
                "print(os.environ.get('OMP_NUM_THREADS', ''))\n"
            )
            env = dict(
                os.environ,
                PYTHONPATH=str(Path(hapla.__file__).resolve().parent.parent),
                OMP_NUM_THREADS="7",
            )
            res = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            self.assertEqual(res.stdout.strip(), "7")


if __name__ == "__main__":
    unittest.main()
