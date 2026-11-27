"""Paired chromosome inputs must match independent clustering runs."""

__author__ = "Jonas Meisner"

import gzip
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import TemporaryTests, command, toBcf, writeVcf

from hapla.formats import outputSuffixes
from hapla.main import main


### Check paired inputs, per-file reporting, and output protection
class ClusterInputTests(TemporaryTests):
    def fixture(self):
        rng = np.random.default_rng(713)
        paths, starts = [], []
        for chrom, n in (("2", 27), ("1", 35)):
            vcf = self.root / f"data.chr{chrom}.vcf"
            bcf = vcf.with_suffix(".bcf")
            G = rng.integers(0, 2, (n, 6), dtype=np.uint8)
            G[5, 0] = 255
            rows = [
                (
                    chrom,
                    10 * (j + 1),
                    tuple(f"{a}|{b}".replace("255", ".") for a, b in row.reshape(3, 2)),
                )
                for j, row in enumerate(G)
            ]
            writeVcf(vcf, rows)
            toBcf(vcf, bcf)
            win = vcf.with_suffix(".wix")
            win.write_text(f"0\n{n // 2}\n")
            paths.append(bcf)
            starts.append(win)
        return paths, starts

    def test_paired_files_match_separate_runs_for_all_window_modes(self):
        paths, starts = self.fixture()
        gmap = self.root / "map"
        gmap.write_text("1 1 0\n1 1000 1\n2 1 0\n2 1000 1\n")
        sfxs = [s for s in outputSuffixes(True, True) if s != ".log"]
        for tag, options in (
            ("fixed", ["--size", 8, "--step", 4]),
            ("physical", ["--length", 90]),
            ("adaptive", ["--adaptive", "--min-size", 4, "--max-size", 16, "--map", gmap]),
            ("windows", []),
        ):
            common = ["--min-mac", 1, "--medians", "--plink", "--buffer-mb", 1, *options]
            refs = [self.root / f"{tag}.single{i}" for i in range(2)]
            for pth, pfx, win in zip(paths, refs, starts):
                win = ["--windows", win] if tag == "windows" else []
                command("cluster", "--bcf", pth, "--out", pfx, *common, *win)
            for nt, shared in ((1, False), (4, False), (4, True)):
                pfx = self.root / f"{tag}.batch{nt}.{shared}"
                outs = [Path(f"{pfx}.file{i}") for i in (1, 2)]
                win = ["--windows", *starts] if tag == "windows" else []
                base = ["cluster", "--bcf", *paths, "--threads", nt, *common, *win]
                res = command(*base, "--out", *([pfx] if shared else outs))
                self.assertEqual(res.stdout.count("\nhapla cluster\n"), 1)
                self.assertEqual(res.stdout.count("Time elapsed:"), 2)
                self.assertIn(f"File 1/2: {paths[0]}\n", res.stdout)
                self.assertIn(f"\n\nFile 2/2: {paths[1]}\n", res.stdout)
                for pth, pfx, ref in zip(paths, outs, refs):
                    for sfx in sfxs:
                        self.assertEqual(
                            Path(f"{pfx}{sfx}").read_bytes(),
                            Path(f"{ref}{sfx}").read_bytes(),
                            (tag, nt, pth, sfx),
                        )
                    self.assertIn(str(pth), Path(f"{pfx}.log").read_text())

    def test_defaults_and_independent_elapsed_times(self):
        paths, _ = self.fixture()
        vcf = paths[0].with_suffix(".vcf")
        gz = Path(f"{vcf}.gz")
        with gzip.open(gz, "wb") as dst:
            dst.write(vcf.read_bytes())
        res = command("cluster", "--vcf", gz, paths[1], "--size", 8, "--min-mac", 1, cwd=self.root)
        for pth in paths:
            self.assertTrue(pth.with_suffix(".bca").is_file())
        self.assertEqual(res.stdout.count("Time elapsed:"), 2)
        command("cluster", "--bcf", paths[0], "--size", 8, "--min-mac", 1, cwd=self.root)
        self.assertTrue((self.root / "hapla.cluster.bca").is_file())

        # Wall-clock gaps between files must not enter either file's elapsed time
        argv = ["hapla", "cluster", "--bcf", *map(str, paths), "--size", "8", "--min-mac", "1"]
        text = StringIO()
        with (
            patch(
                "sys.argv", argv + ["--out", str(self.root / "timed1"), str(self.root / "timed2")]
            ),
            patch("hapla.cluster.perf_counter", side_effect=[10, 15, 100, 102]),
            redirect_stdout(text),
        ):
            main()
        self.assertEqual(
            [row for row in text.getvalue().splitlines() if row.startswith("Time elapsed:")],
            ["Time elapsed: 5.0s", "Time elapsed: 2.0s"],
        )

    def test_mismatched_lists_and_missing_files_leave_outputs_untouched(self):
        paths, starts = self.fixture()
        outs = [self.root / "out1", self.root / "out2"]
        target = Path(f"{outs[0]}.bca")
        target.write_bytes(b"previous")
        for options, message in (
            (["--out", "", "--size", 8], "filename"),
            (["--out", str(self.root) + "/", "--size", 8], "filename"),
            (["--out", *outs, "extra", "--size", 8], "output counts differ"),
            (["--out", *outs, "--windows", starts[0]], "window counts differ"),
            (["--out", *outs, "--windows", *starts, starts[0]], "window counts differ"),
            (["--out", outs[0], outs[0], "--size", 8], "must be distinct"),
            (["--out", *outs, "--windows", starts[0], self.root / "absent"], "does not exist"),
        ):
            res = command("cluster", "--bcf", *paths, *options, success=False)
            self.assertIn(message, res.stderr)
            self.assertEqual(target.read_bytes(), b"previous")
        res = command(
            "cluster",
            "--bcf",
            paths[0],
            self.root / "absent.bcf",
            "--out",
            *outs,
            "--size",
            8,
            success=False,
        )
        self.assertIn("existing phased VCF/BCF", res.stderr)
        self.assertEqual(target.read_bytes(), b"previous")
        self.assertFalse(Path(f"{outs[1]}.bca").exists())
        self.assertFalse(list(self.root.glob(".hapla-*")))

    def test_all_inputs_are_protected_and_window_bounds_are_checked(self):
        paths, starts = self.fixture()
        outs = [self.root / "out1", self.root / "out2"]
        src = Path(f"{outs[0]}.bca")
        src.write_bytes(paths[1].read_bytes())
        res = command("cluster", "--bcf", paths[0], src, "--out", *outs, "--size", 8, success=False)
        self.assertIn("conflicts with input", res.stderr)
        self.assertEqual(src.read_bytes(), paths[1].read_bytes())
        src.unlink()
        base = ["cluster", "--bcf", *paths, "--out", *outs]
        win = Path(f"{outs[0]}.bcm")
        win.write_text("0\n16\n")
        res = command(*base, "--windows", starts[0], win, success=False)
        self.assertIn("conflicts with input", res.stderr)
        self.assertEqual(win.read_text(), "0\n16\n")
        self.assertFalse(src.exists())
        starts[1].write_text("0\n1000\n")
        res = command(*base, "--windows", *starts, "--min-mac", 1, success=False)
        self.assertIn(str(paths[1]), res.stderr)
        self.assertIn("exceeds the genotype record count", res.stderr)
        self.assertTrue(src.is_file())
        self.assertFalse(Path(f"{outs[1]}.bca").exists())
        self.assertFalse(list(self.root.glob(".hapla-*")))
