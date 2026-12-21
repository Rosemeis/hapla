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
                outs = [Path(f"{pfx}.chr{i}") for i in (1, 2)]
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
        custom = self.root / "custom"
        command(
            "cluster",
            "--bcf",
            *paths,
            "--size",
            8,
            "--min-mac",
            1,
            "--out",
            custom,
            "--prefix",
            "part",
        )
        for i in (1, 2):
            self.assertTrue(Path(f"{custom}.part{i}.bca").is_file())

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
            (["--out", self.root / "bad", "--prefix", "../bad", "--size", 8], "filename"),
            (["--out", self.root / "bad", "--prefix", "", "--size", 8], "filename"),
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

    def test_sparse_contig_idx_header_and_tail_drop_validation(self):
        from hapla import vcf_cy

        # Valid VCF/BCF with sparse IDX= contig numbers must not crash Reader
        vcf = self.root / "sparse.vcf"
        vcf.write_text(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=chr1,IDX=5>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\n"
            "chr1\t100\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\t1|0\n"
            "chr1\t200\t.\tC\tT\t.\tPASS\t.\tGT\t1|1\t0|0\n"
        )
        bcf = self.root / "sparse.bcf"
        toBcf(vcf, bcf, mode=b"wb")
        for path in (vcf, bcf):
            with vcf_cy.Reader(path) as reader:
                G = np.empty((4, 4), dtype=np.uint8)
                pos = np.empty(4, dtype=np.int64)
                contigs = np.empty(4, dtype=np.int32)
                miss = np.empty(4, dtype=np.uint8)
                n = reader.readInto(G, pos, contigs, miss)
                chrom = reader.contigs[contigs[0]]
            self.assertEqual(n, 2)
            self.assertEqual(chrom, "chr1")
            np.testing.assert_array_equal(pos[:2], [100, 200])
            np.testing.assert_array_equal(G[:2], [[0, 1, 1, 0], [1, 1, 0, 0]])

        # --tail drop must be rejected whenever --size is omitted (including --windows)
        paths, starts = self.fixture()
        res = command(
            "cluster",
            "--bcf",
            paths[0],
            "--windows",
            starts[0],
            "--tail",
            "drop",
            "--out",
            self.root / "tailbad",
            success=False,
        )
        self.assertIn("--tail drop requires --size", res.stderr)

        # BGZF block-truncated BCF (missing 28-byte EOF marker) must be rejected
        trunc = self.root / "trunc.bcf"
        raw_bcf = Path(paths[0]).read_bytes()
        trunc.write_bytes(raw_bcf[:-28])
        with self.assertRaisesRegex(ValueError, "Truncated BGZF/BCF"):
            vcf_cy.Reader(trunc)
        res_t = command(
            "cluster", "--bcf", trunc, "--size", 2, "--out", self.root / "trunc_out", success=False
        )
        self.assertIn("Truncated BGZF/BCF", res_t.stderr)

        # INFO/GT without FORMAT/GT must be rejected at header validation
        info_gt = self.root / "info_gt.vcf"
        info_gt.write_text(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=1>\n"
            '##INFO=<ID=GT,Number=1,Type=String,Description="Not format">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\n"
        )
        with self.assertRaisesRegex(ValueError, "FORMAT/GT"):
            vcf_cy.Reader(info_gt)

        # --max-iterations > INT32_MAX and empty --map "" must raise ValueError cleanly
        from hapla import packed_cy

        G0 = np.zeros((2, 4), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "32-bit"):
            packed_cy.fitWindow(G0, n_iter=3_000_000_000)
        res_it = command(
            "cluster",
            "--bcf",
            paths[0],
            "--size",
            2,
            "--max-iterations",
            3_000_000_000,
            "--out",
            self.root / "bad_iter",
            success=False,
        )
        self.assertIn("--max-iterations", res_it.stderr)
        res_map = command(
            "cluster",
            "--bcf",
            paths[0],
            "--adaptive",
            "--map",
            "",
            "--out",
            self.root / "bad_map",
            success=False,
        )
        self.assertIn("must not be empty", res_map.stderr)

        # Fast VCF parser must match HTSlib on NUL bytes, INFO tags, and non-GT sample subfields
        hdr = (
            b"##fileformat=VCFv4.2\n"
            b"##contig=<ID=1>\n"
            b'##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency">\n'
            b'##INFO=<ID=DB,Number=0,Type=Flag,Description="dbSNP">\n'
            b'##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            b'##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
            b'##FORMAT=<ID=DS,Number=1,Type=Float,Description="Dosage">\n'
            b"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\n"
        )
        for name, body in (
            ("nul_chr.vcf", b"1\x00junk\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0|1\n"),
            ("nul_id.vcf", b"1\t10\trs1\x00x\tA\tG\t.\tPASS\t.\tGT\t0|1\n"),
            ("nul_qual.vcf", b"1\t10\t.\tA\tG\t10\x00x\tPASS\t.\tGT\t0|1\n"),
            ("nul_info.vcf", b"1\t10\t.\tA\tG\t.\tPASS\tAF=0.5\x00x\tGT\t0|1\n"),
            ("nul_fmt.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP\x00x\t0|1:5\n"),
            ("nul_samp.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP\t0|1:5\x00x\n"),
            ("trail_fmt1.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:\t0|1\n"),
            ("trail_fmt2.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP:\t0|1:5\n"),
            ("dup_fmt1.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:GT\t0|1:0|1\n"),
            ("dup_fmt2.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP:DP\t0|1:5:6\n"),
            ("undef_info.vcf", b"1\t10\t.\tA\tG\t.\tPASS\tNOPE=1\tGT\t0|1\n"),
            ("cr_info.vcf", b"1\t10\t.\tA\tG\t.\tPASS\tDB\rx\tGT\t0|1\n"),
            ("bad_fmt_int.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP\t0|1:abc\n"),
            ("bad_fmt_flt.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DS\t0|1:xyz\n"),
            ("extra_colon.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP\t0|1:5:99\n"),
            ("cr_samp.vcf", b"1\t10\t.\tA\tG\t.\tPASS\t.\tGT:DP\t0|1:5\rx\n"),
        ):
            bad_vcf = self.root / name
            bad_vcf.write_bytes(hdr + body)
            with vcf_cy.Reader(bad_vcf) as reader:
                with self.assertRaises((OSError, ValueError), msg=name):
                    reader.readInto(
                        np.empty((2, 2), np.uint8),
                        np.empty(2, np.int64),
                        np.empty(2, np.int32),
                        np.empty(2, np.uint8),
                    )

        # Valid INFO tags, truncated trailing FORMAT subfields, and valid DP/DS must stay accepted
        good_vcf = self.root / "good_subfields.vcf"
        good_vcf.write_bytes(
            hdr
            + b"1\t10\t.\tA\tG\t.\tPASS\tAF=0.25;DB\tGT:DP:DS\t0|1:12:1.0\n"
            + b"1\t20\t.\tA\tG\t.\tPASS\tDB\tGT:DP:DS\t1|0:.\n"
            + b"1\t30\t.\tA\tG\t.\tPASS\t.\tGT:DP\t1|1\n"
        )
        with vcf_cy.Reader(good_vcf) as reader:
            G_v = np.empty((4, 2), np.uint8)
            pos_v = np.empty(4, np.int64)
            c_v = np.empty(4, np.int32)
            m_v = np.empty(4, np.uint8)
            self.assertEqual(reader.readInto(G_v, pos_v, c_v, m_v), 3)
            np.testing.assert_array_equal(G_v[:3], [[0, 1], [1, 0], [1, 1]])
