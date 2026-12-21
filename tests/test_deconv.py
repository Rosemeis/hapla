"""Cluster and SNP ancestry-copy output contracts."""

__author__ = "Jonas Meisner"

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from helpers import TemporaryTests, command, readLog, toBcf, writeClusters, writeVcf

from hapla import deconv, vcf_cy
from hapla.formats import mapLabels
from hapla.identity import readIdentity


### Check ancestry expansion, native BCF alignment, and output publication
class DeconvolutionTests(TemporaryTests):
    def setUp(self):
        super().setUp()
        self.N, self.W, self.K = 3, 4, 2
        self.Z = np.array(
            [[0, 1, 1, 0, 0, 1], [1, 0, 0, 1, 1, 0], [0, 0, 1, 1, 0, 1], [1, 1, 0, 0, 1, 0]],
            np.uint8,
        )
        self.pfx = writeClusters(self.root, "input.chr1", self.Z, np.array([0, 2, 4, 6, 8]))
        self.path = self.root / "path"
        np.savetxt(
            self.path,
            np.array(
                [[0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 0, 1], [1, 1, 1, 1], [1, 1, 1, 1]]
            ),
            fmt="%d",
        )
        self.paths = self.root / "paths"
        self.paths.write_text(f"{self.path}\n")
        self.vcf = self.root / "input.vcf"
        writeVcf(
            self.vcf,
            [("1", i + 1, ("0|1", "1|0", "0|0")) for i in range(self.W)],
            samples=("s0", "s1", "s2"),
        )
        self.bcfs = self.root / "bcfs"
        self.bcfs.write_text(f"{self.vcf}\n")

    def call(self, *extra, success=True):
        return command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "--K",
            self.K,
            "--out",
            self.root / "out",
            *extra,
            success=success,
        )

    def test_cluster_output_retains_originals_and_masks_nonmatching_haplotypes(self):
        self.call("--include-original", "--min-fraction", "0")
        ids = Path(f"{self.root / 'out.chr1'}.ids").read_text().splitlines()
        self.assertEqual(ids, ["s0", "s1", "s2", "s0_0", "s0_1", "s1_0", "s1_1", "s2_0", "s2_1"])
        got = mapLabels(self.root / "out.chr1", self.W, len(ids))
        np.testing.assert_array_equal(got[:, : 2 * self.N], self.Z)
        self.assertEqual(got[0, 6], self.Z[0, 0])
        self.assertEqual(got[2, 6], 255)
        self.assertEqual(got[2, 7], 255)
        command(
            "admix",
            "--clusters",
            self.root / "out.chr1",
            "--K",
            "2",
            "--power",
            "1",
            "--out",
            self.root / "fit",
        )

    def test_support_and_short_tract_filters_apply_before_bcf_output(self):
        writeVcf(
            self.vcf,
            [("1", i + 1, ("0|1:0.1,0.9", "1|0:0.1,0.9", "0|0:0.1,0.9")) for i in range(self.W)],
            fields="GT:PP",
            samples=("s0", "s1", "s2"),
        )
        support = self.root / "support"
        prob = np.ones((2 * self.N, self.W))
        prob[0, 2] = 0.9
        np.savetxt(support, prob)
        supports = self.root / "supports"
        supports.write_text(f"{support}\n")
        self.call(
            "--format",
            "bcf",
            "--bcf-filelist",
            self.bcfs,
            "--support-filelist",
            supports,
            "--min-call-support",
            "0.95",
            "--min-tract-windows",
            "2",
            "--min-fraction",
            "0",
        )
        output = Path(f"{self.root / 'out.chr1'}.bcf")
        toBcf(output, self.root / "out.vcf", mode=b"w")
        rows = (self.root / "out.vcf").read_text().splitlines()
        self.assertFalse(any("ID=PP" in row for row in rows if row.startswith("##")))
        header = next(row for row in rows if row.startswith("#CHROM")).split("\t")
        s0 = header.index("s0_0")
        records = [row.split("\t") for row in rows if not row.startswith("#")]
        self.assertEqual(records[0][s0], "0|1")
        self.assertEqual(records[2][s0], ".|.")

    def test_bcf_removes_all_sample_fields_and_keeps_original_calls(self):
        writeVcf(
            self.vcf,
            [("1", i + 1, ("0|1:8", "1|0:9", "0|0:10")) for i in range(self.W)],
            fields="GT:DP",
            samples=("s0", "s1", "s2"),
        )
        self.call("--format", "both", "--bcf-filelist", self.bcfs, "--include-original")
        out = self.root / "decoded.vcf"
        toBcf(self.root / "out.chr1.bcf", out, mode=b"w")
        rows = [
            line.split("\t") for line in out.read_text().splitlines() if not line.startswith("#")
        ]
        self.assertTrue(all(row[8] == "GT" for row in rows))
        self.assertTrue(all(row[9:12] == ["0|1", "1|0", "0|0"] for row in rows))
        self.assertNotIn("ID=DP", out.read_text())

    def test_bcf_rejects_reordered_samples_and_shifted_coordinates(self):
        for names, shift, expected in (
            (("s1", "s0", "s2"), 0, "sample order"),
            (("s0", "s1", "s2"), 1, "coordinates"),
        ):
            with self.subTest(names=names, shift=shift):
                writeVcf(
                    self.vcf,
                    [("1", i + 1 + shift, ("0|1", "1|0", "0|0")) for i in range(self.W)],
                    samples=names,
                )
                res = self.call("--format", "bcf", "--bcf-filelist", self.bcfs, success=False)
                self.assertIn(expected, res.stderr)
                self.assertFalse((self.root / "out.chr1.bcf").exists())

    def test_failed_bcf_preserves_previous_cluster_outputs(self):
        self.call()
        paths = [
            self.root / f"out{s}"
            for s in (".filelist", ".log", ".chr1.bca", ".chr1.ids", ".chr1.win", ".chr1.ref")
        ]
        saved = [p.read_bytes() for p in paths]
        writeVcf(
            self.vcf,
            [("1", i + 1, ("0/1", "1|0", "0|0")) for i in range(self.W)],
            samples=("s0", "s1", "s2"),
        )
        res = self.call("--format", "both", "--bcf-filelist", self.bcfs, success=False)
        self.assertIn("phased", res.stderr)
        self.assertEqual([p.read_bytes() for p in paths], saved)
        self.assertFalse((self.root / "out.bcfs").exists())

    def test_outputs_cannot_overwrite_cluster_inputs(self):
        saved = Path(f"{self.pfx}.bca").read_bytes()
        res = self.call("--out", self.root / "input", success=False)
        self.assertIn("conflicts with input", res.stderr)
        self.assertEqual(Path(f"{self.pfx}.bca").read_bytes(), saved)

    def test_cluster_identity_and_window_bytes_are_preserved(self):
        self.call("--out", self.root / "nested" / "out")
        dst = self.root / "nested" / "out.chr1"
        self.assertEqual(Path(f"{dst}.win").read_bytes(), Path(f"{self.pfx}.win").read_bytes())
        src = readIdentity(self.pfx, (".bca", ".ids", ".win"))
        out = readIdentity(dst, (".bca", ".ids", ".win"))
        self.assertEqual(src["reference"], out["reference"])

    def test_filters_reject_invalid_labels_support_and_extra_rows(self):
        args = SimpleNamespace(
            K=2,
            min_call_support=0.5,
            homozygous_only=False,
            min_tract_windows=None,
            min_tract_bp=None,
        )
        for value in (65536, -2, 2):
            np.savetxt(self.path, np.full((6, 4), value), fmt="%d")
            with self.assertRaises(ValueError):
                deconv.filterPath(self.path, None, 3, 4, args)
        np.savetxt(self.path, np.zeros((7, 4)), fmt="%d")
        with self.assertRaisesRegex(ValueError, "dimensions"):
            deconv.filterPath(self.path, None, 3, 4, args)
        np.savetxt(self.path, np.zeros((6, 4)), fmt="%d")
        support = self.root / "support"
        np.savetxt(support, np.full((6, 4), 1.1))
        with self.assertRaisesRegex(ValueError, "support"):
            deconv.filterPath(self.path, support, 3, 4, args)
        args.min_tract_windows = 3
        out = deconv.filterPath(self.path, None, 3, 4, args, breaks=[2])
        np.testing.assert_array_equal(out, -1)

    def test_physical_tract_filter_uses_window_coordinates(self):
        args = SimpleNamespace(
            K=2,
            min_call_support=None,
            homozygous_only=False,
            min_tract_windows=None,
            min_tract_bp=None,
        )
        bounds = (np.array([1, 101, 201, 301]), np.array([100, 200, 300, 400]))
        args.min_tract_bp = 150
        out = deconv.filterPath(self.path, None, 3, 4, args, bounds=bounds)
        np.testing.assert_array_equal(out[:2], [[0, 0, 1, 1], [0, 0, 1, 1]])
        np.testing.assert_array_equal(out[2:4], -1)
        np.testing.assert_array_equal(out[4:], 1)
        args.min_tract_bp = 250
        out = deconv.filterPath(self.path, None, 3, 4, args, bounds=bounds)
        np.testing.assert_array_equal(out[:4], -1)
        np.testing.assert_array_equal(out[4:], 1)
        out = deconv.filterPath(self.path, None, 3, 4, args, breaks=[2], bounds=bounds)
        np.testing.assert_array_equal(out, -1)
        # Either threshold masks: two windows pass 150 bp but not three windows
        args.min_tract_bp, args.min_tract_windows = 150, 3
        out = deconv.filterPath(self.path, None, 3, 4, args, bounds=bounds)
        np.testing.assert_array_equal(out[:4], -1)
        np.testing.assert_array_equal(out[4:], 1)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            deconv.filterPath(self.path, None, 3, 4, args)

    def test_physical_tract_filter_runs_from_the_command_line(self):
        self.call("--min-tract-bp", "1", "--min-fraction", "0")
        self.assertIn("1", readLog(self.root / "out")["Min tract bp"])
        self.call("--min-tract-bp", "0", success=False)

    def test_native_expansion_and_counts_match_dense_reference(self):
        rng = np.random.default_rng(512)
        N, W, K = 7, 13, 3
        labels = rng.integers(4, size=(W, 2 * N), dtype=np.uint8)
        path = rng.integers(-1, K, size=(2 * N, W), dtype=np.int16)
        widths = rng.integers(1, 15, size=W, dtype=np.int64)
        counts = np.zeros((N, K), np.int64)
        vcf_cy.deconvWeights(path, widths, counts)
        expected = np.column_stack(
            [((path[::2] == k).astype(np.int64) + (path[1::2] == k)) @ widths for k in range(K)]
        )
        np.testing.assert_array_equal(counts, expected)
        selected = np.array([(i, k) for i in range(N) for k in range(K)], np.int32)
        for original in (False, True):
            expected = np.full((W, 2 * (len(selected) + N * original)), 255, np.uint8)
            off = 2 * N if original else 0
            if original:
                expected[:, :off] = labels
            for j, (i, k) in enumerate(selected):
                for h in (0, 1):
                    keep = path[2 * i + h] == k
                    expected[keep, off + 2 * j + h] = labels[keep, 2 * i + h]
            out = np.empty_like(expected)
            for beg in range(0, W, 5):
                end = min(W, beg + 5)
                vcf_cy.expandDeconv(labels[beg:end], path, selected, out[beg:end], beg, original)
            np.testing.assert_array_equal(out, expected)
        self.assertEqual(len(set(deconv.suffixes(["a.2", "b.2", "c.2_2"]))), 3)

    def test_native_path_and_support_parsers_handle_edge_cases(self):
        # Comments, CRLF, tabs, multi-space, leading zeros, +0/-0, 1/2/3-digit labels
        path_txt = self.root / "edge.path"
        path_txt.write_bytes(
            b"# header comment\r\n"
            b"   \t # indented comment\r\n"
            b"0  -1\t+0 -0 12 254 # inline comment\r\n"
            b"\r\n"
            b"001 10 99 100 0 254\n"
            b"# trailing comment\n"
        )
        arr = vcf_cy.readPathFile(path_txt, 2, 6, 255)
        expected = np.array([[0, -1, 0, 0, 12, 254], [1, 10, 99, 100, 0, 254]], np.int16)
        np.testing.assert_array_equal(arr, expected)

        # Round-trip through writePathFile matches byte-exact formatting
        out_path = self.root / "roundtrip.path"
        vcf_cy.writePathFile(out_path, arr)
        np.testing.assert_array_equal(np.loadtxt(out_path, dtype=np.int16), expected)
        np.testing.assert_array_equal(vcf_cy.readPathFile(out_path, 2, 6, 255), expected)

        # Reject invalid path tokens and dimension mismatches
        for bad in (
            b"0 1.0\n0 0\n",
            b"0 1a\n0 0\n",
            b"0 -\n0 0\n",
            b"0 99999999999999999999999\n0 0\n",
            b"0 -99999999999999999999999\n0 0\n",
            b"0 2\n0 0\n",
            b"0\n0 0\n",
            b"0 0 0\n0 0\n",
            b"",
            b"# only comment\n",
        ):
            path_txt.write_bytes(bad)
            with self.assertRaises(ValueError):
                vcf_cy.readPathFile(path_txt, 2, 2, 2)

        # Support parser: scientific notation, boundaries, exact dyadic threshold, comments, CRLF
        supp_txt = self.root / "edge.prob"
        supp_txt.write_bytes(
            b"# prob header\r\n"
            b"0.75 0.749999999999999 0.750000000000001 1. 0. 1e-3 # end\r\n"
            b"+0.75 -0.0 .96 7.5e-1 0.749999 1.000000000000000\n"
        )
        got = np.ones((2, 6), np.int16)
        vcf_cy.applySupportFile(supp_txt, got, 0.75)
        ref_prob = np.loadtxt(supp_txt, dtype=np.float64)
        exp = np.where(ref_prob < 0.75, -1, 1).astype(np.int16)
        np.testing.assert_array_equal(got, exp)

        # Non-dyadic threshold with clear margins and exact boundary thresholds 0.0 and 1.0
        for thr in (0.95, 0.0, 1.0):
            got = np.ones((2, 6), np.int16)
            vcf_cy.applySupportFile(supp_txt, got, thr)
            np.testing.assert_array_equal(got, np.where(ref_prob < thr, -1, 1).astype(np.int16))

        # Reject invalid support values including NaN, Inf, >1, <0, C99 hex floats, bad dims
        for bad in (
            b"0.5 1.000001\n0.5 0.5\n",
            b"0.5 -0.001\n0.5 0.5\n",
            b"0.5 nan\n0.5 0.5\n",
            b"0.5 inf\n0.5 0.5\n",
            b"0.5 0x1p-1\n0.5 0.5\n",
            b"0.5 abc\n0.5 0.5\n",
            b"0.5\n0.5 0.5\n",
            b"0.5 0.5 0.5\n0.5 0.5\n",
        ):
            supp_txt.write_bytes(bad)
            with self.assertRaises(ValueError):
                vcf_cy.applySupportFile(supp_txt, np.zeros((2, 2), np.int16), 0.5)

    def test_native_filters_expansion_and_bcf_edge_cases(self):
        # Homozygous filter rejects odd rows and masks heterozygous or missing pairs
        with self.assertRaises(ValueError):
            vcf_cy.filterHomozygous(np.zeros((3, 4), np.int16))
        hom = np.array([[0, 0, -1, 1], [0, 1, -1, 1]], np.int16)
        vcf_cy.filterHomozygous(hom)
        np.testing.assert_array_equal(hom, [[0, -1, -1, 1], [0, -1, -1, 1]])

        # Tract filter respects unsorted/duplicate segment breaks
        tr = np.array([[0, 0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 2, 2, 2]], np.int16)
        vcf_cy.filterTracts(tr, 3, breaks=[4, 2, 2])
        np.testing.assert_array_equal(tr, [[-1, -1, -1, -1, 1, 1, 1], [-1, -1, -1, -1, 2, 2, 2]])

        # Physical tract filter: span from first start to last end, masked runs untouched
        tr = np.array([[0, 0, 1, 1, 1, -1, 2], [3, 3, 3, 3, 3, 3, 3]], np.int16)
        beg, end = np.arange(7) * 100 + 1, np.arange(7) * 100 + 100
        vcf_cy.filterTracts(tr, 0, bounds=(beg, end), min_bp=250)
        np.testing.assert_array_equal(tr, [[-1, -1, 1, 1, 1, -1, -1], [3, 3, 3, 3, 3, 3, 3]])
        vcf_cy.filterTracts(tr, 0, breaks=[3], bounds=(beg, end), min_bp=350)
        np.testing.assert_array_equal(tr, [[-1, -1, -1, -1, -1, -1, -1], [-1, -1, -1, 3, 3, 3, 3]])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            vcf_cy.filterTracts(tr, 0, min_bp=1)
        with self.assertRaisesRegex(ValueError, "width"):
            vcf_cy.filterTracts(tr, 0, bounds=(beg[:3], end[:3]), min_bp=1)

        # Multi-tile (>64 windows) expandDeconv + duplicate selected + S=0 + deconvWeights
        rng = np.random.default_rng(77)
        N, W, K = 5, 130, 4
        labels = rng.integers(8, size=(W, 2 * N), dtype=np.uint8)
        path = np.repeat(rng.integers(-1, K, size=(2 * N, 13), dtype=np.int16), 10, axis=1)
        widths = rng.integers(1, 20, size=W, dtype=np.int64)
        counts = np.zeros((N, K), np.int64)
        vcf_cy.deconvWeights(path, widths, counts)
        expected_w = np.column_stack(
            [((path[::2] == k).astype(np.int64) + (path[1::2] == k)) @ widths for k in range(K)]
        )
        np.testing.assert_array_equal(counts, expected_w)

        # Duplicate (i, k) triggers safe fallback path
        dup_sel = np.array([[0, 0], [0, 0], [3, 2]], np.int32)
        out = np.empty((W, 2 * (N + len(dup_sel))), np.uint8)
        vcf_cy.expandDeconv(labels, path, dup_sel, out, 0, True)
        np.testing.assert_array_equal(out[:, : 2 * N], labels)
        np.testing.assert_array_equal(out[:, 2 * N : 2 * N + 2], out[:, 2 * N + 2 : 2 * N + 4])

        # S=0 with include_original=True copies original labels cleanly
        empty_sel = np.empty((0, 2), np.int32)
        out0 = np.empty((W, 2 * N), np.uint8)
        vcf_cy.expandDeconv(labels, path, empty_sel, out0, 0, True)
        np.testing.assert_array_equal(out0, labels)

        # Real compressed BCF (INT8 GT fast path), >64 windows, unphased hom/missing, BcfThreadPool
        bcf_in = self.root / "long.bcf"
        vcf_in = self.root / "long.vcf"
        gts = ("0|1", "0/0", "1/1", "./.", "1|0")
        writeVcf(vcf_in, [("1", w + 1, gts) for w in range(W)], samples=[f"s{i}" for i in range(N)])
        toBcf(vcf_in, bcf_in, mode=b"wb")
        sel = np.array([(i, k) for i in range(N) for k in range(2)], np.int32)
        cids = [f"s{i}_{k}" for i, k in sel]
        bcf_t1 = self.root / "long_t1.bcf"
        bcf_tp = self.root / "long_tp.bcf"
        vcf_cy.writeDeconvBcf(bcf_in, bcf_t1, path, sel, np.ones(W, np.int64), cids, True, 0)
        with vcf_cy.BcfThreadPool(2) as pool:
            vcf_cy.writeDeconvBcf(
                bcf_in, bcf_tp, path, sel, np.ones(W, np.int64), cids, True, 0, pool=pool
            )
        self.assertEqual(bcf_t1.read_bytes(), bcf_tp.read_bytes())
        with self.assertRaises(ValueError):
            vcf_cy.writeDeconvBcf(
                bcf_in, bcf_tp, path, sel, np.ones(W, np.int64), cids, True, 0, pool=pool
            )

        # Missing FORMAT/GT in header is rejected cleanly
        nogt = self.root / "nogt.vcf"
        nogt.write_text(
            "##fileformat=VCFv4.2\n"
            "##contig=<ID=1>\n"
            '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">\n'
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\n"
            "1\t1\t.\tA\tG\t.\tPASS\t.\tDP\t10\n"
        )
        with self.assertRaisesRegex(ValueError, "FORMAT/GT"):
            vcf_cy.writeDeconvBcf(
                nogt,
                self.root / "nogt.bcf",
                np.zeros((2, 1), np.int16),
                np.array([[0, 0]], np.int32),
                np.ones(1, np.int64),
                ["s0_0"],
            )

    def test_multichrom_parallel_and_spilled_paths_match_single_thread(self):
        # Build 3 chromosomes with distinct window counts, real BCF inputs, support, and save-paths
        pfxs, pfiles, sfiles, bfiles = [], [], [], []
        rng = np.random.default_rng(123)
        for c, Wc in enumerate((5, 7, 6), 1):
            Zc = rng.integers(3, size=(Wc, 2 * self.N), dtype=np.uint8)
            pfx = writeClusters(self.root, f"multi.chr{c}", Zc, np.arange(Wc + 1) * 3)
            pfxs.append(str(pfx))
            p = self.root / f"p{c}.path"
            np.savetxt(p, rng.integers(0, self.K, size=(2 * self.N, Wc)), fmt="%d")
            pfiles.append(str(p))
            s = self.root / f"s{c}.prob"
            np.savetxt(s, rng.uniform(0.4, 1.0, size=(2 * self.N, Wc)), fmt="%.6f")
            sfiles.append(str(s))
            v = self.root / f"v{c}.vcf"
            writeVcf(
                v,
                [("1", w + 1, ("0|1", "1|0", "0|0")) for w in range(Wc)],
                samples=("s0", "s1", "s2"),
            )
            b = self.root / f"v{c}.bcf"
            toBcf(v, b, mode=b"wb")
            bfiles.append(str(b))
        fl = self.root / "m.fl"
        pl = self.root / "m.pl"
        sl = self.root / "m.sl"
        bl = self.root / "m.bl"
        fl.write_text("\n".join(pfxs) + "\n")
        pl.write_text("\n".join(pfiles) + "\n")
        sl.write_text("\n".join(sfiles) + "\n")
        bl.write_text("\n".join(bfiles) + "\n")

        for tag, thr in (("t1", "1"), ("t2", "2")):
            command(
                "deconv",
                "--filelist",
                fl,
                "--path-filelist",
                pl,
                "--support-filelist",
                sl,
                "--bcf-filelist",
                bl,
                "--K",
                self.K,
                "--format",
                "both",
                "--min-call-support",
                "0.6",
                "--min-tract-windows",
                "2",
                "--min-fraction",
                "0",
                "--include-original",
                "--save-filtered-paths",
                "--threads",
                thr,
                "--out",
                self.root / f"multi_{tag}",
            )

        # Also run in-process with forced disk spill (_PATH_MEM_LIMIT = 1)
        old_limit = deconv._PATH_MEM_LIMIT
        try:
            deconv._PATH_MEM_LIMIT = 1
            with redirect_stdout(io.StringIO()):
                deconv.main(
                    SimpleNamespace(
                        clusters=None,
                        filelist=str(fl),
                        path_filelist=str(pl),
                        support_filelist=str(sl),
                        bcf_filelist=str(bl),
                        K=self.K,
                        format="both",
                        min_call_support=0.6,
                        min_tract_windows=2,
                        min_tract_bp=None,
                        homozygous_only=False,
                        min_fraction=0.0,
                        include_original=True,
                        save_filtered_paths=True,
                        threads=2,
                        out=str(self.root / "multi_spill"),
                    )
                )
        finally:
            deconv._PATH_MEM_LIMIT = old_limit

        for tag in ("chr1", "chr2", "chr3"):
            for ext in (".bca", ".ids", ".win", ".ref", ".bcf", ".path"):
                b1 = (self.root / f"multi_t1.{tag}{ext}").read_bytes()
                b2 = (self.root / f"multi_t2.{tag}{ext}").read_bytes()
                bs = (self.root / f"multi_spill.{tag}{ext}").read_bytes()
                self.assertEqual(b1, b2, f"t1 vs t2 mismatch on {tag}{ext}")
                self.assertEqual(b1, bs, f"t1 vs spill mismatch on {tag}{ext}")

    def test_unphased_homozygotes_roundtrip_phased_and_cli_alias_and_trailing_slash(self):
        # Unphased 0/0 and 1/1 masked on one haplotype must emit valid phased GT readable by Reader
        vcf_in = self.root / "unph.vcf"
        bcf_in = self.root / "unph.bcf"
        bcf_out = self.root / "unph_out.bcf"
        writeVcf(
            vcf_in, [("1", 10, ("0/0", "1/1")), ("1", 20, ("1/1", "0/0"))], samples=("s0", "s1")
        )
        toBcf(vcf_in, bcf_in, mode=b"wb")
        path = np.array([[0, 1], [1, 0], [1, 0], [0, 1]], dtype=np.int16)
        sel = np.array([[0, 0], [1, 1]], dtype=np.int32)
        vcf_cy.writeDeconvBcf(bcf_in, bcf_out, path, sel, np.ones(2, np.int64), ["s0_0", "s1_1"])
        with vcf_cy.Reader(bcf_out) as reader:
            G = np.empty((2, 4), dtype=np.uint8)
            pos = np.empty(2, dtype=np.int64)
            contigs = np.empty(2, dtype=np.int32)
            miss = np.empty(2, dtype=np.uint8)
            n = reader.readInto(G, pos, contigs, miss)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(G, [[0, 255, 1, 255], [255, 1, 255, 0]])

        # -k alias works and trailing slash --out is rejected cleanly
        command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "-k",
            self.K,
            "--min-fraction",
            0,
            "--out",
            self.root / "alias_ok",
        )
        self.assertTrue((self.root / "alias_ok.chr1.bca").is_file())
        res = command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "-k",
            self.K,
            "--out",
            f"{self.root}/",
            success=False,
        )
        self.assertIn("filename", res.stderr)

        # Failed deconv must not prematurely create a nonexistent parent directory
        new_dir = self.root / "never_created"
        res_fail = command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "-k",
            self.K,
            "--min-tract-windows",
            99,
            "--min-fraction",
            0.1,
            "--out",
            new_dir / "out",
            success=False,
        )
        self.assertIn("No ancestry copies", res_fail.stderr)
        self.assertFalse(new_dir.exists())

        # Rerunning to the same --out with different format/save options removes stale per-tag files
        out_s = self.root / "stale_test"
        command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "--bcf-filelist",
            self.bcfs,
            "-k",
            self.K,
            "--format",
            "both",
            "--save-filtered-paths",
            "--min-fraction",
            0,
            "--out",
            out_s,
        )
        for s in (".chr1.bca", ".chr1.bcf", ".chr1.path", ".filelist", ".bcfs", ".paths"):
            self.assertTrue(Path(f"{out_s}{s}").is_file())
        command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "-k",
            self.K,
            "--format",
            "clusters",
            "--min-fraction",
            0,
            "--out",
            out_s,
        )
        self.assertTrue(Path(f"{out_s}.chr1.bca").is_file())
        for s in (".chr1.bcf", ".chr1.path", ".bcfs", ".paths"):
            self.assertFalse(Path(f"{out_s}{s}").exists())
        command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "--bcf-filelist",
            self.bcfs,
            "-k",
            self.K,
            "--format",
            "bcf",
            "--min-fraction",
            0,
            "--out",
            out_s,
        )
        self.assertTrue(Path(f"{out_s}.chr1.bcf").is_file())
        for s in (".chr1.bca", ".chr1.ids", ".chr1.win", ".chr1.ref", ".filelist"):
            self.assertFalse(Path(f"{out_s}{s}").exists())

        # Output prefix with ".." writes normalized existing paths in manifests
        trav = self.root / "no_dir" / ".." / "dec_norm"
        command(
            "deconv",
            "--clusters",
            self.pfx,
            "--path-filelist",
            self.paths,
            "-k",
            self.K,
            "--min-fraction",
            0,
            "--out",
            trav,
        )
        self.assertFalse((self.root / "no_dir").exists())
        fl = (self.root / "dec_norm.filelist").read_text().splitlines()
        self.assertEqual(len(fl), 1)
        self.assertNotIn("no_dir", fl[0])
        self.assertTrue(Path(f"{fl[0]}.bca").is_file())

        # Truncated BGZF BCF must be rejected by writeDeconvBcf
        full_bcf = self.root / "full.bcf"
        toBcf(self.vcf, full_bcf, mode=b"wb")
        trunc_bcf = self.root / "trunc.bcf"
        trunc_bcf.write_bytes(full_bcf.read_bytes()[:-28])
        with self.assertRaisesRegex(ValueError, "Truncated BGZF/BCF"):
            vcf_cy.writeDeconvBcf(
                trunc_bcf,
                self.root / "trunc_out.bcf",
                np.zeros((6, self.W), np.int16),
                np.array([[0, 0]], np.int32),
                np.ones(self.W, np.int64),
                ["s0_0"],
            )

        # Stray carriage returns in mmap path/support files must be rejected consistently
        for bad in (b" \r \n0 0 0\n", b"\r\r\n0 0 0\n", b"\r# comment\n0 0 0\n"):
            p_bad = self.root / "bad_cr.path"
            p_bad.write_bytes(bad)
            s_bad = self.root / "bad_cr.prob"
            s_bad.write_bytes(bad.replace(b"0 0 0", b"1.0 1.0 1.0"))
            for nt in (1, 2):
                with self.assertRaises(ValueError):
                    vcf_cy.readPathFile(p_bad, 1, 3, 2, threads=nt)
                with self.assertRaises(ValueError):
                    vcf_cy.applySupportFile(s_bad, np.zeros((1, 3), np.int16), 0.5, threads=nt)

        # expandDeconv with copy_map must reject N == 0 when S > 0
        with self.assertRaisesRegex(ValueError, "selected-copy"):
            vcf_cy.expandDeconv(
                np.empty((2, 0), np.uint8),
                np.empty((0, 2), np.int16),
                np.array([[0, 0]], np.int32),
                np.empty((2, 2), np.uint8),
                0,
                False,
                1,
                copy_map=np.empty((0, 1), np.int32),
            )

        # writeDeconvBcf must safely handle a caller-supplied non-injective copy_map with N > S
        non_inj = np.zeros((3, 2), dtype=np.int32)
        out_ni = self.root / "non_inj.bcf"
        vcf_cy.writeDeconvBcf(
            full_bcf,
            out_ni,
            np.zeros((6, self.W), np.int16),
            np.array([[0, 0]], np.int32),
            np.ones(self.W, np.int64),
            ["s0_0"],
            copy_map=non_inj,
        )
        self.assertTrue(out_ni.is_file())

        # prepareChrom must keep omp=False so OpenMP never overlaps later worker pools
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch

        from hapla import deconv

        seen_omp = []
        real_filter = deconv.filterPath

        def spyFilter(*a, **kw):
            seen_omp.append(kw.get("omp"))
            return real_filter(*a, **kw)

        for limit in (deconv._PATH_MEM_LIMIT, 1):
            seen_omp.clear()
            p2 = self.root / "two_paths.txt"
            p2.write_text(f"{self.paths.read_text().strip()}\n{self.paths.read_text().strip()}\n")
            args = SimpleNamespace(
                clusters=[str(self.pfx), str(self.pfx)],
                filelist=None,
                path_filelist=str(p2),
                support_filelist=None,
                bcf_filelist=None,
                K=self.K,
                format="clusters",
                min_fraction=0.0,
                min_call_support=None,
                min_tract_windows=None,
                min_tract_bp=None,
                homozygous_only=False,
                include_original=False,
                save_filtered_paths=True,
                threads=2,
                out=str(self.root / f"omp_lim_{limit}"),
            )
            with (
                patch.object(deconv, "configureThreads"),
                patch.object(deconv, "_PATH_MEM_LIMIT", limit),
                patch.object(deconv, "filterPath", side_effect=spyFilter),
                redirect_stdout(StringIO()),
            ):
                deconv.main(args)
            self.assertEqual(seen_omp, [False, False])


if __name__ == "__main__":
    unittest.main()
