"""Independent dense references for matrix-free PCA, projection, and GRM."""

__author__ = "Jonas Meisner"

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
from helpers import TemporaryTests, command, missingFixture, structureFixture, writeClusters

from hapla import struct
from hapla import struct_cy as cy
from hapla.identity import featureKeys, writeModel


### Compare label products with dense dosage calculations
class DirectProducts(unittest.TestCase):
    def test_missing_products_grm_pca_and_reference_mean_projection(self):
        Z, c, p, D, obs = missingFixture()
        est, counts = np.empty_like(p), np.empty(len(Z), np.int64)
        cy.frequencies(Z, c, est, counts)
        np.testing.assert_allclose(est, p, rtol=1e-15, atol=0)
        np.testing.assert_array_equal(counts, obs)
        cy.frequencies(Z, c, None, counts)
        np.testing.assert_array_equal(counts, obs)
        data = [(Z, c, obs)]
        E = D - 2 * p[:, None]
        a = struct.scale(p)
        X = E * a[:, None]
        Q = np.random.default_rng(9).normal(size=(D.shape[1], 5))
        A = np.empty((len(p), 5))
        cy.leftProduct(Z, c, p, a, Q, Q.sum(axis=0), A, obs)
        np.testing.assert_allclose(A, X @ Q, atol=5e-13)
        for chunk in (1, 8, 4096):
            np.testing.assert_allclose(
                struct.product(data, p, a, 5, chunk, Q=Q), X.T @ X @ Q, atol=3e-12
            )
            G, den = struct.grm(data, p, chunk, False, 6)
            np.testing.assert_allclose(G, (E.T @ E / (2 * den))[np.tril_indices(len(Q))], atol=4e-7)
        V, S, _ = struct.pca(data, p, 4, 7, 2, 1)
        U, exact, R = np.linalg.svd(X, full_matrices=False)
        np.testing.assert_allclose(S, exact[:4], rtol=1e-10)
        np.testing.assert_allclose(V @ V.T, R[:4].T @ R[:4], atol=3e-12)
        np.testing.assert_allclose(V[0], 0, atol=1e-11)
        U = np.ascontiguousarray(X @ V / S)
        np.testing.assert_allclose(struct.project(data, p, U, S * S / len(p), 7), V, atol=3e-12)

        # A different query has missing haplotypes: impute from reference p
        query = Z.copy()
        query[:, 3:7] = 255
        obs2 = (query != 255).sum(axis=1, dtype=np.int64)
        D2 = np.zeros_like(D)
        for w, row in enumerate(query):
            for h, z in enumerate(row):
                if z == 255:
                    D2[c[w] : c[w + 1], h // 2] += p[c[w] : c[w + 1]]
                else:
                    D2[c[w] + int(z), h // 2] += 1
        expected = ((D2 - 2 * p[:, None]) * a[:, None]).T @ (U / S)
        actual = struct.project([(query, c, obs2)], p, U, S * S / len(p), 7)
        np.testing.assert_allclose(actual, expected, atol=3e-12)

    def test_frequency_validation_and_full_cluster_range(self):
        rng = np.random.default_rng(80)
        k = np.array([1, 2, 255], dtype=np.int64)
        c = np.r_[0, np.cumsum(k)]
        Z = np.array([rng.integers(0, K, 600) for K in k], dtype=np.uint8)
        p = np.empty(c[-1])
        cy.frequencies(Z, c, p, np.empty(len(Z), np.int64))
        expected = np.concatenate([np.bincount(z, minlength=K) / 600 for z, K in zip(Z, k)])
        np.testing.assert_allclose(p, expected, rtol=1e-15, atol=0)
        bad = Z.copy()
        bad[1, 0] = 2
        for out in (p, None):
            with self.assertRaisesRegex(ValueError, "outside"):
                cy.frequencies(bad, c, out, np.empty(len(Z), np.int64))

    def test_observed_category_counts_with_or_without_frequencies(self):
        Z = np.full((5, 600), 255, dtype=np.uint8)
        Z[1] = 0
        Z[2, :500] = np.arange(500) % 2
        Z[3] = np.resize(np.arange(255, dtype=np.uint8), 600)
        c = np.array([0, 0, 1, 3, 258, 259], dtype=np.int64)
        levels, obs, p = np.empty(5, np.uint8), np.empty(5, np.int64), np.empty(c[-1])
        for out in (None, p):
            cy.frequencies(Z, c, out, obs, levels)
            np.testing.assert_array_equal(levels, [0, 1, 2, 255, 0])
            np.testing.assert_array_equal(obs, [0, 600, 500, 600, 0])
        expected = np.r_[1, 0.5, 0.5, np.bincount(Z[3], minlength=255) / 600, 0]
        np.testing.assert_allclose(p, expected, rtol=1e-15, atol=0)
        with self.assertRaisesRegex(ValueError, "observed-category dimensions"):
            cy.frequencies(Z, c, None, obs, np.empty(4, np.uint8))
        Z[2, 0] = 2
        for out in (None, p):
            with self.assertRaisesRegex(ValueError, "outside"):
                cy.frequencies(Z, c, out, obs, levels)

    def test_both_products_equal_dense_matrix(self):
        Z, c, p, _, X = structureFixture()
        rng = np.random.default_rng(610)
        Q = rng.normal(size=(X.shape[1], 5))
        a = struct.scale(p)
        A = np.empty((len(p), 5))
        cy.leftProduct(Z, c, p, a, Q, Q.sum(axis=0), A)
        np.testing.assert_allclose(A, X @ Q, atol=2e-13)
        for chunk in (1, 9, 4096):
            H = struct.product([(Z, c, None)], p, a, 5, chunk, Q=Q)
            np.testing.assert_allclose(H, X.T @ X @ Q, atol=2e-12)

    def test_grm_dense_reference_tiling_and_partition_invariance(self):
        Z, c, p, D, _ = structureFixture()
        X = D - 2 * p[:, None]
        expected = X.T @ X / (2 * np.sum(p * (1 - p)))
        centered = (
            expected
            - expected.mean(axis=0)[None, :]
            - expected.mean(axis=1)[:, None]
            + expected.mean()
        )
        centered *= (D.shape[1] - 1) / np.trace(centered)
        split = 5
        parts = [(Z[:split], c[: split + 1], None), (Z[split:], c[split:] - c[split], None)]
        for data in ([(Z, c, None)], parts):
            for center in (False, True):
                for chunk, tile in ((1, 3), (8, 6), (4096, None)):
                    G, den = struct.grm(data, p, chunk, center, tile)
                    np.testing.assert_allclose(
                        G,
                        (centered if center else expected)[np.tril_indices(D.shape[1])],
                        atol=3e-7,
                    )
                    self.assertAlmostEqual(den, np.sum(p * (1 - p)))

    def test_pca_matches_exact_svd_and_training_projection(self):
        Z, c, p, _, X = structureFixture()
        _, exact, Vt = np.linalg.svd(X, full_matrices=False)
        for chunk in (7, 4096):
            V, S, a = struct.pca([(Z, c, None)], p, 4, chunk, 2, 40)
            np.testing.assert_allclose(S, exact[:4], rtol=1e-10)
            np.testing.assert_allclose(V @ V.T, Vt[:4].T @ Vt[:4], atol=1e-12)
            np.testing.assert_allclose(V.T @ V, np.eye(4), atol=1e-12)
            U = X @ V / S
            P = struct.project([(Z, c, None)], p, U, S * S / len(p), chunk)
            np.testing.assert_allclose(P, V, atol=2e-12)

    def test_truncated_pca_subspace_and_projection_match_dense_products(self):
        Z, c, p, _, X = structureFixture(N=80)
        data, errors = [(Z, c, None)], []
        exact = np.linalg.svd(X, compute_uv=False)[:4]
        for power in (1, 11):
            V, S, _ = struct.pca(data, p, 4, 9, power, 40)
            U = X @ V / S
            expected = X.T @ U / S
            projected = struct.project(data, p, np.ascontiguousarray(U), S * S / len(p), 9)
            np.testing.assert_allclose(projected, expected, atol=2e-12)
            np.testing.assert_allclose(V.T @ V, np.eye(4), atol=2e-12)
            errors.append(np.linalg.norm(projected - V))
        self.assertLess(errors[1], errors[0] * 0.01)
        np.testing.assert_allclose(S, exact, rtol=1e-6)

    def test_rank_deficiency_is_finite_and_excess_components_fail(self):
        Z = np.tile(np.repeat([0, 0, 1, 1], 2), (6, 1)).astype(np.uint8)
        c, p = np.arange(0, 13, 2, dtype=np.int64), np.full(12, 0.5)
        V, S, _ = struct.pca([(Z, c, None)], p, 1, 5, 2, 4)
        self.assertTrue(np.all(np.isfinite(V)))
        self.assertTrue(S[0] > 0)
        with self.assertRaisesRegex(ValueError, "only 1"):
            struct.pca([(Z, c, None)], p, 2, 5, 2, 4)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            struct.pca([(Z, c, None)], p, 4, 5, 2, 4)

    def test_maximum_clusters_and_unobserved_alleles_match_dense_reference(self):
        rng = np.random.default_rng(118)
        Z = rng.integers(0, 255, (2, 600), dtype=np.uint8)
        Z[:, 0] = 254
        c = np.array([0, 255, 510], dtype=np.int64)
        D = np.concatenate([np.eye(255)[z.reshape(300, 2)].sum(axis=1).T for z in Z])
        p = D.mean(axis=1) / 2
        self.assertTrue(np.any(p == 0))
        a = struct.scale(p)
        E = D - 2 * p[:, None]
        X = E * a[:, None]
        Q = rng.normal(size=(300, 3))
        H = struct.product([(Z, c, None)], p, a, 3, 255, Q=Q)
        np.testing.assert_allclose(H, X.T @ X @ Q, atol=1e-9)
        G, den = struct.grm([(Z, c, None)], p, 255, center=False, tile=73)
        expected = E.T @ E / (2 * den)
        np.testing.assert_allclose(G, expected[np.tril_indices(300)], atol=4e-7)

    def test_categorical_products_preserve_reference_imputed_dosages(self):
        rng = np.random.default_rng(171)
        k, N = np.array([0, 1, 2, 7, 255]), 300
        c = np.r_[0, np.cumsum(k, dtype=np.int64)]
        Z = np.full((len(k), 2 * N), 255, dtype=np.uint8)
        p, E = np.empty(c[-1]), np.zeros((c[-1], N))
        for w, K in enumerate(k):
            if not K:
                continue
            row = Z[w]
            row[:] = rng.integers(K, size=2 * N)
            row[rng.random(2 * N) < 0.2] = 255
            q = rng.dirichlet(np.ones(K))
            p[c[w] : c[w + 1]] = q
            for h, label in enumerate(row):
                if label == 255:
                    E[c[w] : c[w + 1], h // 2] += q
                else:
                    E[c[w] + label, h // 2] += 1
            E[c[w] : c[w + 1]] -= 2 * q[:, None]
        Z[:, :2] = 255
        E[:, 0] = 0
        expected = (E.T @ E)[np.tril_indices(N)]
        G = np.zeros(len(expected))
        cy.gram(Z, c, p, G)
        np.testing.assert_allclose(G, expected, rtol=1e-12, atol=1e-11)

    def test_fixed_reference_frequency_with_other_observed_categories(self):
        Z = np.array([[0, 255, 1, 255, 0, 1]], np.uint8)
        E = np.array([[0, -1, -1], [0, 1, 1]])
        G = np.zeros(6)
        cy.gram(Z, np.array([0, 2], np.int64), np.array([1.0, 0.0]), G)
        np.testing.assert_array_equal(G, (E.T @ E)[np.tril_indices(3)])

    def test_unobserved_categories_and_fixed_windows_match_dense_gram(self):
        rng = np.random.default_rng(809)
        Z = rng.choice([0, 71, 254], (4, 100)).astype(np.uint8)
        Z[rng.random(Z.shape) < 0.3] = 255
        Z[0] = 255
        Z[1, Z[1] != 255] = 71
        c = np.arange(0, 5 * 255, 255, dtype=np.int64)
        p, levels = np.empty(c[-1]), np.empty(len(Z), np.uint8)
        cy.frequencies(Z, c, p, np.empty(len(Z), np.int64), levels)
        np.testing.assert_array_equal(levels[:2], [0, 1])
        E = np.zeros((len(p), Z.shape[1] // 2))
        for w, row in enumerate(Z):
            for h, label in enumerate(row):
                if label == 255:
                    E[c[w] : c[w + 1], h // 2] += p[c[w] : c[w + 1]]
                else:
                    E[c[w] + label, h // 2] += 1
        E -= 2 * p[:, None]
        G = np.zeros(Z.shape[1] // 2 * (Z.shape[1] // 2 + 1) // 2)
        cy.gram(Z, c, p, G)
        np.testing.assert_allclose(
            G, (E.T @ E)[np.tril_indices(Z.shape[1] // 2)], rtol=1e-12, atol=1e-11
        )


### Check PCA, projection, and GRM output
class StructurePipeline(TemporaryTests):
    def test_grm_threads_with_many_observed_and_unused_categories(self):
        rng = np.random.default_rng(736)
        N, W = 73, 41
        for K in (2, 255):
            Z = rng.integers(K, size=(W, 2 * N), dtype=np.uint8)
            if K == 2:
                Z *= 254
            Z[rng.random(Z.shape) < 0.02] = 255
            Z[3] = 255
            Z[:, :2] = 255
            src = writeClusters(self.root, f"input{K}", Z, 255 * np.arange(W + 1, dtype=np.int64))
            saved = None
            for threads in (1, 2, 4, 8):
                out = self.root / f"grm{K}-{threads}"
                command("struct", "--clusters", src, "--grm", "--threads", threads, "--out", out)
                current = [
                    Path(f"{out}{s}").read_bytes() for s in (".grm.bin", ".grm.N.bin", ".grm.id")
                ]
                if saved is None:
                    saved = current
                self.assertEqual(current, saved)

    def test_all_outputs_are_identical_across_threads(self):
        rng = np.random.default_rng(735)
        N, W = 257, 1009
        k = rng.integers(4, 9, W)
        c = np.r_[0, np.cumsum(k)]
        Z = np.array([rng.integers(K, size=2 * N) for K in k], np.uint8)
        Z[rng.random(Z.shape) < 0.03] = 255
        src = writeClusters(self.root, "input", Z, c)
        saved = None
        for nt in (1, 2, 4, 8):
            out, query = self.root / f"fit{nt}", self.root / f"query{nt}"
            command(
                "struct",
                "--clusters",
                src,
                "--pca",
                17,
                "--loadings",
                "--power",
                2,
                "--grm",
                "--raw",
                "--threads",
                nt,
                "--out",
                out,
            )
            command(
                "struct",
                "--clusters",
                src,
                "--projection",
                self.root / "fit1",
                "--raw",
                "--threads",
                nt,
                "--out",
                query,
            )
            exact = [Path(f"{out}{s}").read_bytes() for s in (".freq", ".grm.bin", ".grm.N.bin")]
            mats = [np.loadtxt(f"{out}{s}") for s in (".vec", ".val", ".load")]
            mats.append(np.loadtxt(f"{query}.proj.vec"))
            if saved is None:
                saved = exact, mats
            else:
                self.assertEqual(exact, saved[0])
                for idx, (cur, ref) in enumerate(zip(mats, saved[1])):
                    atol = 1e-12 if idx == 1 else 1e-9
                    np.testing.assert_allclose(cur, ref, rtol=1e-9, atol=atol)

    def test_shared_reader_with_and_without_frequencies_across_files(self):
        Z, c, p, _, obs = missingFixture()
        a = writeClusters(self.root, "a", Z[:3], c[:4])
        b = writeClusters(self.root, "b", Z[3:], c[3:] - c[3])
        for freq in (False, True):
            data, q = struct.readData([a, b], np.diff(c), [3, 3], Z.shape[1] // 2, freq=freq)
            np.testing.assert_array_equal(np.concatenate([z for z, _, _ in data]), Z)
            np.testing.assert_array_equal(np.concatenate([o for _, _, o in data]), obs)
            if freq:
                np.testing.assert_allclose(q, p, rtol=1e-15, atol=0)
            else:
                self.assertIsNone(q)
        with self.assertRaisesRegex(ValueError, "window counts"):
            struct.readData([a, b], np.diff(c), [3], Z.shape[1] // 2)

    def test_missing_and_empty_windows_roundtrip_all_modes(self):
        Z, c, p, _, _ = missingFixture()
        ref = writeClusters(self.root, "input", Z, c)
        results = []
        for nt in (1, 4):
            out = self.root / f"missing{nt}"
            command(
                "struct",
                "--clusters",
                ref,
                "--pca",
                4,
                "--loadings",
                "--power",
                2,
                "--grm",
                "--raw",
                "--threads",
                nt,
                "--out",
                out,
            )
            command(
                "struct",
                "--clusters",
                ref,
                "--projection",
                out,
                "--raw",
                "--out",
                self.root / "project",
            )
            V = np.loadtxt(f"{out}.vec")
            np.testing.assert_allclose(np.loadtxt(self.root / "project.proj.vec"), V, atol=3e-9)
            np.testing.assert_allclose(np.loadtxt(f"{out}.freq"), p, atol=1e-10)
            results.append(V)
        np.testing.assert_allclose(*results, atol=2e-12)

    def test_combined_modes_multifile_threads_and_single_pc_export(self):
        Z, c, p, _, _ = structureFixture()
        ref = writeClusters(self.root, "input", Z, c)
        split = 5
        a = writeClusters(self.root, "chr1", Z[:split], c[: split + 1])
        b = writeClusters(self.root, "chr2", Z[split:], c[split:] - c[split])
        filelist = self.root / "files"
        filelist.write_text(f"{a}\n{b}\n")
        outputs = []
        for i, opt in enumerate(
            (("--clusters", ref), ("--filelist", filelist), ("--clusters", a, b))
        ):
            out = self.root / f"result{i}"
            command(
                "struct",
                *opt,
                "--pca",
                1,
                "--power",
                2,
                "--loadings",
                "--grm",
                "--threads",
                1 if i == 0 else 4,
                "--raw",
                "--out",
                out,
            )
            command("struct", *opt, "--projection", out, "--raw", "--out", self.root / f"query{i}")
            V = np.loadtxt(f"{out}.vec")
            np.testing.assert_allclose(np.loadtxt(self.root / f"query{i}.proj.vec"), V, atol=2e-9)
            np.testing.assert_allclose(np.loadtxt(f"{out}.freq"), p, atol=1e-10)
            outputs.append(np.fromfile(f"{out}.grm.bin", np.float32))
        for G in outputs[1:]:
            np.testing.assert_allclose(outputs[0], G, atol=3e-7)

    def test_invalid_labels_and_cluster_metadata_preserve_existing_outputs(self):
        Z, c, _, _, _ = structureFixture()
        Z[0, 0] = 1
        ref = writeClusters(self.root, "missing", Z, c)
        out = self.root / "result"
        Path(f"{out}.vec").write_text("previous\n")
        res = command("struct", "--clusters", ref, "--pca", 1, "--out", out, success=False)
        self.assertIn("outside", res.stderr)
        self.assertEqual(Path(f"{out}.vec").read_text(), "previous\n")
        Path(f"{ref}.win").write_text("#CHROM START END LENGTH SIZE K\n1 1 1 0 1 4294967295\n")
        res = command("struct", "--clusters", ref, "--grm", "--out", out, success=False)
        self.assertIn("0..255", res.stderr)

    def test_invalid_projection_rolls_back_completed_grm(self):
        Z, c, p, _, _ = structureFixture()
        ref = writeClusters(self.root, "input", Z, c)
        model = self.root / "model"
        np.savetxt(f"{model}.freq", p)
        np.savetxt(f"{model}.load", np.ones((len(p), 1)))
        np.savetxt(f"{model}.val", [0])
        files = {s: Path(f"{model}{s}") for s in (".freq", ".load", ".val", ".pca")}
        writeModel(files, featureKeys([ref], np.diff(c), [len(Z)]))
        out = self.root / "out"
        Path(f"{out}.grm.bin").write_bytes(b"previous")
        res = command(
            "struct", "--clusters", ref, "--grm", "--projection", model, "--out", out, success=False
        )
        self.assertIn("positive eigenvalues", res.stderr)
        self.assertEqual(Path(f"{out}.grm.bin").read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob(".hapla-*")))

    def test_format_and_parse_matrix_edge_cases_and_2d_freq_rejection(self):
        rng = np.random.default_rng(912)
        vals = np.array(
            [
                [0.0, -0.0, 0.05, 0.0005, 1e-4, 1e-5],
                [9.999999999e-5, 1e9, 1e10, 1e-100, 1e100, -1.2345678901234567],
                *rng.standard_normal((16, 6)).tolist(),
            ],
            dtype=np.float64,
        )
        raw = cy.formatMatrix(vals)
        parsed = cy.parseMatrix(np.frombuffer(raw, dtype=np.uint8), 2)
        for row_s, row_v in zip(raw.decode().splitlines(), vals):
            self.assertEqual(row_s, " ".join(f"{v:.10g}" for v in row_v))
        np.testing.assert_allclose(parsed, vals, rtol=1e-9, atol=0)
        commented = b"# header\n\n  0.05\t-0.0005 # inline\r\n1e-05 0.000000000000000000000000\n"
        np.testing.assert_array_equal(
            cy.parseMatrix(np.frombuffer(commented, dtype=np.uint8), 2),
            np.array([[0.05, -0.0005], [1e-5, 0.0]]),
        )
        for bad in (b"1.0 2.0\n3.0\n", b"1.0 nope\n", b"1.0e\n"):
            with self.assertRaises(ValueError):
                cy.parseMatrix(np.frombuffer(bad, dtype=np.uint8), 2)
        Z, c, p, _, _ = structureFixture()
        with self.assertRaisesRegex(ValueError, "dimensions"):
            struct.project(
                [(Z, c, None)], np.column_stack([p, p]), np.ones((len(p), 1)), np.ones(1), 8
            )

    def test_gram_edge_shapes_missingness_and_validation(self):
        rng = np.random.default_rng(517)
        for N in (1, 2, 3, 5, 17, 33):
            for W in (1, 15, 16, 17, 33):
                k = rng.integers(1, 6, size=W, dtype=np.int64)
                c = np.r_[0, np.cumsum(k)]
                Z = np.array([rng.integers(K, size=2 * N) for K in k], dtype=np.uint8)
                if N > 1 and W > 1:
                    Z[0, 0] = 255
                p = np.empty(c[-1], dtype=np.float64)
                obs = np.empty(W, dtype=np.int64)
                cy.frequencies(Z, c, p, obs)
                E = np.zeros((c[-1], N), dtype=np.float64)
                for w in range(W):
                    for h, z in enumerate(Z[w]):
                        if z == 255:
                            E[c[w] : c[w + 1], h // 2] += p[c[w] : c[w + 1]]
                        else:
                            E[c[w] + int(z), h // 2] += 1.0
                E -= 2.0 * p[:, None]
                expected = (E.T @ E)[np.tril_indices(N)]
                G1 = np.zeros(len(expected), dtype=np.float64)
                G4 = np.zeros(len(expected), dtype=np.float64)
                cy.gram(Z, c, p, G1, 1, obs)
                cy.gram(Z, c, p, G4, 4, obs)
                np.testing.assert_array_equal(G1, G4)
                np.testing.assert_allclose(G1, expected, rtol=1e-12, atol=1e-11)
        with self.assertRaises(ValueError):
            cy.gram(np.zeros((1, 4), np.uint8), np.array([0, 1], np.int64), np.ones(1), np.zeros(2))
        with self.assertRaisesRegex(ValueError, "provided together"):
            cy.gram(
                np.zeros((1, 4), np.uint8),
                np.array([0, 1], np.int64),
                np.ones(1),
                np.zeros(3),
                1,
                None,
                np.zeros(2),
                None,
            )
        with self.assertRaisesRegex(ValueError, "provided together"):
            cy.gram(
                np.zeros((1, 4), np.uint8),
                np.array([0, 1], np.int64),
                np.ones(1),
                np.zeros(3),
                1,
                None,
                None,
                np.zeros(1),
            )
        with self.assertRaises(ValueError):
            cy.normalizeGram(np.ones(3), 0.0, 2, True)

    def test_parallel_matrix_error_reporting_and_empty_kernel_guards(self):
        # Parallel parseMatrix (>=8192 cells) must never swallow a bad token on row 0
        good_row = b"1.0 2.0 3.0 4.0 5.0 6.0\n"
        bad_first = b"1.0 bad 3.0 4.0 5.0 6.0\n" + good_row * 1999
        with self.assertRaises(ValueError):
            cy.parseMatrix(np.frombuffer(bad_first, dtype=np.uint8), 4)
        bad_mid = good_row * 500 + b"1.0 2.0 3.0\n" + good_row * 1499
        with self.assertRaises(ValueError):
            cy.parseMatrix(np.frombuffer(bad_mid, dtype=np.uint8), 4)

        # Parallel formatMatrix (>=8192 cells) formats special values consistently with %.10g
        M = np.ones((2048, 6), dtype=np.float64)
        M[0, 0] = np.nan
        raw = cy.formatMatrix(M)
        self.assertTrue(raw.startswith(b"nan 1 1 1 1 1\n"))

        # Exponent saturation and long >=127-byte float tokens must fall back cleanly to strtod
        huge_exp = b"0." + b"0" * 10000 + b"1e+100000\n"
        self.assertTrue(np.isinf(cy.parseMatrix(np.frombuffer(huge_exp, dtype=np.uint8), 1)[0]))
        long_one = b"1." + b"0" * 140 + b"\n"
        self.assertEqual(cy.parseMatrix(np.frombuffer(long_one, dtype=np.uint8), 1)[0], 1.0)

        # Empty memoryviews must return cleanly without dereferencing &arr[0, 0]
        Z0 = np.empty((0, 0), dtype=np.uint8)
        c0 = np.zeros(1, dtype=np.int64)
        p0 = np.empty(0, dtype=np.float64)
        Q0 = np.empty((0, 2), dtype=np.float64)
        A0 = np.empty((0, 2), dtype=np.float64)
        cy.leftProduct(Z0, c0, p0, p0, Q0, np.zeros(2), A0)
        with self.assertRaisesRegex(ValueError, "shift buffer"):
            cy.leftProduct(Z0, c0, p0, p0, Q0, np.zeros(2), A0, None, True, None)
        cy.rightProduct(Z0, c0, A0, Q0, p0)
        cy.gram(Z0, c0, p0, np.empty(0, dtype=np.float64))

        # Direct shape validation on leftProduct/rightProduct and sharing compact/combine nt cap
        with self.assertRaises(ValueError):
            cy.leftProduct(
                np.zeros((1, 2), np.uint8),
                np.array([0, 1], np.int64),
                np.ones(1),
                np.ones(1),
                np.ones((2, 1)),
                np.ones(1),
                np.ones((1, 1)),
            )
        with self.assertRaises(ValueError):
            cy.rightProduct(
                np.zeros((2, 2), np.uint8),
                np.array([0, 2, 1], np.int64),
                np.ones((2, 1)),
                np.ones((1, 1)),
                np.ones(2),
            )

        # Empty --map "" must be rejected with and without --hsm
        ref = writeClusters(self.root, "emptymap", np.zeros((2, 6), np.uint8), np.array([0, 1, 2]))
        for mode in (("--pca", 1), ("--hsm",)):
            res = command(
                "struct",
                "--clusters",
                ref,
                *mode,
                "--map",
                "",
                "--out",
                self.root / "badmap",
                success=False,
            )
            self.assertIn("error:", res.stderr)

        # variation and gram must reject >255 clusters and non-monotone offsets
        with self.assertRaises(ValueError):
            cy.variation(
                np.zeros((1, 2), np.uint8),
                np.array([0, 256], np.int64),
                np.zeros(256),
                np.zeros(256),
            )
        with self.assertRaises(ValueError):
            cy.gram(
                np.zeros((2, 2), np.uint8), np.array([0, 2, 1], np.int64), np.ones(1), np.zeros(1)
            )

        # normalizeGram(center=False) must only scale the N*(N+1)//2 lower triangle
        G_ov = np.array([2.0, 0.0, 2.0, 99.0], dtype=np.float64)
        cy.normalizeGram(G_ov, 1.0, 2, False)
        np.testing.assert_array_equal(G_ov, [1.0, 0.0, 1.0, 99.0])

        # formatMatrix must match Python %.10g on tie-to-even values rounding to scientific
        tie = np.array([[10000000005.0, 12345678905.0, -10000000005.0]], dtype=np.float64)
        got = cy.formatMatrix(tie).decode("ascii").strip().split()
        exp = [f"{v:.10g}" for v in tie[0]]
        self.assertEqual(got, exp)

        # Centered GRM must reject zero-variation samples under reference p despite ULP drift
        N_c = 10
        G_const = np.full(N_c * (N_c + 1) // 2, 1.0 / 3.0, dtype=np.float64)
        with self.assertRaisesRegex(ValueError, "positive empirical dosage variation"):
            cy.normalizeGram(G_const, 1.0, N_c, True, 2)
        Z_same = np.zeros((4, 2 * N_c), dtype=np.uint8)
        c_same = np.arange(0, 9, 2, dtype=np.int64)
        p_ref = np.tile(np.array([0.3, 0.7]), 4)
        with self.assertRaisesRegex(ValueError, "positive empirical dosage variation"):
            struct.grm([(Z_same, c_same, None)], p_ref, 4, center=True, threads=2)

        # Label validation must also catch invalid observed codes on K=0 and K=1(p=1) windows
        Z_k0 = np.array([[0, 0, 0, 0]], dtype=np.uint8)
        c_k0 = np.array([0, 0], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.variation(Z_k0, c_k0, np.empty(0), np.empty(0))
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.gram(Z_k0, c_k0, np.empty(0), np.zeros(3), 2)
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.leftProduct(
                Z_k0, c_k0, np.empty(0), np.empty(0), np.ones((2, 2)), np.zeros(2), np.zeros((0, 2))
            )
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.rightProduct(Z_k0, c_k0, np.zeros((0, 2)), np.zeros((2, 2)), np.empty(0))
        Z_k1 = np.array([[1, 0, 0, 0]], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.gram(Z_k1, np.array([0, 1], np.int64), np.array([1.0]), np.zeros(3), 999)

        # leftProduct must validate c length before indexing c[W] and be thread-invariant
        with self.assertRaises(ValueError):
            cy.leftProduct(
                np.zeros((2, 4), np.uint8),
                np.zeros(1, np.int64),
                np.ones(2),
                np.ones(2),
                np.ones((2, 2)),
                np.zeros(2),
                np.zeros((2, 2)),
            )
        probe = (
            "import hashlib, numpy as np\n"
            "from hapla import struct_cy\n"
            "rng = np.random.default_rng(123)\n"
            "W, N, L = 8, 4096, 6\n"
            "c = np.arange(0, 4 * (W + 1), 4, dtype=np.int64)\n"
            "Ktot = int(c[-1])\n"
            "Z = rng.integers(0, 4, (W, 2 * N), dtype=np.uint8)\n"
            "p = rng.uniform(0.05, 0.95, Ktot)\n"
            "a = 1.0 / np.sqrt(2.0 * p * (1.0 - p))\n"
            "Q = rng.standard_normal((N, L))\n"
            "A = np.zeros((Ktot, L))\n"
            "struct_cy.leftProduct(Z, c, p, a, Q, Q.sum(axis=0), A)\n"
            "print(hashlib.sha256(A.tobytes()).hexdigest())\n"
        )
        base_env = dict(os.environ, PYTHONPATH=str(Path(struct.__file__).resolve().parent.parent))
        base_env.pop("OMP_THREAD_LIMIT", None)
        h1 = subprocess.check_output(
            [sys.executable, "-c", probe], env={**base_env, "OMP_NUM_THREADS": "1"}, text=True
        ).strip()
        h4 = subprocess.check_output(
            [sys.executable, "-c", probe], env={**base_env, "OMP_NUM_THREADS": "4"}, text=True
        ).strip()
        self.assertEqual(h1, h4)

        # featureKeys must run before readData so Python worker threads exit before OpenMP starts
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from hapla import identity
        from hapla import main as cli

        Z_ld, c_ld, _, _, _ = structureFixture(seed=19)
        ref_ld = writeClusters(self.root, "ld_order", Z_ld, c_ld)
        order = []
        orig_keys, orig_read = identity.featureKeys, struct.readData

        def trackKeys(*a, **kw):
            order.append("keys")
            return orig_keys(*a, **kw)

        def trackRead(*a, **kw):
            order.append("read")
            return orig_read(*a, **kw)

        with (
            patch.object(
                sys,
                "argv",
                [
                    "hapla",
                    "struct",
                    "--clusters",
                    str(ref_ld),
                    "--pca",
                    "2",
                    "--loadings",
                    "--threads",
                    "2",
                    "--out",
                    str(self.root / "ld_out"),
                ],
            ),
            patch.object(struct, "configureThreads"),
            patch.object(identity, "featureKeys", side_effect=trackKeys),
            patch.object(struct, "readData", side_effect=trackRead),
            redirect_stdout(StringIO()),
        ):
            cli.main()
        self.assertEqual(order[:2], ["keys", "read"])
