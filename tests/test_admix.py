"""Independent categorical-EM references and ancestry command regressions."""

__author__ = "Jonas Meisner"

import itertools
import sys
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import TemporaryTests, command, missingFixture, readLog, toBcf, writeClusters, writeVcf

from hapla import admix_cy as cy
from hapla import functions


### Solve the constrained M-step by independent bisection
def simplex(A):
    A = np.maximum(A, 0.0)
    out = np.empty_like(A)
    C = len(A)
    for k in range(A.shape[1]):
        x = A[:, k]
        if C == 1 or x.sum() == 0:
            out[:, k] = 1 / C
            continue
        lo, hi = x.max(), x.sum() / (1 - C * 1e-5)
        for _ in range(80):
            mid = lo + (hi - lo) / 2
            if np.maximum(1e-5, x / mid).sum() > 1:
                lo = mid
            else:
                hi = mid
        out[:, k] = np.maximum(1e-5, x / hi)
    return out


### Build deterministic categorical mixtures with optional missingness
def fixture(K=5, missing=False):
    rng = np.random.default_rng(891)
    k = np.array([1, 2, 7, 255, 4, 3], dtype=np.uint32)
    c = np.r_[0, np.cumsum(k * K)].astype(np.uint32)
    Z = np.array([rng.integers(0, C, 38) for C in k], dtype=np.uint8)
    Z[:, 1::6] = Z[:, ::6]
    Z[3, 2] = 254
    P = np.concatenate([rng.dirichlet(np.ones(C), size=K).T for C in k]).ravel()
    Q = rng.dirichlet(np.ones(K), size=19)
    mask = np.zeros_like(Z) if missing else None
    if missing:
        mask[:, :2] = 1
        mask[2, :] = 1
        mask[4, 7] = 1
        Z[mask != 0] = 255
    wo = None if mask is None else (mask == 0).sum(axis=1, dtype=np.uint32)
    T = np.empty_like(Q)
    pt = np.full((6, int(k.max()) * K), np.nan)
    qt = np.full((6, len(Q), K), np.nan)
    return P, Q, (Z, k, c, T, pt, qt, wo, None)


### Compute dense EM updates and the observed-data likelihood
def reference(P, Q, ctx, rows=None):
    Z, k, c, _, _, _, _, _ = ctx
    rows = range(len(Z)) if rows is None else rows
    K = Q.shape[1]
    A, B, qo = np.zeros_like(P).reshape(-1, K), np.zeros_like(Q), np.zeros(len(Q))
    out = P.copy().reshape(-1, K)
    ll = 0.0
    for w in rows:
        beg, end = int(c[w] // K), int(c[w + 1] // K)
        obs = 0
        for h, z in enumerate(Z[w]):
            if z == 255:
                continue
            i, r = h // 2, beg + int(z)
            prob = P.reshape(-1, K)[r] * Q[i]
            ll += np.log(prob.sum())
            posterior = prob / prob.sum()
            A[r] += posterior
            B[i] += posterior
            qo[i] += 1
            obs += 1
        if obs:
            out[beg:end] = simplex(A[beg:end])
    q = Q.copy()
    seen = qo > 0
    q[seen] = simplex(B[seen].T).T
    return out.ravel(), q, qo.astype(np.uint32), ll / (2 * len(Q) * len(A))


### Check ancestry updates, initialization, and command output
class AdmixtureTests(TemporaryTests):
    def test_weighted_q_update_matches_scalar_reference(self):
        rng = np.random.default_rng(8)
        N, W, K = 3, 3, 3
        Z = rng.integers(0, 2, (W, 2 * N), dtype=np.uint8)
        k = np.full(W, 2, np.uint32)
        c = np.insert(np.cumsum(k * K, dtype=np.uint32), 0, 0)
        P = rng.random(c[-1])
        for w in range(W):
            for ancestry in range(K):
                P[c[w] + ancestry : c[w + 1] : K] /= P[c[w] + ancestry : c[w + 1] : K].sum()
        Q = rng.dirichlet(np.ones(K), N)
        weights = np.array([1.0, 0.25, 2.0])
        observed = np.full(N, 2 * weights.sum())
        T, out = np.empty_like(Q), np.empty_like(Q)
        pt, qt = functions.emWorkspace(N, K, k)
        ctx = (Z, k, c, T, pt, qt, None, None, weights)
        functions.emStep(P, Q, None, out, ctx, qo=observed)
        expected = np.zeros_like(Q)
        for w, i, h in itertools.product(range(W), range(N), range(2)):
            p = P[c[w] + Z[w, 2 * i + h] * K : c[w] + (Z[w, 2 * i + h] + 1) * K]
            expected[i] += weights[w] * p / np.dot(p, Q[i])
        expected *= Q / observed[:, None]
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(out, expected)
        with self.assertRaisesRegex(ValueError, "weights"):
            functions.emStep(P, Q, None, out, (*ctx[:8], weights[:-1]), qo=observed)

    def test_hybrid_single_cluster_file_writes_snp_frequencies(self):
        G = np.random.default_rng(7).integers(0, 2, size=(96, 40), dtype=np.uint8)
        rows = [("1", j + 1, [f"{a}|{b}" for a, b in g.reshape(-1, 2)]) for j, g in enumerate(G)]
        vcf, bcf, ref, out = (self.root / s for s in ("h.vcf", "h.bcf", "h", "a"))
        writeVcf(vcf, rows, samples=tuple(f"s{i}" for i in range(20)))
        toBcf(vcf, bcf)
        command("cluster", "--bcf", bcf, "--size", 8, "--min-mac", 1, "--out", ref)
        command("admix", "--clusters", ref, "--bcf", bcf, "--K", 2, "--seed", 1, "--out", out)
        self.assertEqual(np.loadtxt(f"{out}.K2.s1.snp.P", ndmin=2).shape[1], 2)
        projected = self.root / "projected"
        command(
            "admix",
            "--clusters",
            ref,
            "--bcf",
            bcf,
            "--K",
            2,
            "--projection",
            f"{out}.K2.s1.P",
            "--iter",
            2,
            "--out",
            projected,
        )
        Q = np.loadtxt(f"{projected}.proj.K2.s42.Q")
        np.testing.assert_allclose(Q.sum(axis=1), 1, atol=1e-9)

    def test_hybrid_multichromosome_alignment_and_projection(self):
        from hapla.admix import readSnps
        from hapla.identity import writeIdentity

        refs = [
            writeClusters(self.root, "a", np.zeros((2, 6), np.uint8), np.array([0, 2, 4])),
            writeClusters(self.root, "b", np.zeros((1, 6), np.uint8), np.array([0, 2])),
        ]
        Path(f"{refs[1]}.win").write_text("#CHROM START END LENGTH SIZE K\n2 10 12 2 3 2\n")
        files = {ext: Path(f"{refs[1]}{ext}") for ext in (".bca", ".ids", ".win", ".ref")}
        writeIdentity(files, "0" * 64, 1, 2)
        positions = [
            ("1", 1),
            ("1", 2),
            ("1", 3),
            ("2", 9),
            ("2", 10),
            ("2", 11),
            ("2", 12),
            ("2", 13),
        ]
        G = np.random.default_rng(214).integers(2, size=(8, 8), dtype=np.uint8)
        vcf = self.root / "joint.vcf"
        writeVcf(
            vcf,
            [
                (chrom, pos, [f"{a}|{b}" for a, b in g.reshape(-1, 2)])
                for (chrom, pos), g in zip(positions, G)
            ],
            samples=("extra", "s2", "s0", "s1"),
        )
        Z = np.zeros((3, 4), np.uint8)
        labels, weights, n = readSnps(Z, refs, [2, 1], ["s1", "s0"], vcf, 1)
        expected = G[np.ix_([0, 1, 4, 5, 6], [6, 7, 4, 5])]
        np.testing.assert_array_equal(labels, np.concatenate((Z, expected)))
        np.testing.assert_array_equal(weights, [1, 1, 1, 1, 1, 1 / 3, 1 / 3, 1 / 3])
        self.assertEqual(n, 5)
        out = self.root / "fit"
        command(
            "admix",
            "--clusters",
            *refs,
            "--bcf",
            vcf,
            "--K",
            2,
            "--random-init",
            "--iter",
            2,
            "--out",
            out,
        )
        projected = self.root / "project"
        command(
            "admix",
            "--clusters",
            *refs,
            "--bcf",
            vcf,
            "--K",
            2,
            "--projection",
            f"{out}.K2.s42.plist",
            "--iter",
            2,
            "--out",
            projected,
        )
        Q = np.loadtxt(f"{projected}.proj.K2.s42.Q")
        self.assertEqual(Q.shape, (3, 2))
        np.testing.assert_allclose(Q.sum(axis=1), 1, atol=1e-9)

    def test_weighted_observation_counts_match_dense_full_and_subset_sums(self):
        rng = np.random.default_rng(116)
        Z = rng.integers(0, 3, size=(103, 2 * 513), dtype=np.uint8)
        Z[::3, ::7] = 255
        weights = rng.random(len(Z))
        for rows in (None, np.array([102, 2, 47, 0], np.uint32), np.empty(0, np.uint32)):
            idx = np.arange(len(Z)) if rows is None else rows
            expected = np.sum(
                (Z[idx].reshape(len(idx), 513, 2) != 255) * weights[idx, None, None], axis=(0, 2)
            )
            np.testing.assert_allclose(
                cy.weightedCounts(Z, weights, rows), expected, atol=1e-12, rtol=0
            )

    def test_em_workspace_is_bounded_for_large_cohorts(self):
        k = np.full(129, 255, dtype=np.uint32)
        for N, K in ((500_000, 10), (1_000_000, 20)):
            pt, qt = functions.emWorkspace(N, K, k)
            self.assertEqual(qt.dtype, np.float64)
            self.assertEqual(qt.shape[0], 64)
            self.assertEqual(qt.shape[2], K)
            self.assertLess(qt.shape[1], N)
            self.assertLessEqual(qt.nbytes, 8 * 1024**2)
            self.assertEqual(pt.shape, (64, 255 * K))

    def test_small_k_kernels_match_dense_with_empty_and_missing_windows(self):
        rng = np.random.default_rng(441)
        N = 7
        k = np.array([1, 3, 0, 2, 4], np.uint32)
        Z = np.array(
            [rng.integers(C, size=2 * N) if C else np.full(2 * N, 255) for C in k], np.uint8
        )
        Z[:, 1::6] = Z[:, ::6]
        Z[:, :2] = 255
        Z[1, 5] = 255
        wo = (Z != 255).sum(axis=1, dtype=np.uint32)
        qo = cy.observedCounts(Z)
        for K in range(2, 18):
            with self.subTest(K=K):
                c = np.r_[0, np.cumsum(k * K)].astype(np.uint32)
                P = np.concatenate([rng.dirichlet(np.ones(C), size=K).T.ravel() for C in k if C])
                Q = rng.dirichlet(np.ones(K), size=N)
                cy.createP(P, k, c, K)
                cy.createQ(Q)
                T = np.empty_like(Q)
                pt, qt = functions.emWorkspace(N, K, k)
                ctx = (Z, k, c, T, pt, qt, wo, None)
                expected, q, _, ll = reference(P, Q, ctx)
                actual = cy.likelihood(Z, P, Q, c, np.empty(len(k)), wo)
                self.assertAlmostEqual(actual, ll, places=12)
                A, B = np.empty_like(P), np.empty_like(Q)
                functions.emStep(P, Q, A, B, ctx, qo=qo)
                np.testing.assert_allclose(A, expected, atol=1e-13, rtol=0)
                np.testing.assert_allclose(B, q, atol=1e-13, rtol=0)
                functions.emStep(P, Q, None, B, ctx, qo=qo)
                np.testing.assert_allclose(B, q, atol=1e-13, rtol=0)

    def test_sample_tiles_preserve_em_results_and_reduction_order(self):
        rng = np.random.default_rng(952)
        N, W = 79, 67
        k = np.resize(np.array([1, 2, 0, 7, 4, 3, 5], np.uint32), W)
        for K in range(2, 18):
            P = np.concatenate([rng.dirichlet(np.ones(C), size=K).T.ravel() for C in k if C])
            Q = rng.dirichlet(np.ones(K), size=N)
            c = np.r_[0, np.cumsum(k * K)].astype(np.uint32)
            for missing in (False, True):
                Z = np.array(
                    [rng.integers(C, size=2 * N) if C else np.full(2 * N, 255) for C in k], np.uint8
                )
                if missing:
                    Z[:, :2] = 255
                    Z[5] = 255
                    Z[::4, 17] = 255
                obs = (Z != 255).sum(axis=1, dtype=np.uint32)
                for rows in (None, np.array([66, 0, 5, 2, 1, 32, 17], np.uint32)):
                    for mode in ("update", "inplace", "projection"):
                        fits = []
                        for tile in (N, 1, 32, N - 1):
                            with self.subTest(K=K, missing=missing, mode=mode, tile=tile):
                                p = P.copy()
                                out = P.copy()
                                if mode == "inplace":
                                    out = p
                                elif mode == "projection":
                                    out = None
                                T = np.full_like(Q, np.nan)
                                pt = np.full((64, int(k.max()) * K), np.nan)
                                qt = np.full((64, tile, K), np.nan)
                                cy.em(Z, p, out, Q, T, k, c, pt, qt, rows, obs if missing else None)
                                fit = (p if out is None else out, T)
                                if fits:
                                    for actual, expected in zip(fit, fits[0]):
                                        np.testing.assert_array_equal(actual, expected)
                                fits.append(fit)

    def test_tiled_inplace_batch_preserves_unselected_windows(self):
        fits = []
        rows = np.array([5, 2, 0], np.uint32)
        for tile in (19, 7):
            P, Q, ctx = fixture(5, missing=True)
            ctx = (*ctx[:5], ctx[5][:, :tile].copy(), *ctx[6:])
            saved = P.copy()
            qo = cy.observedCounts(ctx[0], rows)
            functions.emStep(P, Q, P, Q, ctx, rows, qo, scratch=np.full_like(P, np.nan))
            for w in (1, 3, 4):
                a, b = ctx[2][w : w + 2]
                np.testing.assert_array_equal(P[a:b], saved[a:b])
            fits.append((P, Q))
        for actual, expected in zip(fits[1], fits[0]):
            np.testing.assert_array_equal(actual, expected)

    def test_observed_counts_cover_sample_tiles_and_window_subsets(self):
        rng = np.random.default_rng(406)
        Z = rng.integers(0, 255, (17, 2 * 513), dtype=np.uint8)
        Z[::3, ::7] = 255
        Z[:, :2] = 255
        Z[5] = 255
        for rows in (None, np.array([16, 5, 2, 0], np.uint32), np.empty(0, np.uint32)):
            z = Z if rows is None else Z[rows]
            expected = (z != 255).reshape(len(z), 513, 2).sum(axis=(0, 2), dtype=np.uint32)
            np.testing.assert_array_equal(cy.observedCounts(Z, rows), expected)

    def test_rare_ancestry_mstep_and_likelihood_ascent_at_boundaries(self):
        for K in (3, 5, 6):
            P, Q, ctx = fixture(K, missing=True)
            Z, k, c = ctx[:3]
            for beg, end in zip(c[:-1] // K, c[1:] // K):
                P.reshape(-1, K)[beg:end] = simplex(P.reshape(-1, K)[beg:end])
            Q[:] = 1e-5
            Q[:, 0] = 1 - (K - 1) * 1e-5
            qo = (Z != 255).reshape(len(Z), len(Q), 2).sum(axis=(0, 2), dtype=np.uint32)
            old = cy.likelihood(Z, P, Q, c, np.empty(len(Z)), ctx[6])
            for _ in range(8):
                functions.emStep(P, Q, P, Q, ctx, qo=qo)
                now = cy.likelihood(Z, P, Q, c, np.empty(len(Z)), ctx[6])
                self.assertGreaterEqual(now, old - 2e-15)
                self.assertGreaterEqual(P.min(), 1e-5)
                self.assertGreaterEqual(Q.min(), 1e-5)
                old = now

        # A minor ancestry must retain its supported allele
        N, K = 1000, 5
        Z, k, c = (
            np.zeros((1, 2 * N), np.uint8),
            np.array([2], np.uint32),
            np.array([0, 10], np.uint32),
        )
        P = np.tile([[1 - 1e-5], [1e-5]], (1, K)).ravel()
        Q = np.tile([1 - 4e-5, 1e-5, 1e-5, 1e-5, 1e-5], (N, 1))
        ctx = (Z, k, c, np.empty_like(Q), np.empty((1, 10)), np.empty((1, N, K)), None, None)
        A = P.copy()
        functions.emStep(P, Q, A, Q, ctx)
        np.testing.assert_allclose(A, P, atol=3e-15)

    def test_missing_svd_mean_imputation_and_small_cohorts(self):
        Z, c, p, D, obs = missingFixture()
        U, S, V = functions.centerSVD(
            Z, p, c.astype(np.uint32), len(Z), 5, 7, 2, np.random.default_rng(9), obs
        )
        X = D - 2 * p[:, None]
        _, exact, R = np.linalg.svd(X, full_matrices=False)
        np.testing.assert_allclose(S, exact[:4], rtol=1e-5)
        np.testing.assert_allclose(V @ V.T, R[:4].T @ R[:4], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(U * S, X @ V, rtol=1e-5, atol=1e-5)
        for N in (8, 19):
            Z = np.random.default_rng(219).integers(0, 4, (60, 2 * N), dtype=np.uint8)
            Z[0, 0] = 255
            ref = writeClusters(self.root, f"small{N}", Z, np.arange(61) * 4)
            for K in (5, 6):
                out = self.root / f"fit{N}_{K}"
                command("admix", "--clusters", ref, "--K", K, "--iter", 2, "--out", out)
                self.assertTrue(np.isfinite(np.loadtxt(f"{out}.K{K}.s42.Q")).all())

    def test_empty_windows_unobserved_samples_and_missing_projection(self):
        Z, c, _, _, _ = missingFixture()
        ref = writeClusters(self.root, "input", Z, c)
        out = self.root / "fit"
        command("admix", "--clusters", ref, "--K", 5, "--iter", 3, "--out", out)
        Q = np.loadtxt(f"{out}.K5.s42.Q")
        np.testing.assert_allclose(Q[0], 0.2, atol=2e-10)
        command(
            "admix",
            "--clusters",
            ref,
            "--K",
            5,
            "--projection",
            f"{out}.K5.s42.P",
            "--iter",
            3,
            "--out",
            self.root / "project",
        )
        self.assertTrue(np.isfinite(np.loadtxt(self.root / "project.proj.K5.s42.Q")).all())
        empty = writeClusters(self.root, "empty", np.full((2, 6), 255, np.uint8), np.zeros(3, int))
        res = command("admix", "--clusters", empty, "--K", 5, "--out", out, success=False)
        self.assertIn("No observed", res.stderr)

    def test_svd_als_and_sqp_are_identical_across_thread_counts(self):
        rng = np.random.default_rng(617)
        N, W, C = 67, 129, 255
        Z = rng.integers(C, size=(W, 2 * N), dtype=np.uint8)
        Z[:, 1::6] = Z[:, ::6]
        Z[:, :2] = 255
        Z[5] = 255
        Z[::4, 7] = 255
        k = np.full(W, C)
        k[5] = 0
        refs = [
            writeClusters(self.root, f"chr{j}", z, np.r_[0, np.cumsum(c)])
            for j, (z, c) in enumerate(zip(np.array_split(Z, 2), np.array_split(k, 2)), 1)
        ]
        opts = ("admix", "--clusters", *refs, "--power", 2, "--als-iter", 4, "--als-tole", 0)
        opts += ("--iter", 3, "--tole", 0, "--batches", 3)
        for K in (3, 5, 6, 8, 16):
            for nt in (1, 2, 4, 8):
                with self.subTest(K=K, threads=nt):
                    out = self.root / f"threads{nt}.K{K}"
                    command(*opts, "--K", K, "--threads", nt, "--out", out)
                    pfx = f"{out}.K{K}.s42"
                    mats = [np.loadtxt(pfx + s) for s in (".Q", ".chr1.P", ".chr2.P")]
                    ids = Path(pfx + ".ids").read_bytes()
                    log = readLog(pfx)
                    text = Path(pfx + ".log").read_text()
                    history = text.partition("  History:\n")[2].partition("\n\n")[0]
                    self.assertTrue(history)
                    exact_meta = (ids, log["Iterations"], log["Final batches"], log["Converged"])
                    scores = [float(log["Initial log-like"]), float(log["Final log-like"])]
                    if nt == 1:
                        expected = mats, exact_meta, scores
                    else:
                        self.assertEqual(exact_meta, expected[1])
                        np.testing.assert_allclose(scores, expected[2], rtol=1e-9, atol=1e-9)
                        for a, b in zip(mats, expected[0]):
                            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9)

    def test_projection_normalizes_accepted_reference_probabilities(self):
        ref = writeClusters(self.root, "single", np.zeros((1, 200), np.uint8), np.array([0, 1]))
        pfile = self.root / "rounded.P"
        np.savetxt(pfile, np.full((1, 5), 1.0005))
        out = self.root / "project"
        command(
            "admix",
            "--clusters",
            ref,
            "--K",
            5,
            "--projection",
            pfile,
            "--iter",
            1,
            "--batches",
            1,
            "--out",
            out,
        )
        log = readLog(f"{out}.proj.K5.s42")
        self.assertAlmostEqual(float(log["Initial log-like"]), 0)
        self.assertAlmostEqual(float(log["Final log-like"]), 0)

    def test_em_matches_dense_full_batch_missing_and_projection(self):
        for K in (3, 5, 6):
            for missing in (False, True):
                P, Q, ctx = fixture(K, missing)
                for rows in (None, np.array([5, 0, 3, 2], np.uint32)):
                    expected, q, qo, _ = reference(P, Q, ctx, rows)
                    A, B = P.copy(), np.empty_like(Q)
                    functions.emStep(P, Q, A, B, ctx, rows, qo if missing else None)
                    np.testing.assert_allclose(A, expected, atol=3e-15)
                    np.testing.assert_allclose(B, q, atol=3e-15)
                    C = np.empty_like(Q)
                    functions.emStep(P, Q, None, C, ctx, rows, qo if missing else None)
                    np.testing.assert_allclose(C, q, atol=3e-15)
                    A, B = P.copy(), Q.copy()
                    functions.emStep(A, B, A, B, ctx, rows, qo if missing else None)
                    np.testing.assert_allclose(A, expected, atol=3e-15)
                    np.testing.assert_allclose(B, q, atol=3e-15)

    def test_likelihood_matches_dense_and_handles_zero_weights(self):
        for K in (5, 6):
            for missing in (False, True):
                P, Q, ctx = fixture(K, missing)
                _, _, _, expected = reference(P, Q, ctx)
                score = cy.likelihood(ctx[0], P, Q, ctx[2], np.empty(len(ctx[0])), ctx[6])
                self.assertAlmostEqual(score, expected, places=12)

        # Zero-weight window with zero P must not produce NaN via 0 * -inf
        P, Q, ctx = fixture(3)
        P_zero = P.copy()
        P_zero[: ctx[2][1]] = 0.0
        weights = np.ones(len(ctx[0]))
        weights[0] = 0.0
        ll = cy.likelihood(ctx[0], P_zero, Q, ctx[2], np.empty(len(ctx[0])), None, weights, 1.0)
        self.assertTrue(np.isfinite(ll))

    def test_centered_initialization_matches_dense_svd_and_projection(self):
        rng = np.random.default_rng(14)
        k = np.array([2, 3, 4, 3, 5, 2, 3, 4], dtype=np.uint32)
        c = np.r_[0, np.cumsum(k)].astype(np.uint32)
        Z = np.array([rng.integers(0, C, 26) for C in k], dtype=np.uint8)
        D = np.concatenate([np.eye(C)[z.reshape(13, 2)].sum(axis=1).T for C, z in zip(k, Z)])
        p = (D.mean(axis=1) / 2).astype(np.float32)
        X = D - 2 * p[:, None]
        U, S, V = functions.centerSVD(Z, p, c, 5, 5, 8, 2, np.random.default_rng(1))
        _, exact, R = np.linalg.svd(X[: c[5]], full_matrices=False)
        np.testing.assert_allclose(S, exact[:4], rtol=1e-5)
        np.testing.assert_allclose(V @ V.T, R[:4].T @ R[:4], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(U * S, X[: c[5]] @ V, rtol=1e-5, atol=1e-5)
        for chunk in (1, 8, 10000):
            A = functions.centerSub(Z, S, V, p, c, 5, chunk)
            np.testing.assert_allclose(A, X[c[5] :] @ (V / S), rtol=1e-5, atol=1e-5)

    def test_als_centering_preserves_float32_rounding_and_checks_dimensions(self):
        rng = np.random.default_rng(273)
        k = np.array([0, 1, 2, 7, 255], np.uint32)
        c = np.r_[0, np.cumsum(k)].astype(np.uint32)
        M = int(c[-1])
        for K in (2, 5, 6, 17):
            P = rng.standard_normal((M, K), dtype=np.float32)
            p = rng.random(M, dtype=np.float32)
            shift = rng.standard_normal(K, dtype=np.float32)
            expected = P.copy()
            expected *= 0.5
            expected += np.outer(p, shift)
            cy.projectP(expected, k, c)
            cy.projectP(P, k, c, p, shift)
            np.testing.assert_array_equal(P, expected)
            for mean, offset in ((None, shift), (p, None), (p[:-1], shift), (p, shift[:-1])):
                with self.assertRaisesRegex(ValueError, "ALS centering dimensions"):
                    cy.projectP(P, k, c, mean, offset)

    def test_als_updates_match_dense_centered_data(self):
        rng = np.random.default_rng(274)
        N, K = 37, 5
        k = np.array([0, 1, 2, 7, 255], np.uint32)
        c = np.r_[0, np.cumsum(k)].astype(np.uint32)
        M = int(c[-1])
        Y = rng.standard_normal((M, K - 1), dtype=np.float32)
        V = rng.standard_normal((N, K - 1), dtype=np.float32)
        p = np.concatenate([rng.dirichlet(np.ones(C)) for C in k if C]).astype(np.float32)
        Q = rng.random((N, K), dtype=np.float32)
        cy.projectQ(Q)
        D = Y @ V.T + 2 * p[:, None]
        H = Q @ np.linalg.pinv(Q.T @ Q)
        expected = 0.5 * D @ H
        cy.projectP(expected, k, c)
        P, Q = functions.alsStep(Y, V, p, k, c, Q)
        np.testing.assert_allclose(P, expected, rtol=1e-5, atol=2e-5)
        H = P @ np.linalg.pinv(P.T @ P)
        q = 0.5 * D.T @ H
        cy.projectQ(q)
        np.testing.assert_allclose(Q, q, rtol=1e-4, atol=2e-4)

    def test_short_runs_report_actual_final_likelihood_and_iteration_limit(self):
        P, Q, ctx = fixture(5)
        ref = writeClusters(self.root, "input", ctx[0], ctx[2] // 5)
        out = self.root / "fit"
        command(
            "admix",
            "--clusters",
            ref,
            "--K",
            5,
            "--random-init",
            "--iter",
            1,
            "--batches",
            1,
            "--out",
            out,
        )
        pfx = f"{out}.K5.s42"
        stats = readLog(pfx)
        self.assertEqual(stats["Iterations"], "1")
        self.assertEqual(stats["Converged"], "no")
        P, Q = np.loadtxt(f"{pfx}.P").ravel(), np.loadtxt(f"{pfx}.Q")
        score = reference(P, Q, ctx)[-1] * (2 * len(Q) * (len(P) // 5))
        self.assertAlmostEqual(float(stats["Final log-like"]), score, places=6)

    def test_progress_times_check_intervals_and_keeps_total_sqp_time(self):
        from hapla import admix
        from hapla.main import main

        _, _, ctx = fixture(5)
        ref = writeClusters(self.root, "input", ctx[0], ctx[2] // 5)
        out, clock = self.root / "timing", [0.0]
        step = functions.sqpQuasi

        def advance(*args, **kwargs):
            step(*args, **kwargs)
            clock[0] += 2
            ll_cur = args[10]
            return ll_cur + 1.0, False, False

        argv = [
            "hapla",
            "admix",
            "--clusters",
            str(ref),
            "--K",
            "5",
            "--random-init",
            "--iter",
            "12",
            "--batches",
            "1",
            "--tole",
            "0",
            "--out",
            str(out),
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(admix, "time", side_effect=lambda: clock[0]),
            patch.object(admix, "printTiming") as timing,
            patch.object(functions, "sqpQuasi", side_effect=advance),
            redirect_stdout(StringIO()),
        ):
            main()
        rows = [call.args for call in timing.call_args_list if call.args[0].startswith("(")]
        self.assertEqual([name.split()[0] for name, _ in rows], ["(5)", "(10)", "(12)"])
        self.assertEqual([sec for _, sec in rows], [10, 10, 4])
        stats = readLog(f"{out}.K5.s42")
        self.assertEqual(stats["Iterations"], "12")
        self.assertEqual(float(stats["SQP seconds"]), 24)

    def test_threads_keep_missing_supervision_and_projection(self):
        _, _, ctx = fixture(6, missing=True)
        Z = ctx[0].copy()
        ref = writeClusters(self.root, "input", Z, ctx[2] // 6)
        y = np.zeros(19, dtype=int)
        y[1:7] = np.arange(1, 7)
        labels = self.root / "sources"
        np.savetxt(labels, y, fmt="%d")
        fits = []
        for nt in (1, 4):
            out = self.root / f"fit{nt}"
            command(
                "admix",
                "--clusters",
                ref,
                "--K",
                6,
                "--supervised",
                labels,
                "--threads",
                nt,
                "--iter",
                3,
                "--batches",
                2,
                "--out",
                out,
            )
            Q = np.loadtxt(f"{out}.K6.s42.Q")
            np.testing.assert_allclose(Q[1:7], np.eye(6) * (1 - 6e-5) + 1e-5, atol=2e-10)
            fits.append(Q)
        np.testing.assert_allclose(*fits, rtol=1e-9, atol=1e-9)
        keep = self.root / "keep"
        keep.write_text("s1\ns8\ns18\n")
        command(
            "admix",
            "--clusters",
            ref,
            "--K",
            6,
            "--projection",
            self.root / "fit1.K6.s42.P",
            "--keep",
            keep,
            "--iter",
            2,
            "--batches",
            30,
            "--out",
            self.root / "project",
        )
        q = np.loadtxt(self.root / "project.proj.K6.s42.Q")
        self.assertEqual(q.shape, (3, 6))
        np.testing.assert_allclose(q.sum(axis=1), 1, atol=2e-9)

    def test_invalid_reference_preserves_existing_output(self):
        _, _, ctx = fixture(5)
        ref = writeClusters(self.root, "input", ctx[0], ctx[2] // 5)
        model = self.root / "invalid.P"
        np.savetxt(model, np.full((sum(ctx[1]), 5), np.nan))
        out = self.root / "fit"
        Path(f"{out}.proj.K5.s42.Q").write_text("previous\n")
        res = command(
            "admix", "--clusters", ref, "--K", 5, "--projection", model, "--out", out, success=False
        )
        self.assertIn("finite", res.stderr)
        self.assertEqual(Path(f"{out}.proj.K5.s42.Q").read_text(), "previous\n")

    def test_decreasing_full_updates_recover_or_restore_checkpoint(self):
        from hapla import admix

        _, _, ctx = fixture(5)
        ref = writeClusters(self.root, "input", ctx[0], ctx[2] // 5)
        for stalled, last in ((False, -89.0), (True, -96.0)):
            out = self.root / f"recover{stalled}"
            args = Namespace(
                clusters=str(ref),
                filelist=None,
                K=5,
                threads=1,
                seed=42,
                iter=1,
                tole=1e-9,
                batches=1,
                power=2,
                chunk=8,
                als_iter=10,
                als_tole=1e-4,
                subsampling=4,
                random_init=True,
                supervised=None,
                projection=None,
                keep=None,
                out=str(out),
                no_freqs=False,
                prefix="chr",
            )
            checkpoints = []
            step = functions.emStep
            real_sqp_p = cy.sqpP
            rescued = False

            def record(*args, **kwargs):
                nonlocal rescued
                step(*args, **kwargs)
                checkpoints.append((args[2].copy(), args[3].copy()))
                if len(checkpoints) == 3:
                    rescued = True

            def fakeSqpP(*args, **kwargs):
                ll = real_sqp_p(*args, **kwargs)
                return -95.0 if len(args) > 10 and args[10] is not None else ll

            calls = 0

            def fakeLike(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return -100.0
                if calls == 2:
                    return -90.0
                return last if rescued else -95.0

            with (
                patch.object(cy, "sqpP", side_effect=fakeSqpP),
                patch.object(cy, "likelihood", side_effect=fakeLike),
                patch.object(functions, "emStep", side_effect=record),
                redirect_stdout(StringIO()),
            ):
                stats = admix.main(args)
            self.assertEqual(stats["recoveries"], 1)
            self.assertEqual(stats["stalled"], stalled)
            self.assertFalse(stats["converged"])
            self.assertEqual(len(checkpoints), 3)
            expected = checkpoints[1] if stalled else checkpoints[2]
            np.testing.assert_allclose(
                np.loadtxt(f"{out}.K5.s42.P").ravel(), expected[0], atol=5e-11
            )
            np.testing.assert_allclose(np.loadtxt(f"{out}.K5.s42.Q"), expected[1], atol=5e-11)

    def test_decreasing_warmup_recovers_ordinary_em_without_extra_buffers(self):
        from hapla.main import main

        step, workspace = functions.emStep, functions.emWorkspace
        for missing in (False, True):
            Z = np.tile(np.repeat([0, 1], 4), (4, 1)).astype(np.uint8)
            if missing:
                Z[0, 0] = 255
            ref = writeClusters(self.root, "input", Z, np.arange(5) * 2)
            out = self.root / f"warmup{missing}"
            P = np.tile([[0.95, 0.05], [0.05, 0.95]], (4, 1))
            Q = np.repeat([[0.95, 0.05], [0.05, 0.95]], 2, axis=0)
            calls = 0

            def proposal(*args, **kwargs):
                nonlocal calls
                step(*args, **kwargs)
                if calls == 1:
                    # A poor warm-up proposal must not replace a better initial fit
                    args[2][:] = 0.5
                    args[3][:] = 0.5
                calls += 1

            def tiled(*args):
                pt, qt = workspace(*args)
                return pt, np.empty((qt.shape[0], 1, qt.shape[2]))

            argv = [
                "hapla",
                "admix",
                "--clusters",
                str(ref),
                "--K",
                "2",
                "--iter",
                "1",
                "--batches",
                "1",
                "--out",
                str(out),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(functions, "factorALS", return_value=(P, Q)),
                patch.object(functions, "emStep", side_effect=proposal),
                patch.object(functions, "emWorkspace", side_effect=tiled),
                redirect_stdout(StringIO()),
            ):
                main()
            stats = readLog(f"{out}.K2.s42")
            self.assertGreaterEqual(
                float(stats["Final log-like"]), float(stats["Initial log-like"])
            )
            self.assertGreaterEqual(int(stats["Recoveries"]), 1)

    def test_sqp_p_and_q_satisfy_kkt_conditions_across_regimes(self):
        rng = np.random.default_rng(1234)
        k = np.array([0, 1, 2, 2, 5, 15, 255], dtype=np.uint32)
        W, N = len(k), 60
        for K in (2, 5, 8, 16):
            c_tmp = np.r_[0, np.cumsum(k)].astype(np.uint32)
            c = c_tmp * K
            M = int(c_tmp[-1])
            Z = np.full((W, 2 * N), 255, dtype=np.uint8)
            for w, C in enumerate(k):
                if C == 0:
                    continue
                if w == 2:
                    Z[w, :] = 0
                elif w == 6:
                    probs = 1.0 / (np.arange(C) + 1.0) ** 1.3
                    Z[w, :] = rng.choice(C, size=2 * N, p=probs / probs.sum()).astype(np.uint8)
                else:
                    Z[w, :] = rng.integers(0, int(C), size=2 * N, dtype=np.uint8)
            Z[:, :2] = 255
            Z[4, 10:20] = 255
            obs = (Z != 255).sum(axis=1, dtype=np.uint32)
            P = rng.random(M * K)
            cy.createP(P, k, c, K)
            Q = rng.random((N, K))
            cy.createQ(Q)
            Q[0] = 1.0 / K

            # Include pure-ancestry simplex vertices (nf == 0) in Q
            Q[3] = 1e-5
            Q[3, 0] = 1.0 - (K - 1) * 1e-5
            y = np.zeros(N, dtype=np.uint8)
            y[1], y[2] = 1, K
            cy.superQ(Q, y)
            weights = np.array([1.0, 1.0, 0.0, 0.5, 2.0, 0.25, 0.8])
            ws = cy.sqpWorkspace(N, K, k)
            tol = 1e-3 if K >= 8 else 1e-4
            rel_ridge = 1e-5 if K >= 8 else 1e-8

            for wt_vec in (None, weights):
                P_out = np.empty_like(P)
                ll_p = cy.sqpP(
                    Z,
                    P,
                    P_out,
                    Q,
                    k,
                    c,
                    ws[0],
                    ws[8],
                    ws[9],
                    ws[10],
                    np.empty(W),
                    None,
                    obs,
                    wt_vec,
                    0.0,
                    ws[2],
                    ws[4],
                )
                ll_ref = 0.0
                for w, C in enumerate(k):
                    C = int(C)
                    if C == 0:
                        continue
                    Pw = P[c[w] : c[w + 1]].reshape(C, K)
                    Pnw = P_out[c[w] : c[w + 1]].reshape(C, K)
                    wt = 1.0 if wt_vec is None else float(wt_vec[w])
                    g = np.zeros((C, K))
                    H = np.zeros((C, K, K))
                    oc = np.zeros(C, dtype=np.int64)
                    if wt > 0.0:
                        for i in range(N):
                            qo = np.outer(Q[i], Q[i])
                            for h_idx in (0, 1):
                                z = int(Z[w, 2 * i + h_idx])
                                if z == 255:
                                    continue
                                pr = float(np.dot(Pw[z], Q[i]))
                                ll_ref += wt * np.log(pr)
                                r = 1.0 / pr
                                g[z] += r * Q[i]
                                H[z] += (r * r) * qo
                                oc[z] += 1
                    act = oc > 0
                    if not np.any(act):
                        np.testing.assert_allclose(Pnw, Pw, atol=1e-14)
                        continue
                    np.testing.assert_allclose(Pnw.sum(axis=0), 1.0, atol=1e-11)
                    self.assertGreaterEqual(Pnw.min(), 1e-5 - 1e-12)
                    if C == 1 or act.sum() == 1:
                        continue
                    tau = sum(np.trace(H[ci]) for ci in range(C) if act[ci]) / (act.sum() * K)
                    dmax = max(float(np.max(np.diag(H[ci]))) for ci in range(C) if act[ci])
                    ridge = (rel_ridge * dmax if K >= 8 else rel_ridge * tau) + 1e-12
                    d = Pnw - Pw
                    grad = np.zeros((C, K))
                    for ci in range(C):
                        if act[ci]:
                            grad[ci] = (H[ci] + ridge * np.eye(K)) @ d[ci] - g[ci]
                        else:
                            np.testing.assert_allclose(Pnw[ci], 1e-5, atol=1e-11)
                    sc = max(1.0, float(np.max(np.abs(g[act]))), tau)
                    for col in range(K):
                        ai = np.where(act)[0]
                        fr = ai[Pnw[ai, col] > 1e-5 + 1e-9]
                        pn = ai[Pnw[ai, col] <= 1e-5 + 1e-9]
                        if len(fr):
                            mu = float(np.median(grad[fr, col]))
                            self.assertLess(float(np.max(np.abs(grad[fr, col] - mu))) / sc, tol)
                            if len(pn):
                                self.assertLess(float(np.max(mu - grad[pn, col])) / sc, tol)
                self.assertAlmostEqual(ll_p, ll_ref, delta=max(1e-10, 1e-12 * abs(ll_ref)))

                Q_out = np.empty_like(Q)
                ll_q = cy.sqpQ(
                    Z,
                    P,
                    Q,
                    Q_out,
                    k,
                    c,
                    ws[1],
                    ws[6],
                    ws[7],
                    ws[11],
                    ws[12],
                    ws[13],
                    ws[14],
                    None,
                    obs,
                    y,
                    wt_vec,
                    True,
                    0.0,
                    ws[3],
                    ws[5],
                )
                self.assertAlmostEqual(ll_q, ll_ref, delta=max(1e-10, 1e-12 * abs(ll_ref)))
                np.testing.assert_allclose(Q_out.sum(axis=1), 1.0, atol=1e-11)
                self.assertGreaterEqual(Q_out.min(), 1e-5 - 1e-12)
                np.testing.assert_allclose(Q_out[0], Q[0], atol=1e-14)
                np.testing.assert_allclose(
                    Q_out[1], np.r_[1 - (K - 1) * 1e-5, np.full(K - 1, 1e-5)]
                )
                np.testing.assert_allclose(
                    Q_out[2], np.r_[np.full(K - 1, 1e-5), 1 - (K - 1) * 1e-5]
                )

    def test_sqp_p_tiled_matches_full_and_handles_extreme_projection(self):
        rng = np.random.default_rng(77)
        N, k = 150, np.array([2, 5, 20], dtype=np.uint32)
        for K in (5, 16):
            c = np.r_[0, np.cumsum(k)].astype(np.uint32) * K
            M = int(k.sum())
            Z = np.array([rng.integers(0, int(C), size=2 * N) for C in k], dtype=np.uint8)
            P = rng.random(M * K)
            cy.createP(P, k, c, K)
            Q = rng.random((N, K))
            cy.createQ(Q)
            ws = cy.sqpWorkspace(N, K, k)
            P_full, P_tile = np.empty_like(P), np.empty_like(P)
            ll1 = cy.sqpP(
                Z,
                P,
                P_full,
                Q,
                k,
                c,
                ws[0],
                ws[8],
                ws[9],
                ws[10],
                np.empty(len(k)),
                None,
                None,
                None,
                0.0,
                ws[2],
                ws[4],
            )
            kp = K * (K + 1) // 2
            q_s = None if K >= 8 else np.empty((64, kp), dtype=np.float64)
            qf_s = np.empty((64, kp), dtype=np.float32) if K >= 8 else None
            ll2 = cy.sqpP(
                Z,
                P,
                P_tile,
                Q,
                k,
                c,
                q_s,
                ws[8],
                ws[9],
                ws[10],
                np.empty(len(k)),
                None,
                None,
                None,
                0.0,
                qf_s,
                ws[4],
            )
            self.assertAlmostEqual(ll2, ll1, delta=1e-10)
            np.testing.assert_allclose(P_tile, P_full, atol=5e-5 if K >= 8 else 1e-13)

        # Extreme reference P across 24 windows (>16 haplotypes) must neither underflow nor overflow
        K, W_ext, N_ext = 16, 24, 20
        k = np.full(W_ext, 3, dtype=np.uint32)
        c = np.r_[0, np.cumsum(k)].astype(np.uint32) * K
        Z = np.zeros((W_ext, 2 * N_ext), dtype=np.uint8)
        P_ext = np.full((int(k.sum()), K), 1e-25)
        for w in range(W_ext):
            P_ext[3 * w + 2] = 1.0 - 2e-25
        Q = rng.random((N_ext, K))
        cy.createQ(Q)
        ws = cy.sqpWorkspace(N_ext, K, k)
        Q_out = np.empty_like(Q)
        ll_q = cy.sqpQ(
            Z,
            P_ext.ravel(),
            Q,
            Q_out,
            k,
            c,
            ws[1],
            ws[6],
            ws[7],
            ws[11],
            ws[12],
            ws[13],
            ws[14],
            None,
            None,
            None,
            None,
            True,
            0.0,
            ws[3],
            ws[5],
        )
        ll_like = cy.likelihood(Z, P_ext.ravel(), Q, c, np.empty(W_ext), None, None, 1.0)
        expected_ll = 2 * W_ext * N_ext * np.log(1e-25)
        self.assertTrue(np.isfinite(ll_q) and np.all(np.isfinite(Q_out)))
        self.assertAlmostEqual(ll_q, expected_ll, delta=1e-8 * abs(expected_ll))
        self.assertAlmostEqual(ll_like, expected_ll, delta=1e-8 * abs(expected_ll))
        np.testing.assert_allclose(Q_out.sum(axis=1), 1.0, atol=1e-11)

    def test_sqp_q_vertex_transitions_satisfy_kkt(self):
        # Verify exact simplex vertex optimality and escape from wrong vertex (nf == 0 -> nf == 2)
        K, W, N = 5, 20, 4
        k = np.full(W, 2, dtype=np.uint32)
        c = np.r_[0, np.cumsum(k)].astype(np.uint32) * K
        P = np.tile([[0.9, 0.1, 0.5, 0.5, 0.5], [0.1, 0.9, 0.5, 0.5, 0.5]], (W, 1)).ravel()
        Z = np.zeros((W, 2 * N), dtype=np.uint8)
        Z[:, 2:4] = 1
        Z[:, 4:6] = 0
        Z[:, 6:8] = 1
        Q = np.full((N, K), 1e-5)
        Q[0, 0] = 1.0 - (K - 1) * 1e-5  # Already optimal vertex for cluster 0
        Q[1, 0] = 1.0 - (K - 1) * 1e-5  # Wrong vertex for cluster 1 (must escape to col 1)
        Q[2, 1] = 1.0 - (K - 1) * 1e-5  # Wrong vertex for cluster 0 (must escape to col 0)
        Q[3, 1] = 1.0 - (K - 1) * 1e-5  # Already optimal vertex for cluster 1
        ws = cy.sqpWorkspace(N, K, k)
        Q_out = np.empty_like(Q)
        cy.sqpQ(
            Z,
            P,
            Q,
            Q_out,
            k,
            c,
            ws[1],
            ws[6],
            ws[7],
            ws[11],
            ws[12],
            ws[13],
            ws[14],
            None,
            None,
            None,
            None,
            False,
            0.0,
            ws[3],
            ws[5],
        )
        np.testing.assert_allclose(Q_out[0], Q[0], atol=1e-12)
        np.testing.assert_allclose(Q_out[3], Q[3], atol=1e-12)

        # Exact 1-step Newton jump on log(h + (0.9 - 0.1) * d) is d = h / 0.8 = 0.125025
        np.testing.assert_allclose(Q_out[1, 1], 0.125035, atol=1e-5)
        np.testing.assert_allclose(Q_out[2, 0], 0.125035, atol=1e-5)

        # Iterating sqpQ from the wrong vertex converges to the optimal opposite vertex
        Q_cur = Q_out.copy()
        for _ in range(5):
            cy.sqpQ(
                Z,
                P,
                Q_cur,
                Q_out,
                k,
                c,
                ws[1],
                ws[6],
                ws[7],
                ws[11],
                ws[12],
                ws[13],
                ws[14],
                None,
                None,
                None,
                None,
                False,
                0.0,
                ws[3],
                ws[5],
            )
            Q_cur[:] = Q_out
        np.testing.assert_allclose(Q_cur[1], Q[3], atol=1e-11)
        np.testing.assert_allclose(Q_cur[2], Q[0], atol=1e-11)

    def test_admix_sqp_threads_deterministic_for_large_k(self):
        _, _, ctx = fixture(8, missing=True)
        Z = ctx[0].copy()
        ref = writeClusters(self.root, "largek", Z, ctx[2] // 8)
        fits = []
        for nt in (1, 4):
            out = self.root / f"k8t{nt}"
            command(
                "admix",
                "--clusters",
                ref,
                "--K",
                8,
                "--random-init",
                "--threads",
                nt,
                "--iter",
                5,
                "--batches",
                2,
                "--out",
                out,
            )
            pfx = f"{out}.K8.s42"
            fits.append((Path(f"{pfx}.P").read_text(), Path(f"{pfx}.Q").read_text()))
        self.assertEqual(fits[0], fits[1])
        proj = []
        for nt in (1, 4):
            out = self.root / f"k8p{nt}"
            command(
                "admix",
                "--clusters",
                ref,
                "--K",
                8,
                "--projection",
                self.root / "k8t1.K8.s42.P",
                "--threads",
                nt,
                "--iter",
                5,
                "--batches",
                1,
                "--out",
                out,
            )
            proj.append(Path(f"{out}.proj.K8.s42.Q").read_text())
        self.assertEqual(proj[0], proj[1])
        for bad_opt in (("--p-prior", "1"), ("--loo",), ("--check", "5")):
            res = command("admix", "--clusters", ref, "--K", 8, *bad_opt, success=False)
            self.assertIn("unrecognized arguments", res.stderr)

    def test_projection_tiny_reference_underflow_and_zal_history_fallback(self):
        # Tiny P=1e-170 would underflow h*h=1e-340 to 0 without scaled log accumulation
        W, N, K = 4, 8, 3
        Z = np.zeros((W, 2 * N), dtype=np.uint8)
        c = np.arange(0, 2 * W + 1, 2, dtype=np.uint32)
        P_mat = np.tile([[1e-170, 1e-170, 1e-170], [1.0, 1.0, 1.0]], (W, 1))
        Q = np.full((N, K), 1.0 / K)
        ll = cy.likelihood(Z, P_mat.ravel(), Q, c * K, np.empty(W), None)
        self.assertTrue(np.isfinite(ll))
        self.assertAlmostEqual(ll, 0.5 * np.log(1e-170), delta=1e-8)

        # End-to-end --projection with 1e-170 probabilities stays finite
        ref = writeClusters(self.root, "tinyref", Z, np.arange(0, 2 * W + 1, 2))
        pfile = self.root / "tiny.P"
        np.savetxt(pfile, P_mat, fmt="%.3e")
        out = self.root / "tinyproj"
        command(
            "admix",
            "--clusters",
            ref,
            "--K",
            K,
            "--projection",
            pfile,
            "--iter",
            3,
            "--batches",
            1,
            "--out",
            out,
        )
        Q_out = np.loadtxt(f"{out}.proj.K{K}.s42.Q")
        self.assertTrue(np.isfinite(Q_out).all())

        # ZAL projection fallback must reset only when Q1 (not None is None) wins
        P, Q, ctx = fixture(3)
        Q1, Q2, Qz = np.empty_like(Q), np.empty_like(Q), np.empty_like(Q)
        for ll1, ll2, expect_count in ((-5.0, -10.0, 0), (-10.0, -5.0, 1)):
            ws = functions.sqpWorkspace(len(Q), 3, ctx[1], fixed=True)
            real_step = functions.sqpStep
            step_calls = [0]

            def fakeStep(*a, **kw):
                res = real_step(*a, **kw)
                step_calls[0] += 1
                return ll1 if step_calls[0] == 2 else res

            like_calls = iter([-30.0, -30.0, -30.0, ll2])
            with (
                patch.object(functions, "sqpStep", side_effect=fakeStep),
                patch.object(cy, "likelihood", side_effect=lambda *a, **kw: next(like_calls)),
            ):
                functions.sqpQuasi(P, Q.copy(), None, None, None, Q1, Q2, Qz, ctx, ws, -20.0, 1.0)
            self.assertEqual(ws["count"], expect_count)

        # Trailing empty window in projectP must not touch out-of-bounds memory
        P_trail = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float32)
        cy.projectP(P_trail, np.array([2, 0], np.uint32), np.array([0, 2, 2], np.uint32))
        np.testing.assert_allclose(P_trail.sum(axis=0), 1.0, atol=1e-6)

        # SQP validates K <= 46340 to prevent 32-bit K*K overflow
        with self.assertRaisesRegex(ValueError, "46340"):
            cy.sqpWorkspace(2, 46341, np.array([2], np.uint32))

        # Hybrid --projection must protect its companion .snp.P input from stale cleanup
        _, _, ctx_h = fixture(3)
        Z_h = ctx_h[0]
        N_h = Z_h.shape[1] // 2
        ref_h = writeClusters(self.root, "hyb", Z_h, ctx_h[2] // 3)
        vcf_h = self.root / "hyb.vcf"
        bcf_h = self.root / "hyb.bcf"
        samples_h = [f"s{i}" for i in range(N_h)]
        writeVcf(
            vcf_h,
            [("1", 1, tuple("0|1" if i % 2 else "1|0" for i in range(N_h)))],
            samples=samples_h,
        )
        toBcf(vcf_h, bcf_h)
        out_h = self.root / "study"
        proj_ref = self.root / "study.proj.K3.s42.ref"
        snp_p = self.root / "study.proj.K3.s42.snp.P"
        P_clust = np.concatenate([np.full((int(C), 3), 1.0 / int(C)) for C in ctx_h[1]])
        np.savetxt(proj_ref, P_clust)
        np.savetxt(snp_p, np.full((2, 3), 0.5))
        before_snp = snp_p.read_bytes()
        res = command(
            "admix",
            "--clusters",
            ref_h,
            "--snp-vcf",
            bcf_h,
            "--K",
            3,
            "--projection",
            proj_ref,
            "--out",
            out_h,
            success=False,
        )
        self.assertIn("conflicts with input", res.stderr)
        self.assertEqual(snp_p.read_bytes(), before_snp)
        hyb_out = self.root / "hyb_log"
        command(
            "admix",
            "--clusters",
            ref_h,
            "--snp-vcf",
            bcf_h,
            "--K",
            3,
            "--random-init",
            "--iter",
            2,
            "--out",
            hyb_out,
        )
        self.assertEqual(readLog(f"{hyb_out}.K3.s42")["Windows"], str(len(Z_h)))

        # Subnormal h with exact zero P in --projection must stay finite in sqpQ and emStep
        for K_sub in (3, 8):
            Z_s = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=np.uint8)
            k_s = np.array([2, 2], dtype=np.uint32)
            c_s = np.array([0, 2 * K_sub, 4 * K_sub], dtype=np.uint32)
            P_s = np.zeros((4, K_sub), dtype=np.float64)
            P_s[0, 0] = 1e-305
            P_s[1, :] = 1.0 - P_s[0, :]
            P_s[2, :] = 0.5
            P_s[3, :] = 0.5
            Q_s = np.full((2, K_sub), (1.0 - 1e-5) / (K_sub - 1), dtype=np.float64)
            Q_s[0, 0] = 1e-5
            Q_out = np.empty_like(Q_s)
            ws_s = cy.sqpWorkspace(2, K_sub, k_s)
            cy.sqpQ(
                Z_s,
                P_s.ravel(),
                Q_s,
                Q_out,
                k_s,
                c_s,
                ws_s[1],
                ws_s[6],
                ws_s[7],
                ws_s[11],
                ws_s[12],
                ws_s[13],
                ws_s[14],
                p_out_f=ws_s[3],
                hq_blk=ws_s[5],
            )
            self.assertTrue(np.all(np.isfinite(Q_out)))
            np.testing.assert_allclose(Q_out.sum(axis=1), 1.0, atol=1e-12)
            T_em = np.zeros_like(Q_s)
            cy.em(
                Z_s,
                P_s.ravel(),
                None,
                Q_s,
                T_em,
                k_s,
                c_s,
                np.empty((1, 0), dtype=np.float64),
                np.empty((1, 2, K_sub), dtype=np.float64),
            )
            self.assertTrue(np.all(np.isfinite(T_em)))

        # Tiny reference P (1e-20, 1e-25) in K=8 float32 sqpQ must match float64 SQP accurately
        for tiny in (1e-20, 1e-25):
            Z_t = np.zeros((1, 4), dtype=np.uint8)
            k_t = np.array([2], dtype=np.uint32)
            c_t = np.array([0, 16], dtype=np.uint32)
            P_t = np.zeros((2, 8), dtype=np.float64)
            P_t[0] = tiny * np.array([4.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            P_t[1] = 1.0 - P_t[0]
            Q_t = np.full((2, 8), 0.125, dtype=np.float64)
            Q_f32 = np.empty_like(Q_t)
            Q_f64 = np.empty_like(Q_t)
            ws_t = cy.sqpWorkspace(2, 8, k_t)
            cy.sqpQ(
                Z_t,
                P_t.ravel(),
                Q_t,
                Q_f32,
                k_t,
                c_t,
                None,
                ws_t[6],
                ws_t[7],
                ws_t[11],
                ws_t[12],
                ws_t[13],
                ws_t[14],
                p_out_f=ws_t[3],
                hq_blk=ws_t[5],
            )
            cy.sqpQ(
                Z_t,
                P_t.ravel(),
                Q_t,
                Q_f64,
                k_t,
                c_t,
                np.empty((2, 36), dtype=np.float64),
                ws_t[6],
                ws_t[7],
                ws_t[11],
                ws_t[12],
                ws_t[13],
                ws_t[14],
            )
            np.testing.assert_allclose(Q_f32, Q_f64, atol=5e-5)
            self.assertGreater(Q_f32[0, 0], 0.2)

        # rmseQ must accumulate in float64 so small differences are not lost behind large entries
        A_r = np.zeros((20000, 10), dtype=np.float32)
        B_r = np.full((20000, 10), 5e-4, dtype=np.float32)
        B_r[0, :4] = 1.0
        exact_rmse = float(np.sqrt(np.mean((A_r.astype(np.float64) - B_r.astype(np.float64)) ** 2)))
        self.assertAlmostEqual(float(cy.rmseQ(A_r, B_r)), exact_rmse, places=6)

        # Multi-file admix --out with ".." must write normalized existing paths in .plist
        ref_a = writeClusters(self.root, "adm_a", Z_h[:4], (ctx_h[2][:5] // 3))
        ref_b = writeClusters(self.root, "adm_b", Z_h[4:], ((ctx_h[2][4:] - ctx_h[2][4]) // 3))
        trav_a = self.root / "no_dir" / ".." / "adm_out"
        command(
            "admix", "--clusters", ref_a, ref_b, "--K", 2, "--iter", 2, "--seed", 1, "--out", trav_a
        )
        self.assertFalse((self.root / "no_dir").exists())
        plist = (self.root / "adm_out.K2.s1.plist").read_text().splitlines()
        self.assertEqual(len(plist), 2)
        for line in plist:
            self.assertNotIn("no_dir", line)
            self.assertTrue(Path(line).is_file())

    def test_minibatch_halving_f64_warmup_projection_skip_and_pipelined_fallback(self):
        from hapla import admix

        # Projection skips mini-batching even on W >= 64, and W < 64 enforces the 32-window floor
        rng = np.random.default_rng(912)
        N, W, K = 20, 128, 8
        k = np.full(W, 4, dtype=np.uint32)
        Z = rng.integers(0, 4, (W, 2 * N), dtype=np.uint8)
        ref = writeClusters(self.root, "mb128", Z, np.r_[0, np.cumsum(k)])
        ref_small = writeClusters(self.root, "mb32", Z[:32], np.r_[0, np.cumsum(k[:32])])

        res_small = command(
            "admix",
            "--clusters",
            ref_small,
            "--K",
            4,
            "--random-init",
            "--iter",
            2,
            "--batches",
            16,
            "--out",
            self.root / "small",
        )
        self.assertEqual(readLog(f"{self.root / 'small'}.K4.s42")["Final batches"], "1")
        self.assertNotIn("Mini-batches:", res_small.stdout)

        P_ref = np.full((W * 4, K), 0.25)
        pfile = self.root / "ref.P"
        np.savetxt(pfile, P_ref)
        res_proj = command(
            "admix",
            "--clusters",
            ref,
            "--K",
            K,
            "--projection",
            pfile,
            "--iter",
            2,
            "--batches",
            16,
            "--out",
            self.root / "proj128",
        )
        self.assertEqual(readLog(f"{self.root / 'proj128'}.proj.K{K}.s42")["Final batches"], "1")
        self.assertNotIn("Mini-batches:", res_proj.stdout)

        # Mini-batch warm-up keeps float64 Hessians at K=8, halves on consecutive flat epochs,
        # and switches to float32 Hessians only when entering full-data QN (batches == 1)
        args = Namespace(
            clusters=[str(ref)],
            filelist=None,
            K=K,
            keep=None,
            threads=1,
            seed=42,
            iter=3,
            tole=1e-9,
            batches=4,
            power=2,
            chunk=64,
            als_iter=5,
            als_tole=1e-4,
            subsampling=4,
            random_init=True,
            supervised=None,
            projection=None,
            no_freqs=True,
            prefix="chr",
            out=str(self.root / "halve"),
            snp_vcf=None,
        )
        step_f32, qn_f32 = [], []
        real_step = functions.sqpStep
        real_quasi = functions.sqpQuasi

        def spyStep(P, Q, Pn, Qn, ctx, ws, *a, **kw):
            step_f32.append(ws["f32"])
            return real_step(P, Q, Pn, Qn, ctx, ws, *a, **kw)

        def spyQuasi(P, Q, P1, P2, Pz, Q1, Q2, Qz, ctx, ws, *a, **kw):
            qn_f32.append(ws["f32"])
            return real_quasi(P, Q, P1, P2, Pz, Q1, Q2, Qz, ctx, ws, *a, **kw)

        # Force two consecutive flat epochs so batches halves 4 -> 2 (it 1) -> 1 (it 2)
        like_seq = iter([-10.0, -9.0, -9.5, -9.6])
        real_like = cy.likelihood

        def fakeLike(*a, **kw):
            try:
                return next(like_seq)
            except StopIteration:
                return real_like(*a, **kw)

        with (
            patch.object(functions, "sqpStep", side_effect=spyStep),
            patch.object(functions, "sqpQuasi", side_effect=spyQuasi),
            patch.object(cy, "likelihood", side_effect=fakeLike),
            redirect_stdout(StringIO()),
        ):
            st = admix.main(args)
        self.assertEqual(st["final_batches"], 1)
        # 4 batches in epoch 1 + 2 batches in epoch 2 -> all 6 mini-batch calls in float64
        self.assertEqual(step_f32[:6], [False] * 6)
        # Iteration 3 runs full-data QN with float32 Hessians enabled
        self.assertEqual(qn_f32, [True])

        # Non-speculative pipelined sqpP on fallback matches unpipelined bit-for-bit
        P0, Q0, ctx = fixture(5)
        P_a, Q_a = P0.copy(), Q0.copy()
        P_b, Q_b = P0.copy(), Q0.copy()
        bufs_a = [np.empty_like(P0) for _ in range(3)] + [np.empty_like(Q0) for _ in range(3)]
        bufs_b = [np.empty_like(P0) for _ in range(3)] + [np.empty_like(Q0) for _ in range(3)]
        ws_a = functions.sqpWorkspace(len(Q0), 5, ctx[1])
        ws_b = functions.sqpWorkspace(len(Q0), 5, ctx[1])
        norm = 2.0 * len(Q0) * float(ctx[1].sum())
        ll0 = cy.likelihood(ctx[0], P0, Q0, ctx[2], ws_a["like"], ctx[6], None, norm)
        with patch.object(functions, "_zalSolve", return_value=None):
            ll_a, _, _ = functions.sqpQuasi(P_a, Q_a, *bufs_a, ctx, ws_a, ll0, norm)
            ll_b, _, _ = functions.sqpQuasi(P_b, Q_b, *bufs_b, ctx, ws_b, ll0, norm)
        self.assertTrue(ws_a["p_ready"])
        p_check = np.empty_like(P_a)
        functions.sqpStepP(P_a, Q_a, p_check, ctx, ws_b)
        np.testing.assert_array_equal(ws_a["p_next"], p_check)
        # Clear ws_b's cache and verify pipelined next iteration saves 1 sqpP call & matches exact
        ws_b["p_ready"] = False
        calls_a, calls_b = [0], [0]
        real_p = functions.sqpStepP

        def countP(counter):
            def wrapped(*a, **kw):
                counter[0] += 1
                return real_p(*a, **kw)

            return wrapped

        with patch.object(functions, "sqpStepP", side_effect=countP(calls_a)):
            ll2_a, _, _ = functions.sqpQuasi(P_a, Q_a, *bufs_a, ctx, ws_a, ll_a, norm)
        with patch.object(functions, "sqpStepP", side_effect=countP(calls_b)):
            ll2_b, _, _ = functions.sqpQuasi(P_b, Q_b, *bufs_b, ctx, ws_b, ll_b, norm)
        self.assertEqual(calls_a[0] + 1, calls_b[0])
        self.assertEqual(ll2_a, ll2_b)
        np.testing.assert_array_equal(P_a, P_b)
        np.testing.assert_array_equal(Q_a, Q_b)

        # (P1, Q1)-wins fallback caches P2 == sqpP(P1, Q1), resets ZAL, and sets p_ready
        P_c, Q_c = P0.copy(), Q0.copy()
        bufs_c = [np.empty_like(P0) for _ in range(3)] + [np.empty_like(Q0) for _ in range(3)]
        ws_c = functions.sqpWorkspace(len(Q0), 5, ctx[1])
        ws_c["count"] = 2
        real_step_p = functions.sqpStepP
        p_calls = [0]

        def fakeP1Wins(*a, **kw):
            res = real_step_p(*a, **kw)
            p_calls[0] += 1
            if p_calls[0] == 2:
                return ll0 + 1.0
            if p_calls[0] == 3:
                return ll0 + 0.5
            return res

        with (
            patch.object(functions, "_zalSolve", return_value=None),
            patch.object(functions, "sqpStepP", side_effect=fakeP1Wins),
        ):
            ll_c, _, _ = functions.sqpQuasi(P_c, Q_c, *bufs_c, ctx, ws_c, ll0, norm)
        self.assertEqual(ll_c, ll0 + 1.0)
        self.assertEqual(ws_c["count"], 0)
        self.assertTrue(ws_c["p_ready"])
        p_chk1 = np.empty_like(P_c)
        functions.sqpStepP(P_c, Q_c, p_chk1, ctx, ws_b)
        np.testing.assert_array_equal(ws_c["p_next"], p_chk1)

        # sqpSetPrecision resets p_ready on precision switch and is a no-op for K < 8
        ws_lo = functions.sqpWorkspace(len(Q0), 5, ctx[1], f32_hess=False)
        ws_lo["p_ready"] = True
        functions.sqpSetPrecision(ws_lo, len(Q0), 5, ctx[1], f32_hess=True)
        self.assertFalse(ws_lo["f32"])
        self.assertTrue(ws_lo["p_ready"])
        ws_hi = functions.sqpWorkspace(2, 8, np.array([2], np.uint32), f32_hess=False)
        ws_hi["p_ready"] = True
        functions.sqpSetPrecision(ws_hi, 2, 8, np.array([2], np.uint32), f32_hess=True)
        self.assertTrue(ws_hi["f32"])
        self.assertFalse(ws_hi["p_ready"])

        # DBL_TRUE_MIN subnormals in hapla_log_mul2 must stay finite (not underflow 0.5*5e-324)
        Z_sub = np.zeros((1, 2), dtype=np.uint8)
        c_sub = np.array([0, 4], dtype=np.uint32)
        P_sub = np.array([5e-324, 0.0, 1.0, 1.0], dtype=np.float64)
        Q_sub = np.array([[1.0, 0.0]], dtype=np.float64)
        ll_sub = cy.likelihood(Z_sub, P_sub, Q_sub, c_sub, np.empty(1), None, None, 1.0)
        self.assertTrue(np.isfinite(ll_sub))
        self.assertAlmostEqual(ll_sub, 2.0 * np.log(5e-324), delta=1e-6)

        # Concentrated curvature at large K with f32_hess=True must not flip sign or divide by 0
        K_big, W_big = 210, 500
        k_big = np.full(W_big, 2, dtype=np.uint32)
        c_big = np.arange(0, 2 * W_big + 1, 2, dtype=np.uint32) * K_big
        Z_big = np.zeros((W_big, 2), dtype=np.uint8)
        Z_big[W_big // 2 :, :] = 1
        P_big = np.full((W_big, 2, K_big), 1e-5, dtype=np.float64)
        P_big[:, 0, :2] = 0.5001
        P_big[:, 1, :2] = 0.4999
        P_big[:, 0, 2:] = 1e-5
        P_big[:, 1, 2:] = 1.0 - 1e-5
        P_big = P_big.ravel()
        Q_big = np.full((1, K_big), 1e-5, dtype=np.float64)
        Q_big[0, 0] = 0.5 * (1.0 - (K_big - 2) * 1e-5)
        Q_big[0, 1] = Q_big[0, 0]
        ws_big = cy.sqpWorkspace(1, K_big, k_big, f32_hess=True, fixed=True)
        Q_out_big = np.empty_like(Q_big)
        ll_before = cy.likelihood(Z_big, P_big, Q_big, c_big, np.empty(W_big), None, None, 1.0)
        cy.sqpQ(
            Z_big,
            P_big,
            Q_big,
            Q_out_big,
            k_big,
            c_big,
            None,
            ws_big[6],
            ws_big[7],
            ws_big[11],
            ws_big[12],
            ws_big[13],
            ws_big[14],
            p_out_f=ws_big[3],
            hq_blk=ws_big[5],
        )
        self.assertTrue(np.isfinite(Q_out_big).all())
        ll_after = cy.likelihood(Z_big, P_big, Q_out_big, c_big, np.empty(W_big), None, None, 1.0)
        self.assertGreaterEqual(ll_after, ll_before - 1e-11)

        # --tole 0 on zero-improvement monomorphic windows (W=64) must halve to 1 and converge
        ref_mono = writeClusters(
            self.root, "mono64", np.zeros((64, 8), np.uint8), np.arange(65, dtype=np.int64)
        )
        command(
            "admix",
            "--clusters",
            ref_mono,
            "--K",
            2,
            "--random-init",
            "--tole",
            0,
            "--batches",
            4,
            "--iter",
            10,
            "--out",
            self.root / "mono_out",
        )
        st_mono = readLog(f"{self.root / 'mono_out'}.K2.s42")
        self.assertEqual(st_mono["Final batches"], "1")
        self.assertEqual(st_mono["Converged"], "yes")

        # 32-window floor boundary: W=63 stays at 1 batch while W=64 allows 2
        ref_63 = writeClusters(self.root, "mb63", Z[:63], np.r_[0, np.cumsum(k[:63])])
        command(
            "admix",
            "--clusters",
            ref_63,
            "--K",
            4,
            "--random-init",
            "--iter",
            1,
            "--batches",
            16,
            "--out",
            self.root / "out63",
        )
        self.assertEqual(readLog(f"{self.root / 'out63'}.K4.s42")["Final batches"], "1")

        # likelihood handles K == 0 cleanly
        self.assertEqual(
            cy.likelihood(
                np.zeros((1, 2), np.uint8),
                np.zeros(0),
                np.zeros((1, 0)),
                np.array([0, 1], np.uint32),
                np.zeros(1),
            ),
            0.0,
        )

        # sqpP must stay finite under extreme 2x2 det == +inf, subnormal h, exact zero h, and N == 0
        for C_e in (2, 3):
            for K_e in (2, 3, 8):
                for W_e in (1, 4):
                    for p_small in (1e-105, 1e-195, 1e-315, 0.0):
                        for miss in (False, True):
                            N_e = 4
                            k_e = np.full(W_e, C_e, dtype=np.uint32)
                            c_e = np.r_[0, np.cumsum(k_e)].astype(np.uint32) * K_e
                            Z_e = np.zeros((W_e, 2 * N_e), dtype=np.uint8)
                            Z_e[:, 2:4] = 1
                            Z_e[:, 4] = 0
                            Z_e[:, 5] = 1
                            if miss:
                                Z_e[:, 6] = 255
                                Z_e[:, 7] = 0
                            obs_e = (Z_e != 255).sum(axis=1, dtype=np.uint32) if miss else None
                            P_e = np.full((W_e, C_e, K_e), 0.25, dtype=np.float64)
                            P_e[:, 0, :] = p_small
                            P_e[:, 1, :] = 1.0 - p_small if C_e == 2 else 0.5 - p_small
                            if C_e == 3:
                                P_e[:, 2, :] = 0.5
                            Q_e = np.zeros((N_e, K_e), dtype=np.float64)
                            Q_e[:, 0] = 1.0
                            Q_e[1, 0] = 0.7
                            Q_e[1, 1] = 0.3
                            P_out_e = np.empty(W_e * C_e * K_e, dtype=np.float64)
                            ws_e = cy.sqpWorkspace(N_e, K_e, k_e)
                            cy.sqpP(
                                Z_e,
                                P_e.ravel(),
                                P_out_e,
                                Q_e,
                                k_e,
                                c_e,
                                ws_e[0],
                                ws_e[8],
                                ws_e[9],
                                ws_e[10],
                                np.empty(W_e),
                                None,
                                obs_e,
                                None,
                                0.0,
                                ws_e[2],
                                ws_e[4],
                            )
                            P_res = P_out_e.reshape(W_e, C_e, K_e)
                            self.assertTrue(np.all(np.isfinite(P_res)))
                            np.testing.assert_allclose(P_res.sum(axis=1), 1.0, atol=1e-11)
                            self.assertGreaterEqual(P_res.min(), 1e-5 - 1e-12)

        # sqpQ with subnormal h must escape the vertex without +inf gradients, and huge weights stay finite
        for W_q in (1, 4):
            for K_q in (2, 8):
                k_q = np.full(W_q, 2, dtype=np.uint32)
                c_q = np.r_[0, np.cumsum(k_q)].astype(np.uint32) * K_q
                Z_q = np.zeros((W_q, 2), dtype=np.uint8)
                P_q = np.zeros((W_q, 2, K_q), dtype=np.float64)
                P_q[:, 0, 0] = 1e-315
                P_q[:, 0, 1:] = 1.0
                P_q[:, 1, :] = 1.0 - P_q[:, 0, :]
                Q_q = np.zeros((1, K_q), dtype=np.float64)
                Q_q[0, 0] = 1.0
                Q_out_q = np.empty_like(Q_q)
                ws_q = cy.sqpWorkspace(1, K_q, k_q)
                cy.sqpQ(
                    Z_q,
                    P_q.ravel(),
                    Q_q,
                    Q_out_q,
                    k_q,
                    c_q,
                    ws_q[1],
                    ws_q[6],
                    ws_q[7],
                    ws_q[11],
                    ws_q[12],
                    ws_q[13],
                    ws_q[14],
                    p_out_f=ws_q[3],
                    hq_blk=ws_q[5],
                )
                self.assertTrue(np.all(np.isfinite(Q_out_q)))
                np.testing.assert_allclose(Q_out_q.sum(axis=1), 1.0, atol=1e-11)
                self.assertGreater(Q_out_q[0, 1], 1e-5)

                # Huge finite window weights must stay finite without 0 * inf -> NaN
                P_hw = np.full((W_q, 2, K_q), 0.5, dtype=np.float64)
                P_hw[:, 0, 0] = 0.0
                P_hw[:, 0, 1] = 1e-160
                P_hw[:, 1, :] = 1.0 - P_hw[:, 0, :]
                Q_hw = np.full((1, K_q), 1.0 / K_q, dtype=np.float64)
                Q_hw_out = np.empty_like(Q_hw)
                cy.sqpQ(
                    Z_q,
                    P_hw.ravel(),
                    Q_hw,
                    Q_hw_out,
                    k_q,
                    c_q,
                    ws_q[1],
                    ws_q[6],
                    ws_q[7],
                    ws_q[11],
                    ws_q[12],
                    ws_q[13],
                    ws_q[14],
                    weights=np.full(W_q, 1e160, dtype=np.float64),
                    p_out_f=ws_q[3],
                    hq_blk=ws_q[5],
                )
                self.assertTrue(np.all(np.isfinite(Q_hw_out)))
                np.testing.assert_allclose(Q_hw_out.sum(axis=1), 1.0, atol=1e-11)

        # sqpP with N == 0 and W > 0 must copy P into P_out and zero like
        k_n0 = np.array([2, 3], dtype=np.uint32)
        c_n0 = np.array([0, 4, 10], dtype=np.uint32)
        P_n0 = np.linspace(0.1, 0.9, 10, dtype=np.float64)
        P_n0_out = np.full(10, -99.0, dtype=np.float64)
        like_n0 = np.full(2, 7.0, dtype=np.float64)
        ws_n0 = cy.sqpWorkspace(1, 2, k_n0)
        ll_n0 = cy.sqpP(
            np.empty((2, 0), dtype=np.uint8),
            P_n0,
            P_n0_out,
            np.empty((0, 2), dtype=np.float64),
            k_n0,
            c_n0,
            ws_n0[0],
            ws_n0[8],
            ws_n0[9],
            ws_n0[10],
            like_n0,
        )
        self.assertEqual(ll_n0, 0.0)
        np.testing.assert_array_equal(P_n0_out, P_n0)
        np.testing.assert_array_equal(like_n0, 0.0)
