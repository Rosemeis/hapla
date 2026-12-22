"""Independent dense residual projections, missingness, and transactional CLI output."""

__author__ = "Jonas Meisner"

import io
import unittest
from pathlib import Path

import numpy as np
from hapla.eval_cy import writeMatrix
from helpers import TemporaryTests, command, writeClusters

from hapla.eval import correlation, covariance


### Build cluster labels and ancestry proportions with optional missingness
def fixture(missing=False, N=27):
    rng = np.random.default_rng(171)
    k = np.array([2, 7, 1, 255, 4, 3])
    Z = np.array([rng.integers(C, size=2 * N) for C in k], np.uint8)
    if missing:
        Z[rng.random(Z.shape) < 0.25] = 255
        Z[:, :2] = 255
        Z[1] = 255
        Z[2] = 255
        k[2] = 0
    c = np.r_[0, np.cumsum(k)].astype(np.int64)
    obs = (Z != 255).sum(axis=1) if missing else None
    Q = rng.dirichlet(np.ones(3), size=N)
    return Z, c, obs, Q


### Compute residual covariances through explicit dosage projections
def dense(Z, c, Q):
    N = len(Q)
    C, E = np.zeros((N, N)), np.zeros((N, N))
    for z, K in zip(Z, np.diff(c)):
        if not K:
            continue
        obs = (z.reshape(N, 2) != 255).sum(axis=1)
        D = obs[:, None] * Q
        H = D @ np.linalg.pinv(D, rcond=np.finfo(float).eps * max(D.shape))
        R = np.eye(N) - H
        X = np.array([(z.reshape(N, 2) == k).sum(axis=1) for k in range(K)], float).T
        fitted = H @ X
        v = np.zeros(N)
        for i in range(N):
            if obs[i]:
                for mean in fitted[i]:
                    if 0 < mean < obs[i]:
                        v[i] += mean * (1 - mean / obs[i]) / K
        C += (R @ X) @ (R @ X).T / K
        E += R @ np.diag(v) @ R.T
    return C, E


### Compare native covariance kernels with dense projections
class CovarianceTests(unittest.TestCase):
    def test_dense_complete_missing_and_rank_deficient_projections(self):
        for missing in (False, True):
            Z, c, obs, Q = fixture(missing)
            for kind in ("full", "singular", "nearly_singular"):
                q = Q.copy()
                if kind != "full":
                    q[:, 1] = q[:, 0] + (1e-8 * q[:, 2] if kind == "nearly_singular" else 0)
                    q /= q.sum(axis=1, keepdims=True)
                C, E = dense(Z, c, q)
                for chunk in (255, 4096):
                    actual = covariance([(Z, c, obs)], q, chunk)
                    for A, B in zip(actual, (C, E)):
                        np.testing.assert_allclose(A, B, atol=2e-12)
                        np.testing.assert_allclose(A, A.T, atol=2e-15)
                    for A, B in zip(actual, (C, E)):
                        np.testing.assert_allclose(
                            correlation(A), correlation(B.copy()), atol=3e-12
                        )

    def test_zero_information_and_no_residual_degrees_of_freedom(self):
        for missing in (False, True):
            Z, c, obs, _ = fixture(missing, N=3)
            Q = np.eye(3)
            C, E = covariance([(Z, c, obs)], Q)
            np.testing.assert_array_equal(C, 0)
            np.testing.assert_array_equal(E, 0)
        Z, c, obs = np.full((3, 8), 255, np.uint8), np.zeros(4, np.int64), np.zeros(3, np.int64)
        for A in covariance([(Z, c, obs)], np.full((4, 2), 0.5)):
            np.testing.assert_array_equal(correlation(A), 0)

    def test_shared_missingness_and_observed_runs_across_blocks(self):
        Z, c, _, Q = fixture(False)

        # Equal observed counts give the same fitted basis, regardless of which copy is missing
        Z[[0, 3], 0] = 255
        Z[4, 1] = 255
        Z[5, 3:6] = 255
        obs = (Z != 255).sum(axis=1)
        for chunk in (255, 4096):
            got = covariance([(Z, c, obs)], Q, chunk)
            for A, B in zip(got, dense(Z, c, Q)):
                np.testing.assert_allclose(A, B, atol=2e-12)

    def test_tile_boundaries_large_k_buckets_and_multifile_missingness(self):
        rng = np.random.default_rng(2027)

        # 70 windows sharing K=5 (exceeds 63-window uint8 flush boundary) plus mixed K
        k_vec = np.array([5] * 70 + [1, 2, 17, 64, 0, 255], dtype=np.int64)
        c = np.r_[0, np.cumsum(k_vec)].astype(np.int64)
        for N in (1, 7, 16, 63, 64, 65, 129):
            Z = np.zeros((len(k_vec), 2 * N), dtype=np.uint8)
            for w, K in enumerate(k_vec):
                if K:
                    Z[w] = rng.integers(0, K, size=2 * N, dtype=np.uint8)
                else:
                    Z[w] = 255
            Q = rng.dirichlet(np.ones(4), size=N)

            # Test complete (excluding K=0 row)
            Z_c = Z[k_vec > 0]
            c_c = np.r_[0, np.cumsum(k_vec[k_vec > 0])].astype(np.int64)
            C_ref, E_ref = dense(Z_c, c_c, Q)
            C_got, E_got = covariance([(Z_c, c_c, None)], Q)
            np.testing.assert_allclose(C_got, C_ref, atol=2e-11)
            np.testing.assert_allclose(E_got, E_ref, atol=2e-11)
            np.testing.assert_array_equal(C_got, C_got.T)
            np.testing.assert_array_equal(E_got, E_got.T)

            # Inject shared, half-missing, and sporadic missingness across 2 files
            Z_m = Z.copy()
            Z_m[0::10, 0] = 255
            if N > 2:
                Z_m[1::15, 2:5] = 255
                Z_m[2, 1] = 255
            obs = (Z_m != 255).sum(axis=1)
            split = 35
            d2 = [
                (Z_m[:split], c[: split + 1], obs[:split]),
                (Z_m[split:], c[split:] - c[split], obs[split:]),
            ]
            C_ref_m, E_ref_m = dense(Z_m, c, Q)
            C_got_m, E_got_m = covariance(d2, Q)
            np.testing.assert_allclose(C_got_m, C_ref_m, atol=2e-11)
            np.testing.assert_allclose(E_got_m, E_ref_m, atol=2e-11)
            np.testing.assert_array_equal(C_got_m, C_got_m.T)
            np.testing.assert_array_equal(E_got_m, E_got_m.T)

    def test_wide_q_and_validation_guards(self):
        from hapla import eval_cy as cy

        rng = np.random.default_rng(314)

        # Wide Q (KQ > N) with rank < N
        N = 4
        Q = np.zeros((N, 6), dtype=np.float64)
        Q[:, 0] = 0.5
        Q[:, 1] = 0.5
        Z = rng.integers(0, 3, size=(5, 2 * N), dtype=np.uint8)
        c = np.arange(0, 18, 3, dtype=np.int64)
        C_ref, E_ref = dense(Z, c, Q)
        C_got, E_got = covariance([(Z, c, None)], Q)
        np.testing.assert_allclose(C_got, C_ref, atol=2e-12)
        np.testing.assert_allclose(E_got, E_ref, atol=2e-12)

        # subsetLabels rejects out-of-range labels and sample indices
        bad_Z = Z.copy()
        bad_Z[0, 0] = 3
        with self.assertRaises(ValueError):
            cy.subsetLabels(bad_Z, c, np.array([0, 1], dtype=np.uint32))
        with self.assertRaises(ValueError):
            cy.subsetLabels(Z, c, np.array([N], dtype=np.uint32))


### Check residual output, sample order, and failed writes
class EvaluationPipeline(TemporaryTests):
    def test_saved_q_ids_must_match_cluster_order(self):
        Z, c, _, Q = fixture(False)
        ref = writeClusters(self.root, "ref", Z, c)
        qfile = self.root / "swapped.Q"
        np.savetxt(qfile, Q)
        side = qfile.with_suffix(".ids")
        side.write_text("".join(f"s{i}\n" for i in reversed(range(len(Q)))))
        out = self.root / "order"
        res = command("eval", "--clusters", ref, "--qfile", qfile, "--out", out, success=False)
        self.assertIn("Q sample IDs differ", res.stderr)
        side.unlink()
        command("eval", "--clusters", ref, "--qfile", qfile, "--out", out)

    def test_parallel_text_blocks_match_numpy_rounding_and_subtraction(self):
        rng = np.random.default_rng(96)
        A = rng.uniform(-1, 1, (129, 513))
        x = (np.arange(-10000, 10000) + 0.5) / 10000
        A.flat[:60000] = np.r_[x, np.nextafter(x, -np.inf), np.nextafter(x, np.inf)]
        A.flat[-10:] = [0, -0.0, 2, -2, 3, -3, np.nan, np.inf, -np.inf, 1e-300]
        B = rng.uniform(-1, 1, A.shape)
        for sub in (None, B):
            ref = io.StringIO()
            np.savetxt(ref, A if sub is None else A - sub, fmt="%.4f")
            pth = self.root / "matrix"
            with pth.open("wb") as dst:
                writeMatrix(dst.fileno(), A, sub)
            self.assertEqual(pth.read_text(), ref.getvalue())
        with self.assertRaises(ValueError):
            writeMatrix(-1, A, B[:1])
        with self.assertRaises(OSError):
            writeMatrix(-1, A)

    def test_observed_subsets_match_dense_reference(self):
        Z, c, _, Q = fixture(False)
        idx = np.array([15, 6, 2, 19, 4])
        h = np.column_stack((2 * idx, 2 * idx + 1)).ravel()
        qfile, keep = self.root / "Q", self.root / "keep"
        np.savetxt(qfile, Q[idx])
        keep.write_text("".join(f"s{i}\n" for i in idx))
        C, E = dense(Z[:, h], c, Q[idx])
        for missing in (False, True):
            if missing:
                Z[:, :2] = 255
            ref = writeClusters(self.root, "ref", Z, c)
            out = self.root / "subset"
            command("eval", "--clusters", ref, "--qfile", qfile, "--keep", keep, "--out", out)
            np.testing.assert_allclose(
                np.loadtxt(f"{out}.bhat"), correlation(C.copy()), atol=5.1e-5
            )
            np.testing.assert_allclose(
                np.loadtxt(f"{out}.chat"), correlation(E.copy()), atol=5.1e-5
            )

    def test_threads_missing_windows_and_explicit_keep_order(self):
        Z, c, _, Q = fixture(True)
        ref = writeClusters(self.root, "ref", Z, c)
        qfile = self.root / "Q"
        np.savetxt(qfile, Q)
        expected = [correlation(A) for A in dense(Z, c, Q)]
        expected.append(expected[0] - expected[1])
        a = writeClusters(self.root, "a", Z[:2], c[:3])
        b = writeClusters(self.root, "b", Z[2:], c[2:] - c[2])
        files = self.root / "files"
        files.write_text(f"{a}\n{b}\n")
        outputs = []
        for i, opt in enumerate(
            (("--clusters", ref), ("--clusters", ref), ("--filelist", files), ("--clusters", a, b))
        ):
            out = self.root / f"eval{i}"
            command("eval", *opt, "--qfile", qfile, "--threads", 1 if i == 0 else 4, "--out", out)
            outputs.append([Path(f"{out}{s}").read_bytes() for s in (".bhat", ".chat", ".corres")])
            for s, A in zip((".bhat", ".chat", ".corres"), expected):
                np.testing.assert_allclose(np.loadtxt(f"{out}{s}"), A, atol=5.1e-5)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[2], outputs[3])
        idx = np.array([20, 7, 0, 2, 11, 9])
        keep = self.root / "keep"
        keep.write_text("".join(f"s{i}\n" for i in idx))
        np.savetxt(qfile, Q[idx])
        out = self.root / "subset"
        command("eval", "--clusters", ref, "--qfile", qfile, "--keep", keep, "--out", out)
        self.assertEqual(Path(f"{out}.ids").read_text(), keep.read_text())
        h = np.column_stack((idx * 2, idx * 2 + 1)).ravel()
        C, E = dense(Z[:, h], c, Q[idx])
        np.testing.assert_allclose(np.loadtxt(f"{out}.bhat"), correlation(C), atol=5.1e-5)
        np.testing.assert_allclose(np.loadtxt(f"{out}.chat"), correlation(E), atol=5.1e-5)

    def test_invalid_inputs_preserve_outputs_and_report_cli_errors(self):
        Z, c, _, Q = fixture(True)
        ref = writeClusters(self.root, "ref", Z, c)
        qfile = self.root / "Q"
        out = self.root / "eval"
        for s in (".bhat", ".chat", ".corres", ".log", ".ids"):
            Path(f"{out}{s}").write_text("previous")
        for bad in (Q * 2, Q * np.nan, Q[:1], Q[:, :1], -Q):
            np.savetxt(qfile, bad)
            result = command(
                "eval", "--clusters", ref, "--qfile", qfile, "--out", out, success=False
            )
            self.assertIn("error:", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            for s in (".bhat", ".chat", ".corres", ".log", ".ids"):
                self.assertEqual(Path(f"{out}{s}").read_text(), "previous")
        np.savetxt(qfile, Q)
        keep = self.root / "keep"
        keep.write_text("s0\nunknown\n")
        result = command(
            "eval", "--clusters", ref, "--qfile", qfile, "--keep", keep, "--out", out, success=False
        )
        self.assertIn("absent", result.stderr)
        result = command("eval", "--clusters", ref, "--qfile", qfile, "--out", ref, success=False)
        self.assertIn("conflicts", result.stderr)

    def test_zero_residual_correlation_suppresses_roundoff_noise(self):
        # Pure discrete ancestries (X exactly in col(Q)) must yield exact zero correlations
        N, W = 12, 50
        anc = np.repeat(np.arange(3), N // 3)
        Q = np.eye(3)[anc]
        Z = np.tile(np.repeat(anc, 2), (W, 1)).astype(np.uint8)
        c = np.arange(0, 3 * (W + 1), 3, dtype=np.int64)
        C, E, (s_scale, v_scale) = covariance([(Z, c, None)], Q, return_scale=True)
        np.testing.assert_array_equal(correlation(C, s_scale), np.zeros((N, N)))
        np.testing.assert_array_equal(correlation(E, v_scale), np.zeros((N, N)))

        # Missing-data flushes before gramAccum must still compute true pre-projection s_scale
        N_m, W_m = 20, 16
        Q_m = np.zeros((N_m, 4), dtype=np.float64)
        Q_m[:4, 0] = 1.0
        Q_m[4:8, 1] = 1.0
        w_mix = np.linspace(0.15, 0.85, N_m - 8)
        Q_m[8:, 2] = w_mix
        Q_m[8:, 3] = 1.0 - w_mix
        anc_m = np.r_[np.zeros(4, int), np.ones(4, int), np.full(N_m - 8, 2, int)]
        Z_m = np.tile(np.repeat(anc_m, 2), (W_m, 1)).astype(np.uint8)
        for w in range(W_m):
            Z_m[w, 2 * ((w + 1) % N_m)] = 255
        c_m = np.arange(0, 3 * (W_m + 1), 3, dtype=np.int64)
        obs_m = (Z_m != 255).sum(axis=1)
        C_m, E_m, (s_m, v_m) = covariance([(Z_m, c_m, obs_m)], Q_m, chunk=16, return_scale=True)
        self.assertGreater(s_m, 1.0)
        np.testing.assert_array_equal(correlation(C_m, s_m), np.zeros((N_m, N_m)))
        np.testing.assert_array_equal(correlation(E_m, v_m), np.zeros((N_m, N_m)))

        # missingPattern must reject odd haplotype lengths
        from hapla import eval_cy

        with self.assertRaises(ValueError):
            eval_cy.missingPattern(np.zeros(3, dtype=np.uint8))

        # Off-diagonal tile (>64 samples) with zero-norm column must produce +0.0, never -0.0 or NaN
        N_big = 70
        C_big = np.full((N_big, N_big), -0.25, dtype=np.float64)
        np.fill_diagonal(C_big, 1.0)
        C_big[66, 66] = 0.0
        C_big[67, 67] = -1e-20
        R_big = correlation(C_big, 1.0)
        self.assertTrue(np.all(np.isfinite(R_big)))
        for idx in (66, 67):
            np.testing.assert_array_equal(R_big[idx, :], 0.0)
            np.testing.assert_array_equal(R_big[:, idx], 0.0)
            self.assertFalse(np.any(np.signbit(R_big[idx, :])))
            self.assertFalse(np.any(np.signbit(R_big[:, idx])))

        # gramAccum(mirror=True) must mirror upper triangle even on empty W=0
        S_empty = np.array([[1.0, 2.0], [0.0, 3.0]])
        eval_cy.gramAccum(np.zeros((0, 4), np.uint8), np.zeros(1, np.int64), S_empty, mirror=True)
        self.assertEqual(S_empty[1, 0], 2.0)

        # evalPatterns must reject empty pat_m_off and use zero-residual status 2 when n_obs == K
        with self.assertRaises(ValueError):
            eval_cy.evalPatterns(
                [(np.zeros((1, 4), np.uint8), np.array([0, 2], np.int64))],
                np.eye(2),
                np.zeros(0, np.int64),
                np.zeros(0, np.uint32),
                np.zeros(0, np.uint8),
                np.zeros(1, np.int64),
                np.zeros(0, np.int32),
                np.zeros(0, np.int64),
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.zeros((2, 2)),
                np.zeros(2),
            )
        st_eq, _, _ = eval_cy.evalPatterns(
            [(np.array([[0, 1, 1, 0]], np.uint8), np.array([0, 2], np.int64))],
            np.eye(2),
            np.array([0, 0], np.int64),
            np.zeros(0, np.uint32),
            np.zeros(0, np.uint8),
            np.array([0, 1], np.int64),
            np.array([0], np.int32),
            np.array([0], np.int64),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
            np.zeros(2),
        )
        self.assertEqual(int(st_eq[0]), 2)

        # writeMatrix must format large finite floats (|val| >= 1e26) without raising OSError
        huge = np.array([[1e26, -1e30], [1e300, -1e300]], dtype=np.float64)
        huge_path = self.root / "huge.txt"
        with open(huge_path, "wb") as dst:
            writeMatrix(dst.fileno(), huge)
        lines = huge_path.read_text(encoding="ascii").splitlines()
        self.assertEqual(len(lines), 2)
        for row_s, row_v in zip(lines, huge):
            self.assertEqual(row_s, " ".join(f"{v:.4f}" for v in row_v))

    def test_eval_windows_handles_omp_thread_limit_below_num_threads(self):
        import os
        import subprocess
        import sys
        from pathlib import Path

        import hapla

        code = (
            "import numpy as np\n"
            "from hapla import eval_cy\n"
            "rng = np.random.default_rng(7)\n"
            "W, N, R = 64, 512, 8\n"
            "Z = rng.integers(0, 4, (W, 2 * N), dtype=np.uint8)\n"
            "c = np.arange(0, (W + 1) * 4, 4, dtype=np.int64)\n"
            "U = rng.standard_normal((N, R))\n"
            "U, _ = np.linalg.qr(U)\n"
            "U = np.ascontiguousarray(U, dtype=np.float64)\n"
            "idx = np.arange(W, dtype=np.int64)\n"
            "B = np.zeros((N, R))\n"
            "A = np.zeros((R, R))\n"
            "v = np.zeros(N)\n"
            "eval_cy.evalWindows(Z, c, idx, U, v, None, B, A)\n"
            "print(f'{v.sum():.10f} {B.sum():.10f} {A.sum():.10f}')\n"
        )
        py_path = str(Path(hapla.__file__).resolve().parent.parent)
        env1 = {
            **os.environ,
            "PYTHONPATH": py_path,
            "OMP_NUM_THREADS": "1",
            "OMP_THREAD_LIMIT": "1",
        }
        env2 = {
            **os.environ,
            "PYTHONPATH": py_path,
            "OMP_NUM_THREADS": "8",
            "OMP_THREAD_LIMIT": "2",
        }
        r1 = subprocess.run(
            [sys.executable, "-c", code],
            env=env1,
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
        r2 = subprocess.run(
            [sys.executable, "-c", code],
            env=env2,
            check=True,
            text=True,
            capture_output=True,
            timeout=60,
        )
        a1 = [float(x) for x in r1.stdout.strip().split()]
        a2 = [float(x) for x in r2.stdout.strip().split()]
        np.testing.assert_allclose(a2, a1, rtol=1e-10, atol=1e-10)
