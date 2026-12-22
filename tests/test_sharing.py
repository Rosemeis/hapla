"""Exhaustive references for linked sharing, sparse products, and CLI boundaries."""

__author__ = "Jonas Meisner"

from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import TemporaryTests, command, readLog, writeClusters

from hapla import sharing, struct
from hapla import sharing_cy as cy
from hapla.formats import readMetadata, readWindows


### Find nonextendable best suffixes by exhaustive comparison
def exactMatches(Z, cut, info, rank, cap):
    W, H = Z.shape
    out = []
    for w in range(1, W + 1):
        for h in range(H):
            starts = {}
            for g in range(H):
                if h // 2 == g // 2:
                    continue
                b = w
                while b and info[b - 1] and Z[b - 1, h] != 255 and Z[b - 1, h] == Z[b - 1, g]:
                    b -= 1
                    if cut[b]:
                        break
                starts[g] = b
            b = min(starts.values())
            donors = [g for g, s in starts.items() if s == b]
            if b == w:
                continue
            if w < W and not cut[w] and info[w] and Z[w, h] != 255:
                if any(Z[w, h] == Z[w, g] for g in donors):
                    continue
            out.extend((h, g, b, w) for g in sorted(donors, key=lambda g: rank[g])[:cap])
    return np.asarray(out, dtype=np.uint32).reshape(-1, 4)


### Calculate dense sharing for small fixtures
def exactSharing(rec, H, x, left, right):
    P = np.zeros((H, len(x), H))
    for h, g, b, e in rec:
        P[h, b:e, g] += (x[b:e] - left[b]) * (right[e - 1] - x[b:e])
    den = P.sum(axis=2)
    np.divide(P, den[:, :, None], out=P, where=den[:, :, None] > 0)
    C = np.einsum("hwg,w->hg", P, right - left)
    C = C.reshape(H // 2, 2, H // 2, 2).sum(axis=(1, 3))
    cov = ((den > 0) @ (right - left)).reshape(-1, 2).sum(axis=1)
    return C, cov


### Check matching and products against independent references
class SharingTests(TemporaryTests):
    def test_cached_rows_match_separate_centering_bits_and_positive_zero(self):
        rng = np.random.default_rng(736)
        N = 137
        C = rng.uniform(0.1, 1, (N, N))
        C[rng.random(C.shape) < 0.8] = 0
        C[:, 0] += 1
        C[:, -1] = 0
        i, j = np.nonzero(C)
        ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=N))]
        raw = (ptr, j.astype(np.uint32), C[i, j])
        for root in (False, True):
            data = sharing.profiles(
                [raw, raw], 2 * C.sum(axis=1), self.root / f"rows{root}", root=root
            )
            row, col, val = data[0]
            expected = np.zeros_like(C)
            for i in range(N):
                js = col[row[i] : row[i + 1]]
                self.assertEqual(len(js), len(np.unique(js)))
                expected[i, js] += val[row[i] : row[i + 1]]
            mean, _ = sharing.moments(data)
            expected -= mean
            for beg in range(0, N, 13):
                end = min(beg + 13, N)
                actual = np.empty((end - beg, N))
                cy.rows(*data[0], beg, mean, actual)
                np.testing.assert_array_equal(
                    actual.view(np.uint64), expected[beg:end].view(np.uint64)
                )
                np.testing.assert_array_equal(actual[:, -1].view(np.uint64), 0)

    def test_triangle_tiles_pack_in_place(self):
        for N, tile in ((1, 1), (7, 1), (7, 3), (7, 7), (257, 128)):
            X = np.arange(N * N, dtype=np.float32).reshape(N, N)
            for beg in range(0, N, tile):
                end = min(beg + tile, N)
                T = X[beg:end, :end].copy()
                expected = np.concatenate([X[i, : i + 1] for i in range(beg, end)])
                n = cy.pack(T, beg)
                np.testing.assert_array_equal(T.reshape(-1)[:n], expected)

    def test_cached_metadata_and_category_counts_preserve_sharing(self):
        rng = np.random.default_rng(39)
        Z = rng.integers(0, 3, (29, 20), dtype=np.uint8)
        Z[3], Z[7] = 255, 1
        k = np.full(len(Z), 255, np.int64)
        k[3] = 0
        src = writeClusters(self.root, "input", Z, np.r_[0, np.cumsum(k)])
        meta = []
        paths, ids, k, sizes = readMetadata([src], meta=meta)
        levels = np.empty(len(k), np.uint8)
        data, p = struct.readData(paths, k, sizes, len(ids))
        lean, q = struct.readData(paths, k, sizes, len(ids), freq=False, levels=levels)
        self.assertIsNone(q)
        seen = np.r_[0, np.cumsum(p > 0, dtype=np.int64)]
        expect = np.diff(seen[data[0][1]]) > 1
        with patch("hapla.sharing.readWindows", side_effect=AssertionError("Repeated metadata")):
            actual = sharing.chromosomes(paths, lean, levels, meta)
        np.testing.assert_array_equal(actual[0][3], expect)
        out = []
        for n in range(2):
            tmp = self.root / f"cache{n}"
            tmp.mkdir()
            opts = dict(meta=meta) if n else {}
            d, cov, _ = sharing.build(paths, lean, levels, ids, tmp, **opts)
            out.append((d, cov))
        np.testing.assert_array_equal(out[0][1], out[1][1])
        for a, b in zip(out[0][0], out[1][0]):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_categorical_pbwt_matches_exhaustive_reference(self):
        rng = np.random.default_rng(72)
        for rep in range(35):
            W, H = 19, 14 if rep < 30 else 80
            Z = rng.integers(0, 4, (W, H), dtype=np.uint8)
            Z[rng.random(Z.shape) < 0.09] = 255
            if rep % 3 == 0:
                Z[3:9] = np.tile(np.arange(H) % 2, (6, 1))
            info = np.array([len(set(row) - {255}) > 1 for row in Z], np.uint8)
            cut = (rng.random(W) < 0.1).astype(np.uint8)
            cut[0] = 1
            rank = rng.permutation(H).astype(np.int64)
            cap = (1, 3, 16, H)[rep % 4]
            path = self.root / str(rep)
            count, total, _ = cy.matches(Z, cut, info, rank, cap, bytes(path))
            actual = np.fromfile(path, np.uint32).reshape(-1, 4)
            expected = exactMatches(Z, cut, info, rank, cap)
            self.assertEqual(sorted(map(tuple, actual)), sorted(map(tuple, expected)))
            self.assertEqual(total, len(expected))
            np.testing.assert_array_equal(count, np.bincount(expected[:, 0], minlength=H))
            for h in range(H):
                np.testing.assert_array_equal(
                    actual[actual[:, 0] == h], expected[expected[:, 0] == h]
                )

    def test_dense_products_and_eigenspaces(self):
        rng = np.random.default_rng(42)
        Z = rng.integers(0, 3, (43, 18), dtype=np.uint8)
        Z[8:11, 0] = 255
        Z[20:25] = Z[19]
        info = np.ones(len(Z), np.uint8)
        cut = np.zeros(len(Z), np.uint8)
        cut[[0, 18]] = 1
        rank = rng.permutation(Z.shape[1]).astype(np.int64)
        x = np.cumsum(rng.uniform(0.1, 0.4, len(Z)))
        left, right = x - 0.025, x + 0.025
        path = self.root / "cache"
        path.mkdir()
        count, _, _ = cy.matches(Z, cut, info, rank, 4, bytes(path / "matches"))
        rec = np.fromfile(path / "matches", np.uint32).reshape(-1, 4)
        C, exposure = exactSharing(rec, Z.shape[1], x, left, right)
        data, cov = sharing.paint(path, count, x, left, right)
        np.testing.assert_allclose(cov, exposure, atol=1e-13)
        row, col, val = data
        actual = np.zeros_like(C)
        for i in range(len(C)):
            actual[i, col[row[i] : row[i + 1]]] = val[row[i] : row[i + 1]]
        np.testing.assert_allclose(actual, C, atol=1e-13)
        np.testing.assert_allclose(np.diag(C), 0, atol=0)
        C /= exposure[:, None]
        np.testing.assert_allclose(C.sum(axis=1), 1, atol=2e-15)
        Q = rng.normal(size=(len(C), 5))
        for root in (False, True):
            Y = np.sqrt(C) if root else C
            B = Y - Y.mean(axis=0)
            d = sharing.profiles([data], cov, self.root / f"profiles{root}", root=root)
            np.testing.assert_allclose(sharing.product(d, Q), B @ Q, atol=1e-13)
            np.testing.assert_allclose(sharing.product(d, Q, True), B.T @ Q, atol=1e-13)

            # Chromosome accumulation must normalize once using combined exposure
            merged = sharing.profiles([data, data], 2 * cov, self.root / f"merged{root}", root=root)
            np.testing.assert_allclose(sharing.product(merged, Q), B @ Q, atol=1e-13)
            V, S = sharing.pca(d, 4, 2, 92)
            U, exact, _ = np.linalg.svd(B, full_matrices=False)
            np.testing.assert_allclose(S, exact[:4], atol=1e-13)
            np.testing.assert_allclose(V.T @ V, np.eye(4), atol=2e-12)
            np.testing.assert_allclose(V @ V.T, U[:, :4] @ U[:, :4].T, atol=2e-12)

    def test_full_kernel_combines_chromosomes_before_transformation(self):
        rng = np.random.default_rng(171)
        N = 17
        data, C = [], np.zeros((N, N))
        for n in range(2):
            A = rng.uniform(0.1, 1, (N, N))
            A[rng.random(A.shape) < 0.6] = 0
            A[n] = 0
            np.fill_diagonal(A, 0)
            i, j = np.nonzero(A)
            ptr = np.r_[0, np.cumsum(np.bincount(i, minlength=N))]
            col, val = j.astype(np.uint32), A[i, j]
            data.append((ptr, col, val))
            C += A
        cov = C.sum(axis=1)
        C /= cov[:, None]
        for root in (False, True):
            Y = np.sqrt(C) if root else C
            B = Y - Y.mean(axis=0)
            d = sharing.profiles(data, cov, self.root / f"profiles{root}", root=root)
            mean, ss = sharing.moments(d)
            np.testing.assert_allclose(mean, Y.mean(axis=0), atol=1e-15)
            np.testing.assert_allclose(ss, np.sum(B * B), rtol=1e-13)
            scale = (N - 1) / ss
            G = scale * (B @ B.T)
            for tile in (1, 4, N):
                path = self.root / "kernel.bin"
                sharing.grm(path, d, mean, ss, tile)
                actual = np.fromfile(path, "<f4")
                self.assertEqual(path.stat().st_size, 4 * N * (N + 1) // 2)
                np.testing.assert_allclose(actual, G[np.tril_indices(N)], rtol=1e-6, atol=1e-6)
            V, S = sharing.pca(d, N - 1, 2, 42)
            np.testing.assert_allclose(V.T @ V, np.eye(N - 1), atol=1e-12)
            np.testing.assert_allclose((V * (S * S * scale)) @ V.T, G, atol=1e-12)
            np.testing.assert_allclose(G @ V, V * (S * S * scale), atol=1e-12)
            np.testing.assert_allclose(G.sum(axis=0), 0, atol=1e-12)
            self.assertAlmostEqual(np.trace(G), N - 1)

    def test_uniform_profiles_keep_small_centered_variance(self):
        # Uniform off-diagonal profiles have squared centered norm 1/(N-1), or 1 with sqrt
        N = 2001
        ptr = np.arange(N + 1, dtype=np.int64) * (N - 1)
        col = np.tile(np.arange(N - 1, dtype=np.uint32), (N, 1))
        col += col >= np.arange(N)[:, None]
        data = [(ptr, col.ravel(), np.ones(N * (N - 1)))]
        for root in (False, True):
            d = sharing.profiles(
                data,
                np.full(N, N - 1, dtype=float),
                self.root / f"uniform{root}",
                root=root,
                transpose=False,
            )
            mean, ss = sharing.moments(d)
            np.testing.assert_allclose(mean, (np.sqrt(N - 1) if root else 1) / N, rtol=1e-11)
            np.testing.assert_allclose(ss, 1 if root else 1 / (N - 1), rtol=1e-9)

    def test_ties_are_label_and_sample_order_invariant(self):
        rng = np.random.default_rng(6)
        Z = rng.integers(0, 2, (25, 22), dtype=np.uint8)
        Z[4:18] = np.tile(np.arange(22) % 3, (14, 1))
        rank = rng.permutation(Z.shape[1]).astype(np.int64)
        info, cut = np.ones(len(Z), np.uint8), np.zeros(len(Z), np.uint8)
        cut[0] = 1
        h = (2 * rng.permutation(11)[:, None] + [0, 1]).ravel()
        expected = None
        for rep, (z, r) in enumerate(((Z, rank), (8 - Z, rank), (Z[:, h].copy(), rank[h]))):
            path = self.root / str(rep)
            cy.matches(z, cut, info, r, 3, bytes(path))
            rec = np.fromfile(path, np.uint32).reshape(-1, 4)
            if rep == 2:
                rec[:, :2] = h[rec[:, :2]]
            actual = sorted(map(tuple, rec))
            if expected is None:
                expected = actual
            self.assertEqual(actual, expected)

    def test_different_phased_tuples_with_identical_dosages(self):
        Z = np.array([[0, 1, 0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 1, 0, 1, 0]], np.uint8)
        cut, info = np.array([1, 0], np.uint8), np.ones(2, np.uint8)
        path = self.root / "tuples"
        cy.matches(Z, cut, info, np.arange(8, dtype=np.int64), 8, bytes(path))
        rec = np.fromfile(path, np.uint32).reshape(-1, 4)
        C, cov = exactSharing(rec, 8, np.array([0.5, 1.5]), np.arange(2), np.arange(1, 3))
        C /= cov[:, None]
        self.assertGreater(C[0, 1], C[0, 2])
        self.assertGreater(C[2, 3], C[2, 0])

    def test_geometry_constants_and_gaps(self):
        rows = [("1", b, b + 4, 4, 2, 2) for b in (1, 10, 20, 1000)]
        info = np.array([True, False, True, True])
        x, left, right, cut = sharing.geometry(rows, info, 50)
        np.testing.assert_allclose(x, np.array([3, 12, 22, 1002]) / 1e6)
        np.testing.assert_array_equal(cut, 1)
        np.testing.assert_allclose(right - left, 4e-6)
        with self.assertRaisesRegex(ValueError, "nonoverlapping"):
            sharing.geometry(rows[::-1], info, 50)

    def test_cli_threads_and_file_partitioning(self):
        rng = np.random.default_rng(81)
        Z = rng.integers(0, 3, (29, 20), dtype=np.uint8)
        Z[12, 0] = 255
        c = np.arange(len(Z) + 1, dtype=np.int64) * 3
        src = writeClusters(self.root, "all", Z, c)
        rows = readWindows(src)
        a = writeClusters(self.root, "a", Z[:13], c[:14])
        b = writeClusters(self.root, "b", Z[13:], c[13:] - c[13])
        for path, meta in ((a, rows[:13]), (b, rows[13:])):
            with open(f"{path}.win", "w") as dst:
                dst.writelines(" ".join(map(str, row)) + "\n" for row in meta)
        for root in (False, True):
            out = []
            for n, (paths, threads) in enumerate((([src], 1), ([a, b], 4))):
                pfx = self.root / f"result{root}{n}"
                result = command(
                    "struct",
                    "--clusters",
                    *paths,
                    "--hsm-svd",
                    3,
                    "--threads",
                    threads,
                    "--raw",
                    *(("--hsm-sqrt",) if root else ()),
                    "--out",
                    pfx,
                )
                self.assertIn("physical distance proxy", result.stdout)
                out.append(np.loadtxt(f"{pfx}.hsm.vec"))
                meta = readLog(pfx)
                self.assertEqual(meta["Profile transform"], "sqrt" if root else "linear")
                self.assertEqual(meta["Projection supported"], "no")
                self.assertGreater(float(meta["Gower scale"]), 0)
                self.assertFalse((self.root / f"result{root}{n}.hsm.json").exists())
                self.assertFalse(list(self.root.glob(".hapla-*")))
            np.testing.assert_allclose(*out, rtol=1e-8, atol=1e-8)
        result = command("struct", "--clusters", src, "--hsm-svd", 2, "--pca", 2, success=False)
        self.assertIn("separate analysis", result.stderr)
        for opt in (("--hsm-gap", 50), ("--hsm-sqrt",)):
            result = command("struct", "--clusters", src, "--pca", 2, *opt, success=False)
            self.assertIn("require --hsm", result.stderr)

    def test_all_sharing_outputs_are_identical_across_threads(self):
        rng = np.random.default_rng(734)
        N, W = 257, 97
        Z = rng.integers(0, 4, (W, 2 * N), dtype=np.uint8)
        Z[rng.random(Z.shape) < 0.02] = 255
        src = writeClusters(self.root, "input", Z, 4 * np.arange(W + 1, dtype=np.int64))
        rows = readWindows(src)
        with Path(f"{src}.win").open("w") as dst:
            for i, row in enumerate(rows):
                dst.write(" ".join(map(str, (1 if i < W // 2 else 2, *row[1:]))) + "\n")
        for root in (False, True):
            saved = None
            for nt in (1, 2, 4, 8):
                out = self.root / f"fit{root}{nt}"
                command(
                    "struct",
                    "--clusters",
                    src,
                    "--hsm",
                    "--hsm-svd",
                    3,
                    "--hsm-groups",
                    3,
                    "--power",
                    2,
                    "--raw",
                    "--threads",
                    nt,
                    *(("--hsm-sqrt",) if root else ()),
                    "--out",
                    out,
                )
                info = readLog(out)
                self.assertEqual(int(info["Chromosomes"]), 2)
                self.assertEqual(int(info["Index threads"]), min(nt, 2))
                exact = [Path(f"{out}{s}").read_bytes() for s in (".hsm.cov", ".hsm.grm.bin")]
                vec = np.loadtxt(f"{out}.hsm.vec")
                val = np.loadtxt(f"{out}.hsm.val")
                grp = np.loadtxt(f"{out}.hsm.grp", dtype=str)
                if saved is None:
                    saved = exact, vec, val, grp
                else:
                    self.assertEqual(exact, saved[0])
                    np.testing.assert_allclose(vec, saved[1], rtol=1e-8, atol=1e-8)
                    np.testing.assert_allclose(val, saved[2], rtol=1e-8, atol=1e-10)
                    np.testing.assert_array_equal(grp[:, :3], saved[3][:, :3])
                    np.testing.assert_allclose(
                        grp[:, 3].astype(float), saved[3][:, 3].astype(float), rtol=1e-7, atol=1e-8
                    )

    def test_cli_kernel_components_ids_and_optional_outputs(self):
        rng = np.random.default_rng(291)
        Z = rng.integers(0, 3, (29, 20), dtype=np.uint8)
        src = writeClusters(self.root, "input", Z, np.arange(30, dtype=np.int64) * 3)
        kernels, coverage = [], []
        for opt in ((), ("--hsm-sqrt",)):
            pfx = self.root / "kernel"
            args = ("struct", "--clusters", src, "--out", pfx, *opt)
            (self.root / "kernel.hsm.json").write_text("previous\n")
            command(*args, "--hsm", "--hsm-svd", 9, "--threads", 4, "--duplicate-fid", "--raw")
            self.assertFalse((self.root / "kernel.hsm.json").exists())
            vals = np.loadtxt(f"{pfx}.hsm.val")
            V = np.loadtxt(f"{pfx}.hsm.vec")
            packed = np.fromfile(f"{pfx}.hsm.grm.bin", "<f4")
            kernels.append(packed)
            coverage.append(np.loadtxt(f"{pfx}.hsm.cov", usecols=(1, 2)))
            meta = readLog(pfx)
            G = np.zeros((10, 10))
            G[np.tril_indices(10)] = packed
            G += np.tril(G, -1).T
            np.testing.assert_allclose(G, (V * vals) @ V.T, rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(V.T @ V, np.eye(9), atol=1e-8)
            np.testing.assert_allclose(G @ V, V * vals, rtol=1e-5, atol=1e-6)
            self.assertGreater(np.linalg.eigvalsh(G)[0], -1e-6)
            self.assertAlmostEqual(np.trace(G), 9, places=5)
            self.assertEqual(meta["Matrix exported"], "yes")
            self.assertEqual(meta["SNP counts available"], "no")
            self.assertEqual(meta["Component scaling"], "unit norm eigenvectors")
            self.assertEqual(meta["Profile transform"], "sqrt" if opt else "linear")
            ids = np.loadtxt(f"{pfx}.hsm.grm.id", dtype=str)
            np.testing.assert_array_equal(ids[:, 0], ids[:, 1])
            np.testing.assert_array_equal(ids[:, 1], np.loadtxt(f"{src}.ids", dtype=str))
            self.assertFalse((self.root / "kernel.hsm.grm.N.bin").exists())
            command(*args, "--hsm", "--power", 1, "--hsm-matches", 2**50)
            np.testing.assert_array_equal(packed, np.fromfile(f"{pfx}.hsm.grm.bin", "<f4"))
            single = readLog(pfx)
            self.assertEqual(
                2 * int(single["Cache bytes"].replace(",", "")),
                int(meta["Cache bytes"].replace(",", "")),
            )
            self.assertNotIn("Component scaling", single)
            self.assertFalse((self.root / "kernel.hsm.vec").exists())
            ids = np.loadtxt(f"{pfx}.hsm.grm.id", dtype=str)
            np.testing.assert_array_equal(ids[:, 0], "0")
            command(*args, "--hsm-svd", 9, "--raw")
            np.testing.assert_allclose(vals, np.loadtxt(f"{pfx}.hsm.val"), rtol=1e-8, atol=1e-12)
            self.assertFalse((self.root / "kernel.hsm.grm.bin").exists())
            self.assertFalse((self.root / "kernel.hsm.grm.id").exists())
        self.assertGreater(np.linalg.norm(kernels[0] - kernels[1]), 1e-4)
        np.testing.assert_array_equal(*coverage)
        for opt in (("--hsm",), ("--pca", 2)):
            result = command(*args, *opt, "--grm-no-center", success=False)
            self.assertIn("--grm-no-center requires --grm", result.stderr)
        for k in (0, 10):
            command(*args, "--hsm-svd", k, success=False)
        self.assertFalse(list(self.root.glob(".hapla-*")))

    def test_constant_data_has_no_sharing_signal(self):
        Z = np.zeros((3, 8), np.uint8)
        src = writeClusters(self.root, "constant", Z, np.arange(4, dtype=np.int64))
        result = command("struct", "--clusters", src, "--hsm-svd", 2, success=False)
        self.assertIn("No usable haplotype sharing", result.stderr)
        Z = np.tile([0, 1, 1, 0, 0, 1, 1, 0], (3, 1)).astype(np.uint8)
        src = writeClusters(self.root, "identical", Z, np.arange(4, dtype=np.int64) * 2)
        result = command("struct", "--clusters", src, "--hsm-svd", 2, success=False)
        self.assertIn("No usable haplotype sharing", result.stderr)
        Z[1, :2] = Z[1, :2][::-1]
        self.assertTrue(cy.variable(Z))

    def test_incomplete_matches_fail_before_painting(self):
        x = np.arange(2, dtype=float)
        (self.root / "matches").write_bytes(bytes(15))
        with self.assertRaisesRegex(OSError, "Incomplete sharing matches"):
            sharing.paint(self.root, [1, 0, 0, 0], x, x - 0.5, x + 0.5)

    def test_blocked_painting_with_empty_samples_and_zero_length_cells(self):
        rng = np.random.default_rng(21)
        Z = rng.integers(0, 3, (8, 278), dtype=np.uint8)
        Z[:, :250] = 255
        cut, info = np.zeros(8, np.uint8), np.ones(8, np.uint8)
        cut[0] = 1
        rank = rng.permutation(278).astype(np.int64)
        x = np.arange(8, dtype=float)
        left, right = x - 0.5, x + 0.5
        left[3] = right[3] = x[3]
        for bins in (1, 3):
            path = self.root / f"blocks{bins}"
            path.mkdir()
            count, _, _ = cy.matches(Z, cut, info, rank, 3, bytes(path / "matches"), bins)
            rec = np.concatenate(
                [np.fromfile(p, np.uint32).reshape(-1, 4) for p in sorted(path.glob("matches*"))]
            )
            C, exposure = exactSharing(rec, 278, x, left, right)
            data, cov = sharing.paint(path, count, x, left, right, bins)
            np.testing.assert_allclose(cov, exposure, atol=1e-13)
            rows, col, val = data
            actual = np.zeros_like(C)
            for i in range(len(C)):
                actual[i, col[rows[i] : rows[i + 1]]] = val[rows[i] : rows[i + 1]]
            np.testing.assert_allclose(actual, C, atol=1e-13)

    def test_chromosome_and_constant_boundaries(self):
        Z = np.tile([0, 1, 0, 1, 0, 1], (7, 1)).astype(np.uint8)
        Z[3] = 0
        info = np.ones(7, np.uint8)
        info[3] = 0
        cut = np.zeros(7, np.uint8)
        cut[[0, 6]] = 1
        path = self.root / "breaks"
        cy.matches(Z, cut, info, np.arange(6, dtype=np.int64), 6, bytes(path))
        rec = np.fromfile(path, np.uint32).reshape(-1, 4)
        self.assertEqual(set(map(tuple, rec[:, 2:])), {(0, 3), (4, 6), (6, 7)})
        a = writeClusters(self.root, "chr1", Z[:3], np.arange(4) * 2)
        b = writeClusters(self.root, "chr2", Z[4:], np.arange(4) * 2)
        with open(f"{b}.win", "w") as dst:
            dst.writelines("2 " + " ".join(map(str, r[1:])) + "\n" for r in readWindows(a))
        data = [(Z[:3], np.arange(4) * 2, None), (Z[4:], np.arange(4) * 2, None)]
        parts = sharing.chromosomes([a, b], data, np.full(6, 2, np.uint8))
        self.assertEqual([part[0] for part in parts], ["1", "2"])

    def test_single_window_high_category_and_large_cap_matches(self):
        rng = np.random.default_rng(603)
        Z = rng.integers(0, 255, (1, 40), dtype=np.uint8)
        Z[0, :6] = 254
        Z[0, 6:8] = 255
        cut, info = np.ones(1, np.uint8), np.ones(1, np.uint8)
        rank = rng.permutation(40).astype(np.int64)
        for cap in (1, 3, 2**40):
            path = self.root / f"single_{cap}"
            count, total, _ = cy.matches(Z, cut, info, rank, cap, bytes(path))
            actual = np.fromfile(path, np.uint32).reshape(-1, 4)
            expected = exactMatches(Z, cut, info, rank, cap)
            self.assertEqual(sorted(map(tuple, actual)), sorted(map(tuple, expected)))
            self.assertEqual(total, len(expected))
            np.testing.assert_array_equal(count, np.bincount(expected[:, 0], minlength=40))

    def test_single_snp_boundary_windows_retain_positive_cell_weight(self):
        # Adjacent 1-SNP windows (start == end) at chromosome edges must have positive cell width
        rows = [("1", 100, 100), ("1", 101, 101), ("1", 200, 200)]
        x, left, right, _ = sharing.geometry(rows, np.ones(len(rows), bool), 1000)
        self.assertTrue(np.all(right > left))
        self.assertTrue(np.all((x > left) & (x < right)))
        x_lo, left_lo, right_lo, _ = sharing.geometry(
            [("1", 1, 1), ("1", 2, 2)], np.ones(2, bool), 1000
        )
        self.assertTrue(np.all(right_lo > left_lo))
        self.assertTrue(np.all((x_lo > left_lo) & (x_lo < right_lo)))

        # variable() validates haplotype width and info mask dimensions safely
        self.assertFalse(cy.variable(np.empty((0, 4), np.uint8), np.empty(0, np.uint8)))
        with self.assertRaises(ValueError):
            cy.variable(np.zeros((2, 3), np.uint8))
        with self.assertRaises(ValueError):
            cy.variable(np.zeros((2, 4), np.uint8), np.empty(0, np.uint8))

    def test_compact_and_combine_reuse_dense_and_sparse_buffers(self):
        M, N = 16, 32
        ptr = np.arange(2 * M + 1, dtype=np.int64) * 256
        seg = np.zeros((ptr[-1], 3), np.uint32)
        seg[:, 0] = (np.arange(len(seg)) % N) * 2
        val = np.full(len(seg), 0.25)
        rows = np.empty(M + 1, np.int64)
        col = np.empty(M * N, np.uint32)
        out = np.empty(M * N)
        dst, idx, data = np.empty_like(rows), np.empty_like(col), np.empty_like(out)
        block = rows, col, out

        for size in (N, 65537):
            sums = np.zeros(size)
            seen = np.full(size, -1, np.int64)
            hit = np.empty(size, np.int64)
            work = sharing.scratch(size, M, 2)
            for nt in (1, 2):
                # Limit the first run to one worker through the workspace
                buf = [work[0][:nt], work[1][:nt], *work[2:]]
                used = cy.compact(seg, ptr, val, rows, col, out, sums, seen, hit, 0, buf, 2)
                self.assertEqual(used, M * N)
                np.testing.assert_array_equal(rows, np.arange(M + 1) * N)
                np.testing.assert_array_equal(col, np.tile(np.arange(N), M))
                np.testing.assert_array_equal(out, 4.0)
                sums.fill(0)
                hit32 = np.empty(size, np.uint32)
                used = cy.combine(
                    [block, block],
                    np.full(size, 2.0),
                    0,
                    dst,
                    idx,
                    data,
                    sums,
                    hit32,
                    False,
                    buf,
                    2,
                )
                self.assertEqual(used, M * N)
                np.testing.assert_array_equal(dst, rows)
                np.testing.assert_array_equal(idx, col)
                np.testing.assert_array_equal(data, out)
                if nt == 1:
                    self.assertEqual(len(buf[2]), 0)
                seen.fill(-1)

    def test_openmp_gram_block_is_bit_identical_across_threads_and_odd_sizes(self):
        rng = np.random.default_rng(919)
        for M, P, N in ((1, 1, 1), (7, 13, 37), (67, 101, 533)):
            A = rng.standard_normal((M, N))
            B = rng.standard_normal((P, N))
            ref = ((A @ B.T) * 0.75).astype(np.float32)
            out1 = np.full((M, P + 5), -99.0, dtype=np.float32)
            out4 = np.full((M, P + 5), -99.0, dtype=np.float32)
            cy.gramBlock(A, B, out1, 0.75, 3, -1, 1)
            cy.gramBlock(A, B, out4, 0.75, 3, -1, 4)
            np.testing.assert_array_equal(out1, out4)
            np.testing.assert_allclose(out1[:, 3 : 3 + P], ref, rtol=1e-6, atol=1e-6)
            # Lower-triangle diagonal mode leaves upper triangle untouched
            d1 = np.full((M, M), -7.0, dtype=np.float32)
            d4 = np.full((M, M), -7.0, dtype=np.float32)
            cy.gramBlock(A, A, d1, 0.5, 0, 0, 1)
            cy.gramBlock(A, A, d4, 0.5, 0, 0, 4)
            np.testing.assert_array_equal(d1, d4)
            tri = np.tril_indices(M)
            np.testing.assert_allclose(
                d1[tri], (((A @ A.T) * 0.5).astype(np.float32))[tri], rtol=1e-6, atol=1e-6
            )
            np.testing.assert_array_equal(d1[np.triu_indices(M, 1)], -7.0)

    def test_compact_drops_nan_consistently_and_obeys_threads(self):
        M, N_s = 12, 8
        per = 400
        seg = np.empty((M * per, 3), dtype=np.uint32)
        val = np.ones(M * per, dtype=np.float64)
        ptr = np.zeros(2 * M + 1, dtype=np.int64)
        for i in range(M):
            b = i * per
            ptr[2 * i] = b
            ptr[2 * i + 1] = b + per
            ptr[2 * i + 2] = b + per
            seg[b : b + per, 0] = np.arange(per, dtype=np.uint32) % (2 * N_s)
            val[b] = np.nan
            val[b + 1] = -1.0
        for nt in (1, 2):
            rows = np.empty(M + 1, dtype=np.int64)
            col = np.empty(M * per, dtype=np.uint32)
            out = np.empty(M * per, dtype=np.float64)
            sums = np.zeros(N_s, dtype=np.float64)
            seen = np.full(N_s, -1, dtype=np.int64)
            hit = np.empty(N_s, dtype=np.int64)
            used = cy.compact(seg, ptr, val, rows, col, out, sums, seen, hit, 0, None, nt)
            self.assertGreater(used, 0)
            self.assertTrue(np.all(np.isfinite(out[:used])))
            self.assertTrue(np.all(out[:used] > 0.0))

    def test_empty_ptr_validation(self):
        e64 = np.zeros(0, dtype=np.int64)
        e32 = np.zeros(0, dtype=np.uint32)
        ef = np.zeros(0, dtype=np.float64)
        ei = np.zeros(0, dtype=np.int32)
        e2 = np.zeros((0, 2), dtype=np.float64)
        for call in (
            lambda: cy.transpose(e64, e32, ef, e64, e32, ef),
            lambda: cy.product(e64, e32, ef, e2, e2),
            lambda: cy.moments(e64, e32, ef),
            lambda: cy.rowDots(e64, e32, ef, ef),
            lambda: cy.centroids(e64, e32, ef, ei, ef, ef, e2),
            lambda: cy.rows(
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(1),
                -1,
                np.zeros(2),
                np.zeros((1, 2)),
            ),
            lambda: cy.rows(
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(2),
                0,
                np.zeros(2),
                np.zeros((1, 2)),
            ),
            lambda: cy.sparseGramBlock(
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(2),
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(1),
                np.zeros(1),
                0.0,
                1.0,
                0,
                1,
                np.zeros(1, np.float32),
            ),
            lambda: cy.sparseGramBlock(
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(1),
                np.array([0, 1], np.int64),
                np.array([0], np.uint32),
                np.ones(2),
                np.zeros(1),
                0.0,
                1.0,
                0,
                1,
                np.zeros(1, np.float32),
            ),
        ):
            with self.assertRaises(ValueError):
                call()

        # centroids must accept an empty gmap when K == 0 and reject it when K > 0
        cy.centroids(
            np.array([0], np.int64), e32, ef, ei, ef, ef, np.zeros((0, 0), np.float64), gmap=ei
        )
        with self.assertRaises(ValueError):
            cy.centroids(np.array([0], np.int64), e32, ef, ei, np.ones(2), ef, e2, gmap=ei)

        # sharing.grm must handle threads <= 0 safely on both sparse and dense paths
        for N_g, cols_g in (
            (10, np.arange(10, dtype=np.uint32)),
            (4, np.tile([0, 1], 4).astype(np.uint32)),
        ):
            per_g = len(cols_g) // N_g
            ptr_g = np.arange(0, len(cols_g) + 1, per_g, dtype=np.int64)
            val_g = np.linspace(0.2, 0.9, len(cols_g), dtype=np.float64)
            data_g = [(ptr_g, cols_g, val_g)]
            mu_g, ss_g = sharing.moments(data_g)
            p1, p0 = self.root / f"grm_{N_g}_1.bin", self.root / f"grm_{N_g}_0.bin"
            sharing.grm(p1, data_g, mu_g, ss_g, threads=1)
            sharing.grm(p0, data_g, mu_g, ss_g, threads=0)
            self.assertEqual(p0.read_bytes(), p1.read_bytes())
