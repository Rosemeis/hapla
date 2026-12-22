"""Genetic coordinates, variable-distance HMMs, and single-pulse dating."""

__author__ = "Jonas Meisner"

import gzip
import itertools
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from helpers import TemporaryTests, command, readLog, writeClusters
from test_local import transition
from test_sharing import exactMatches, exactSharing

from hapla import local_cy as cy
from hapla import sharing
from hapla.dating import maximize
from hapla.local import refine
from hapla.maps import coordinates, distances, fastMap, physicalDistances, readLines, readMap


### Enumerate paths and latent refreshes with a separate transition at every boundary
def exact(E, q, rates):
    W, K = E.shape
    states = np.array(list(itertools.product(range(K), repeat=W)))
    with np.errstate(divide="ignore"):
        scores = np.log(q[states[:, 0]]) + E[0, states[:, 0]]
        for w in range(1, W):
            T = transition(q, rates[w])
            scores += np.log(T[states[:, w], states[:, w - 1]]) + E[w, states[:, w]]
    ll = np.logaddexp.reduce(scores)
    prob = np.exp(scores - ll)
    G = np.array([[prob[states[:, w] == k].sum() for k in range(K)] for w in range(W)])
    C = G[0].copy()
    for w in range(1, W):
        T = transition(q, rates[w])
        for row, weight in zip(states, prob):
            if weight:
                C[row[w]] += weight * (-np.expm1(-rates[w])) * q[row[w]] / T[row[w], row[w - 1]]
    return G, C, ll, states, scores


### Check map parsing, coverage, and genetic sharing weights
class MapTests(TemporaryTests):
    def test_formats_units_bounds_and_plateaus(self):
        rows = [("chr1", 10, 30), ("chr1", 40, 60), ("chr2", 1, 101)]
        p = self.root / "map"
        p.write_text("#CHROM BP CM\n1 1 0\n1 20 1\n1 40 1\n1 60 3\n2 1 0\n2 101 4\n")
        g = readMap(p)
        np.testing.assert_allclose(coordinates(rows, g)[:, 1], [0.01, 0.02, 0.02])
        np.testing.assert_allclose(distances(rows, [(0, 2), (2, 3)], g), [0, 0.01, 0])
        np.testing.assert_allclose(physicalDistances(rows, [(0, 2), (2, 3)]), [0, 30 * 1e-8, 0])
        with self.assertRaisesRegex(ValueError, "ordered"):
            physicalDistances([("1", 10, 100), ("1", 20, 30)], [(0, 2)])
        with self.assertRaisesRegex(ValueError, "coverage"):
            coordinates([("1", 1, 61)], g)
        with self.assertRaisesRegex(ValueError, "absent"):
            coordinates([("3", 1, 2)], g)
        for header, body in (
            ("pos chr cM", "1 1 0\n60 1 3"),
            ("# chr pos cm", "1 1 0\n1 60 3"),
            ("# chr pos cm rate", "1 1 0 5\n1 60 3 5"),
            ("# Map columns: chr pos cm", "1 1 0\n1 60 3"),
            ("Chromosome Position(bp) Rate(cM/Mb) Map(cM)", "1 1 5 0\n1 60 5 3"),
        ):
            p = self.root / "map.gz"
            with gzip.open(p, "wt") as f:
                f.write(header + "\n" + body + "\n")
            np.testing.assert_array_equal(readMap(p)["1"], [[1, 0], [60, 3]])
        p = self.root / "invalid"
        for text in (
            "",
            "1 1 0",
            "1 1 0\n1 1 0",
            "1 2 0\n1 1 1",
            "1 1 1\n1 2 0",
            "1 nan 0",
            "1 1 nan",
            "1 1 -1",
            "1 .5 0",
            "1 1.5 0",
            "1 1 0\nwrong",
        ):
            p.write_text(text)
            with self.assertRaises(ValueError):
                readMap(p)

    def test_fast_parser_matches_line_parser_or_defers(self):
        rng = np.random.default_rng(11)
        lines = []
        for i, chrom in enumerate(("chr1", "1", "chr2", "X")):
            bp = np.cumsum(rng.integers(1, 5000, 400)) + (10**7 if i == 1 else 1)
            cm = np.cumsum(rng.random(400) * 0.01) + (50 if i == 1 else 0)
            lines += [f"{chrom}\t{b}\t{c:.10g}" for b, c in zip(bp, cm)]
        for header, gz in (("", False), ("chr pos cm\n", True), ("Chrom BP cM extra\n", False)):
            body = lines if "extra" not in header else [f"{x}\t7" for x in lines]
            p = self.root / ("fast.gz" if gz else "fast")
            op = gzip.open if gz else open
            with op(p, "wt", encoding="utf-8") as dst:
                dst.write(header + "\n".join(body) + "\n")
            with op(p, "rt", encoding="utf-8") as src:
                text = src.read()
            fast, slow = fastMap(text), readLines(p)
            self.assertIsNotNone(fast)
            self.assertEqual(list(fast), list(slow))
            for chrom in slow:
                self.assertEqual(fast[chrom].dtype, slow[chrom].dtype)
                np.testing.assert_allclose(fast[chrom], slow[chrom], rtol=1e-15, atol=0)
        for text in (
            "# chr pos cm\n1 1 0\n1 2 1",
            "pos chr cm\n1 1 0\n2 1 1",
            "1 1 0\n\n1 2 1",
            "1 1 0\n1 1.5 1",
            "chr 1 0\nchr 2 1",
            "1 1 0",
        ):
            self.assertIsNone(fastMap(text))

    def test_genetic_sharing_matches_dense_reference_and_uniform_scaling(self):
        rng = np.random.default_rng(719)
        W, H = 17, 12
        Z = rng.integers(0, 2, (W, H), dtype=np.uint8)
        rows = [("1", 10 + 10 * w, 16 + 10 * w, 6, 2, 2) for w in range(W)]
        ref = writeClusters(self.root, "labels", Z, np.arange(0, 2 * W + 1, 2))
        Path(f"{ref}.win").write_text(
            "#CHROM START END LENGTH SIZE K\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows)
        )
        base = sharing.geometry(rows, np.ones(W, bool), 100)
        uniform = {"1": np.array([[1, 0.001], [1000, 1.0]])}
        geom = sharing.geometry(rows, np.ones(W, bool), 100, uniform)
        for a, b in zip(base[:3], geom[:3]):
            np.testing.assert_allclose(10 * a, b)
        np.testing.assert_array_equal(base[3], geom[3])
        gmap = {"1": np.array([[1, 0], [50, 0.3], [110, 0.3], [200, 2.0]])}
        x, left, right, cut = sharing.geometry(rows, np.ones(W, bool), 100, gmap)
        self.assertTrue(np.any(right == left))
        rec = exactMatches(Z, cut, np.ones(W, np.uint8), np.arange(H), H)
        C, cov = exactSharing(rec, H, x, left, right)
        c = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        ids = np.array([f"s{i}" for i in range(H // 2)])
        cache, actual, info = sharing.build(
            [ref], [(Z, c, None)], np.full(W, 2, np.uint8), ids, self.root, matches=H, gmap=gmap
        )
        np.testing.assert_allclose(actual, cov)
        C /= cov[:, None]
        B = C - C.mean(axis=0)
        np.testing.assert_allclose(sharing.product(cache, np.eye(H // 2)), B, atol=1e-13)
        self.assertEqual(info["distance_unit"], "Morgans")

        # The CLI must use the same map for both the kernel and its eigenvalues
        path = self.root / "map"
        path.write_text("CHR BP CM\n1 1 0\n1 50 .3\n1 110 .3\n1 200 2\n")
        out = self.root / "genetic"
        command("struct", "--clusters", ref, "--hsm", "--hsm-svd", 2, "--map", path, "--out", out)
        target = (H // 2 - 1) * (B @ B.T) / np.sum(B * B)
        actual = np.fromfile(f"{out}.hsm.grm.bin", "<f4")
        np.testing.assert_allclose(actual, target[np.tril_indices(H // 2)], rtol=1e-6, atol=1e-6)
        self.assertEqual(readLog(out)["Distance unit"], "Morgans")
        np.testing.assert_allclose(
            np.loadtxt(f"{out}.hsm.val"), np.linalg.eigvalsh(target)[-2:][::-1], rtol=1e-7
        )

    def test_zero_span_chromosomes_do_not_change_sharing(self):
        rng = np.random.default_rng(720)
        Z = rng.integers(0, 2, (17, 12), dtype=np.uint8)
        c = np.arange(0, 35, 2, dtype=np.int64)
        refs = [writeClusters(self.root, name, Z, c) for name in ("live", "flat")]
        pth = Path(f"{refs[1]}.win")
        pth.write_text(pth.read_text().replace("\n1 ", "\n2 "))
        ids = np.array([f"s{i}" for i in range(6)])
        gmap = {"1": np.array([[1, 0], [17, 1.6]]), "2": np.array([[1, 0], [17, 0]])}
        result = []
        for n in (1, 2):
            tmp = self.root / f"cache{n}"
            tmp.mkdir()
            cache, cov, info = sharing.build(
                refs[:n], [(Z, c, None)] * n, np.full(n * len(Z), 2, np.uint8), ids, tmp, gmap=gmap
            )
            self.assertEqual(info["chromosomes"], 1)
            result.append((sharing.product(cache, np.eye(6)), cov))
        for a, b in zip(*result):
            np.testing.assert_array_equal(a, b)


### Check posteriors, paths, refresh counts, and the direct forward scorer
class GeneticHMM(unittest.TestCase):
    def test_variable_steps_match_enumeration_and_forward_score(self):
        rng = np.random.default_rng(619)
        for K in (1, 2, 3):
            for dist in ([0.0, 0.003, 0, 0.04], [0.0, 0, 0, 0], [0.0, 1e-250, 0, 2.0]):
                q = rng.dirichlet(np.ones(K))
                P = rng.dirichlet([1, 1], (4, K)).transpose(0, 2, 1).reshape(-1, K)
                c = np.arange(0, 9, 2, dtype=np.int64)
                z = rng.integers(0, 2, (1, 4), dtype=np.uint8)
                z[0, 2] = 255
                use = np.ones(4, np.uint8)
                E = cy.emissions(z, cy.emissionTable(P.ravel(), c, K), c, use, K, 0, 4)
                target, count, ll, _, _ = exact(E[0], q, 30 * np.array(dist))
                G, C, L = cy.posterior(E, q[None], 30, resets=True, dist=dist)
                np.testing.assert_allclose(G[0], target, atol=2e-12)
                np.testing.assert_allclose(C[0], count, atol=2e-12)
                np.testing.assert_allclose(L, ll, atol=2e-12)
                D, prob, score = cy.posteriorDecode(E, q[None], 30, confidence=True, dist=dist)
                np.testing.assert_array_equal(D, G.argmax(axis=2))
                np.testing.assert_allclose(prob, G.max(axis=2), atol=2e-12)
                np.testing.assert_allclose(score, L)
                direct = cy.mapScore(z, P.ravel(), c, use, q[None], dist, 30)
                np.testing.assert_allclose(direct, L, atol=2e-12)

    def test_zero_distance_underflow_falls_back_to_log_recursion(self):
        E = np.array([[0.0, -250], [0, -250], [0, -250], [-1000, 0], [-1000, 0]])
        q, dist = np.array([[0.5, 0.5]]), np.zeros(5)
        G, C, L = cy.posterior(E[None], q, 30, resets=True, dist=dist)
        target, counts, ll, _, _ = exact(E, q[0], dist)
        np.testing.assert_allclose(G[0], target, atol=1e-12)
        np.testing.assert_allclose(C[0], counts, atol=1e-12)
        np.testing.assert_allclose(L, ll, atol=1e-12)
        np.testing.assert_allclose(cy.posterior(E[None], q, 30, score=True, dist=dist)[2], L)
        with self.assertRaisesRegex(ValueError, "supported"):
            cy.posterior(np.array([[[0.0, -np.inf], [-np.inf, 0]]]), q, 30, dist=[0, 0])
        for d in ([0, -1], [0, np.nan], [0], [0, np.inf]):
            with self.assertRaises(ValueError):
                cy.posterior(E[None, :2], q, 30, dist=d)

    def test_uniform_distance_equivalence_and_map_refinement(self):
        rng = np.random.default_rng(519)
        H, W, K = 8, 19, 3
        Q = rng.dirichlet(np.ones(K), H // 2)
        Z = rng.integers(0, 2, (W, H), dtype=np.uint8)
        Z[3:6, 0] = 255
        c = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        P = rng.dirichlet([1, 1], (W, K)).transpose(0, 2, 1).ravel()
        use = np.ones(W, np.uint8)
        E = cy.emissions(Z.T.copy(), cy.emissionTable(P, c, K), c, use, K, 0, W)
        q, d = np.repeat(Q, 2, axis=0), np.full(W, 0.001)
        for actual, expected in zip(
            cy.posterior(E, q, 30, resets=True, dist=d), cy.posterior(E, q, 0.03, resets=True)
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        d[3:6] = 0
        data = [(Z, c, use, [(0, W)], 4)]
        for reg in (False, True):
            args = Namespace(regularized=reg, p_prior=10, q_prior=10, iter=5, tole=0)
            _, _, info = refine(data, [P], Q, [30.0], args, [d])
            self.assertTrue(np.all(np.diff([v["objective"] for v in info["history"]]) >= -1e-9))
        for a, b in ((0, W), (5, W)):
            E = cy.emissions(Z.T.copy(), cy.emissionTable(P, c, K), c, use, K, a, b)
            for t in (10, 30):
                direct = cy.mapScore(
                    Z[a:b].T.copy(),
                    P[c[a] * K : c[b] * K],
                    c[a : b + 1] - c[a],
                    use[a:b],
                    q,
                    d[a:b],
                    t,
                )
                np.testing.assert_allclose(
                    direct, cy.posterior(E, q, t, dist=d[a:b], score=True)[2], atol=1e-12
                )

    def test_date_bounds_and_nonidentifiability(self):
        # Include a peak exactly on the grid, one between points and one near a bound
        times = np.array([np.sqrt(500), 27, 1.01])

        def score(xs):
            ll = -((xs[:, None] - np.log(times)) ** 2)
            return np.column_stack((ll, -xs, xs, np.ones_like(xs)))

        res = maximize(score, 1, 500)
        for (t, ll, status), target in zip(res[:3], times):
            self.assertAlmostEqual(t, target, delta=0.01)
            self.assertAlmostEqual(ll, -(np.log(t / target) ** 2))
            self.assertEqual(status, "converged")
        self.assertEqual(res[3], (1, 0, "lower_bound"))
        self.assertEqual(res[4], (500, np.log(500), "upper_bound"))
        self.assertEqual(res[5], (None, 1, "flat"))
        with self.assertRaisesRegex(ValueError, "not finite"):
            maximize(lambda xs: np.full((len(xs), 1), np.nan), 1, 500)

    def test_map_score_batch_and_paired_region_equivalence(self):
        rng = np.random.default_rng(202612)
        for K in (2, 5, 8, 9):
            W, N = 80, 10
            c = np.arange(0, 4 * W + 1, 4, dtype=np.int64)
            P = np.vstack([rng.dirichlet(np.ones(4), K).T for _ in range(W)]).ravel()
            Q = rng.dirichlet(np.ones(K), N // 2)
            q = np.repeat(Q, 2, axis=0)
            Z = rng.integers(0, 4, (N, W), dtype=np.uint8)
            Z[0, 17] = 255
            use = np.ones(W, np.uint8)
            use[23] = 0
            d = np.r_[0.0, rng.uniform(1e-4, 2e-3, W - 1)]
            # mapScoreBatch across B=1, 2, 3, 4, 8, 17 matches single-time mapScore
            for ts in ([15.0], [5.0, 25.0], [5.0, 15.0, 40.0], np.geomspace(1.0, 500.0, 17)):
                got = cy.mapScoreBatch(Z, P, c, use, Q, d, ts)
                ref = np.array([cy.mapScore(Z, P, c, use, q, d, float(t)).sum() for t in ts])
                np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-10)
            # Partial date grids keep the same score order as complete blocks
            ts = np.geomspace(1.0, 500.0, 13)
            args = Z, P, c, use, Q, d
            blocks = [cy.mapScoreBatch(*args, t) for t in (ts[:8], ts[8:12], ts[12:])]
            np.testing.assert_array_equal(cy.mapScoreBatch(*args, ts), np.concatenate(blocks))
            # Isolated flat map steps agree with the log-space recursion
            flat = d.copy()
            flat[1::3] = 0
            ts = np.geomspace(1.0, 500.0, 17)
            ref = cy.mapScoreBatch(Z, P, c, use, Q, flat, ts, safe_p_flag=0)
            got = cy.mapScoreBatch(Z, P, c, use, Q, flat, ts)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-10)
            direct = cy.mapScore(Z, P, c, use, q, flat, ts[0])
            self.assertAlmostEqual(direct.sum(), ref[0], places=9)
            # Paired fast path (scaled!=None, beg>0) matches non-paired fallback (scaled=None)
            table = cy.emissionTable(P, c, K)
            scaled = cy.scaleTable(table, c, Q)
            self.assertIsNotNone(scaled)
            beg, end = 12, W - 5
            for dist_in, rate in ((d[beg:end], np.array([18.0])), (None, np.array([1e-4]))):
                cp1, cq1, ll1 = np.zeros_like(P), np.zeros_like(Q), np.zeros(N)
                cp2, cq2, ll2 = np.zeros_like(P), np.zeros_like(Q), np.zeros(N)
                cy.refineRegion(
                    Z, table, scaled, Q, c, use, beg, end, rate, dist_in, False, cp1, cq1, ll1, {}
                )
                cy.refineRegion(
                    Z, table, None, Q, c, use, beg, end, rate, dist_in, False, cp2, cq2, ll2, {}
                )
                np.testing.assert_allclose(cp1, cp2, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(cq1, cq2, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(ll1, ll2, rtol=1e-12, atol=1e-11)
                lf1, lf2 = np.zeros(N), np.zeros(N)
                cy.refineRegion(
                    Z, table, scaled, Q, c, use, beg, end, rate, dist_in, True, None, None, lf1, {}
                )
                cy.refineRegion(
                    Z, table, None, Q, c, use, beg, end, rate, dist_in, True, None, None, lf2, {}
                )
                np.testing.assert_allclose(lf1, lf2, rtol=1e-12, atol=1e-11)
                D1, P1, ld1 = np.zeros((N, W), np.uint8), np.zeros((N, W)), np.zeros(N)
                D2, P2, ld2 = np.zeros((N, W), np.uint8), np.zeros((N, W)), np.zeros(N)
                cy.decodeRegion(
                    Z, table, scaled, Q, c, use, beg, end, rate, dist_in, D1, P1, ld1, {}
                )
                cy.decodeRegion(Z, table, None, Q, c, use, beg, end, rate, dist_in, D2, P2, ld2, {})
                np.testing.assert_array_equal(D1[:, beg:end], D2[:, beg:end])
                np.testing.assert_allclose(P1[:, beg:end], P2[:, beg:end], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(ld1, ld2, rtol=1e-12, atol=1e-11)

    def test_direct_score_handles_empty_frequencies_and_zero_priors(self):
        q = np.array([[1.0, 0.0], [0.5, 0.5]])
        Z = np.full((2, 3), 255, np.uint8)
        score = cy.mapScore(
            Z, np.empty(0), np.zeros(4, np.int64), np.ones(3, np.uint8), q, [0, 0, 0.1], 30
        )
        np.testing.assert_allclose(score, 0, atol=1e-14)
        with self.assertRaisesRegex(ValueError, "requires genetic distances"):
            cy.mapScore(Z, np.empty(0), np.zeros(4, np.int64), np.ones(3, np.uint8), q, None, 30)
        with self.assertRaisesRegex(ValueError, "window dimensions"):
            cy.mapScore(
                Z[:, :0].copy(),
                np.empty(0),
                np.zeros(1, np.int64),
                np.empty(0, np.uint8),
                q,
                [],
                30,
            )

    def test_direct_score_log_fallback_and_batch_equivalence(self):
        E = np.array([[0.0, -250]] * 3 + [[-500.0, 0]] * 2)
        p = np.exp(E)
        P = np.stack((p, 1 - p), axis=1).ravel()
        Z = np.zeros((2, 5), np.uint8)
        c, use, d = np.arange(0, 11, 2, dtype=np.int64), np.ones(5, np.uint8), np.zeros(5)
        q = np.array([[0.5, 0.5], [1.0, 0.0]])
        actual = cy.mapScore(Z, P, c, use, q, d, 30)
        for i in range(2):
            self.assertAlmostEqual(actual[i], exact(E, q[i], d)[2], places=10)
            np.testing.assert_array_equal(
                actual[i : i + 1], cy.mapScore(Z[i : i + 1], P, c, use, q[i : i + 1], d, 30)
            )

    def test_variable_step_kernels(self):
        rng = np.random.default_rng(202611)

        # Verify lazy variable-step FB, compaction, and zero plateaus
        for K in (1, 2, 5, 8, 12):
            W, N = 97, 6
            c = np.arange(0, 3 * W + 1, 3, dtype=np.int64)
            P = np.concatenate([rng.dirichlet(np.ones(3), K).T for _ in range(W)]).ravel()
            Q = rng.dirichlet(np.ones(K), N // 2)
            Q[0] = np.eye(K)[0]
            if K >= 4:
                Q[1, 1::2] = 0
                Q[1] /= Q[1].sum()
            Z = rng.integers(0, 3, (N, W), dtype=np.uint8)
            Z[0, ::13] = 255
            use = np.ones(W, np.uint8)
            use[19] = 0
            table = cy.emissionTable(P, c, K)
            cache = cy.scaleTable(table, c, Q)
            E = cy.emissions(Z, table, c, use, K, 0, W)
            q = np.repeat(Q, 2, axis=0)
            d_pos = np.r_[0.0, rng.uniform(1e-5, 2e-3, W - 1)]
            d_pos[5] = 0.05
            d_zero = d_pos.copy()
            d_zero[10:15] = 0.0
            for d in (d_pos, d_zero):
                for rate in (0.01, 10.0, 100.0):
                    G, C, L = cy.posterior(E, q, rate, resets=True, dist=d)
                    _, _, S = cy.posterior(E, q, rate, score=True, dist=d)
                    D, Pr, Ld = cy.posteriorDecode(E, q, rate, confidence=True, dist=d)
                    np.testing.assert_allclose(S, L, rtol=1e-13, atol=1e-11)
                    np.testing.assert_allclose(Ld, L, rtol=1e-13, atol=1e-11)
                    np.testing.assert_array_equal(D, G.argmax(axis=2))
                    np.testing.assert_allclose(Pr, G.max(axis=2), atol=1e-14)
                    Dr = np.empty((N, W), np.uint8)
                    Pr_r = np.empty((N, W))
                    ll_r = np.zeros(N)
                    cy.decodeRegion(Z, table, cache, Q, c, use, 0, W, rate, d, Dr, Pr_r, ll_r)
                    np.testing.assert_array_equal(Dr, D)
                    np.testing.assert_allclose(Pr_r, Pr, atol=1e-14)
                    np.testing.assert_allclose(ll_r, L, rtol=1e-13, atol=1e-11)

                    # Verify fused refineRegion counts and likelihoods match dense posterior
                    cp = np.zeros_like(P)
                    cq = np.zeros_like(Q)
                    ll_ref = np.zeros(N)
                    cy.refineRegion(
                        Z, table, cache, Q, c, use, 0, W, rate, d, False, cp, cq, ll_ref
                    )
                    cp_ref = np.zeros_like(P).reshape(-1, K)
                    for w in range(W):
                        if use[w]:
                            for h in range(N):
                                if Z[h, w] != 255:
                                    cp_ref[c[w] + Z[h, w]] += G[h, w]
                    np.testing.assert_allclose(cp, cp_ref.ravel(), atol=1e-12)
                    np.testing.assert_allclose(cq, C.reshape(-1, 2, K).sum(axis=1), atol=1e-11)
                    np.testing.assert_allclose(ll_ref, L, rtol=1e-13, atol=1e-11)

        # Verify zero-distance underflow restarts cleanly in log space
        Eu = np.array([[0.0, -250], [0, -250], [0, -250], [-1000, 0], [-1000, 0]])
        qu = np.array([[0.5, 0.5]])
        du = np.zeros(5)
        G, C, L = cy.posterior(Eu[None], qu, 10.0, resets=True, dist=du)
        target, counts, ll, _, _ = exact(Eu, qu[0], du)
        np.testing.assert_allclose(G[0], target, atol=1e-12)
        np.testing.assert_allclose(C[0], counts, atol=1e-12)
        np.testing.assert_allclose(L, [ll], atol=1e-12)
        np.testing.assert_allclose(cy.posterior(Eu[None], qu, 10.0, score=True, dist=du)[2], L)
        Du, Pu, Lu = cy.posteriorDecode(Eu[None], qu, 10.0, confidence=True, dist=du)
        np.testing.assert_array_equal(Du, G.argmax(axis=2))
        np.testing.assert_allclose(Pu, G.max(axis=2), atol=1e-12)
        np.testing.assert_allclose(Lu, L, atol=1e-12)

        # Verify uniform distance scaling matches constant alpha
        E_u = np.log(rng.uniform(0.05, 0.4, (4, 41, 5)))
        q_u = rng.dirichlet(np.ones(5), 4)
        d_u = np.full(41, 0.001)
        for actual, expected in zip(
            cy.posterior(E_u, q_u, 10.0, resets=True, dist=d_u),
            cy.posterior(E_u, q_u, 0.01, resets=True),
        ):
            np.testing.assert_allclose(actual, expected, atol=1e-12)


### Exercise complete map-based analyses and simulated date recovery
class GeneticPipeline(TemporaryTests):
    def test_fixed_model_dating_uses_decoder_budget(self):
        W, K = 9000, 5
        a = np.arange(W) // 400
        Z = np.column_stack((a % K, (a + 2) % K)).astype(np.uint8)
        ref = writeClusters(self.root, "small-buffer", Z, np.arange(W + 1) * K)
        np.savetxt(f"{ref}.P", np.tile(np.eye(K), (W, 1)), fmt="%.10g")
        np.savetxt(f"{ref}.Q", np.full((1, K), 1 / K), fmt="%.10g")
        g = self.root / "map"
        g.write_text(f"CHR BP CM\n1 1 0\n1 {W} {(W - 1) / 100}\n")
        opts = (
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--map",
            g,
            "--dating",
            "--fixed-model",
            "--emission-weight",
            1,
            "--buffer-mb",
            2,
        )
        out = self.root / "fixed"
        command(*opts, "--out", out)
        values = Path(f"{out}.date").read_text().splitlines()
        self.assertEqual(dict(zip(values[0].split(), values[1].split()))["status"], "converged")

    def fixture(self):
        rng = np.random.default_rng(20260929)
        N, W, K, t = 24, 1800, 3, 30
        Q = rng.dirichlet([4] * K, N)
        q = np.repeat(Q, 2, axis=0)
        a = np.zeros(2 * N, int)
        Z = np.empty((W, 2 * N), np.uint8)
        for w in range(W):
            reset = (
                np.ones(2 * N, bool) if w % 600 == 0 else rng.random(2 * N) < -np.expm1(-t * 0.001)
            )
            fresh = (rng.random(2 * N)[:, None] > q.cumsum(axis=1)).sum(axis=1)
            a[reset] = fresh[reset]
            Z[w] = a
            noise = rng.random(2 * N) < 0.03
            Z[w, noise] = rng.integers(0, K, noise.sum())
        Z[rng.random(Z.shape) < 0.015] = 255
        c = np.arange(0, K * W + 1, K, dtype=np.int64)
        ref = writeClusters(self.root, "input", Z, c)
        rows = [(str(1 + w // 600), 1 + w % 600, 1 + w % 600, 0, 1, K) for w in range(W)]
        Path(f"{ref}.win").write_text(
            "#CHROM START END LENGTH SIZE K\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows)
        )
        P = np.tile(0.97 * np.eye(K) + 0.03 / K, (W, 1))
        np.savetxt(f"{ref}.P", P)
        np.savetxt(f"{ref}.Q", Q)
        g = self.root / "map"
        g.write_text("#CHROM BP CM\n" + "".join(f"{j} 1 0\n{j} 600 59.9\n" for j in (1, 2, 3)))
        return ref, g, t

    def test_dating_self_reuse_threads_jackknife_and_map_rescaling(self):
        ref, g, t = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--fixed-model"]
        opts += ["--emission-weight", 1]
        out, again = self.root / "dated", self.root / "again"
        expected = None
        for threads in (1, 2, 4, 8):
            command(
                "local",
                *opts,
                "--map",
                g,
                "--dating",
                "--date-jackknife",
                "--save-posteriors",
                "--threads",
                threads,
                "--buffer-mb",
                256 if threads == 1 else 1,
                "--out",
                out,
            )
            actual = [
                Path(f"{out}{s}").read_bytes()
                for s in (".date", ".P", ".Q", ".ids", ".path", ".prob")
            ]
            if expected is None:
                expected = actual
            self.assertEqual(actual, expected)
        values = Path(f"{out}.date").read_text().splitlines()
        result = dict(zip(values[0].split(), values[1].split()))
        fitted = float(result["generations"])
        self.assertNotIn("Ensemble", readLog(out))
        self.assertEqual(readLog(out)["Decoding"], "posterior")
        self.assertAlmostEqual(fitted, t, delta=3)
        self.assertEqual(result["status"], "converged")
        self.assertTrue(float(result["lower"]) < fitted < float(result["upper"]))
        command(
            "local",
            *opts,
            "--map",
            g,
            "--time",
            fitted,
            "--save-posteriors",
            "--threads",
            4,
            "--buffer-mb",
            1,
            "--out",
            again,
        )
        np.testing.assert_array_equal(np.loadtxt(f"{out}.path"), np.loadtxt(f"{again}.path"))
        np.testing.assert_allclose(
            np.loadtxt(f"{out}.prob"), np.loadtxt(f"{again}.prob"), atol=1e-8
        )
        g.write_text(g.read_text().replace("59.9", "119.8"))
        command(
            "local",
            *opts,
            "--map",
            g,
            "--dating",
            "--date-min",
            0.5,
            "--date-max",
            250,
            "--threads",
            4,
            "--out",
            again,
        )
        self.assertAlmostEqual(float(readLog(again)["Generations"]) * 2, fitted, delta=0.02)
        np.testing.assert_allclose(np.loadtxt(f"{out}.Q"), np.loadtxt(f"{ref}.Q"), atol=1e-9)

    def test_map_option_validation(self):
        ref, g, _ = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q"]
        for flags in (
            ["--map", g, "--time", 0],
            ["--map", g, "--time", 20, "--alpha", 0.1],
            ["--map", g, "--alpha", 0.1],
            ["--time", 20, "--alpha", 0.1],
            ["--alpha-ensemble"],
            ["--alpha-min", 3],
            ["--alpha-max", 9],
            ["--alpha-num", 5],
            ["--time-min", 1],
            ["--time-max", 10],
            ["--time-num", 5],
            ["--map", g, "--dating", "--time", 20],
            ["--map", g, "--dating", "--medians", "--fixed-model"],
            ["--map", g, "--medians", "--fixed-model"],
            ["--medians", "--fixed-model"],
            ["--time", 20, "--date-min", 2],
            ["--alpha", 0.1, "--date-max", 100],
            ["--map", g, "--dating", "--date-min", 501],
        ):
            res = command("local", *opts, *flags, "--out", self.root / "bad", success=False)
            self.assertIn("error:", res.stderr)

    def test_distance_scaled_and_constant_alpha_modes(self):
        ref, g, _ = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--fixed-model"]
        opts += ["--emission-weight", 1]
        Z = np.frombuffer(Path(f"{ref}.bca").read_bytes()[8:], np.uint8).reshape(1800, 48)
        P = np.loadtxt(f"{ref}.P")
        Q = np.loadtxt(f"{ref}.Q")
        c = np.arange(0, 5401, 3, dtype=np.int64)
        use = np.ones(1800, np.uint8)
        regions = [(0, 600), (600, 1200), (1200, 1800)]
        rows = [(str(1 + w // 600), 1 + w % 600, 1 + w % 600) for w in range(1800)]
        table = cy.emissionTable(P.ravel(), c, 3)
        q = np.repeat(Q, 2, axis=0)
        d_gen = distances(rows, regions, readMap(g))
        d_phys = physicalDistances(rows, regions)

        # Genetic map with fixed --time runs distance-scaled posterior decoding
        out_map = self.root / "map-time"
        command("local", *opts, "--map", g, "--time", 25, "--save-posteriors", "--out", out_map)
        log_map = readLog(out_map)
        self.assertEqual(log_map["Distance unit"], "Morgans")
        self.assertEqual(float(log_map["Generations"]), 25.0)
        self.assertNotIn("Ensemble", log_map)
        self.assertIn("Log-like", log_map)
        exp_p, exp_pr = [], []
        for beg, end in regions:
            E = cy.emissions(Z.T.copy(), table, c, use, 3, beg, end)
            G, _, _ = cy.posterior(E, q, [25.0], dist=d_gen[beg:end])
            exp_p.append(G.argmax(axis=2))
            exp_pr.append(G.max(axis=2))
        np.testing.assert_array_equal(np.loadtxt(f"{out_map}.path"), np.hstack(exp_p))
        np.testing.assert_allclose(np.loadtxt(f"{out_map}.prob"), np.hstack(exp_pr), atol=5e-9)

        # Fixed --time without --map uses 1 cM/Mb physical midpoint distances
        out_t = self.root / "phys-time"
        command("local", *opts, "--time", 25, "--save-posteriors", "--out", out_t)
        log_t = readLog(out_t)
        self.assertEqual(log_t["Distance unit"], "Morgans (1 cM/Mb)")
        self.assertEqual(float(log_t["Generations"]), 25.0)
        self.assertNotIn("Ensemble", log_t)
        exp_p, exp_pr = [], []
        for beg, end in regions:
            E = cy.emissions(Z.T.copy(), table, c, use, 3, beg, end)
            G, _, _ = cy.posterior(E, q, [25.0], dist=d_phys[beg:end])
            exp_p.append(G.argmax(axis=2))
            exp_pr.append(G.max(axis=2))
        np.testing.assert_array_equal(np.loadtxt(f"{out_t}.path"), np.hstack(exp_p))
        np.testing.assert_allclose(np.loadtxt(f"{out_t}.prob"), np.hstack(exp_pr), atol=5e-9)

        # Constant --alpha uses single per-window rate without distance scaling
        out_a = self.root / "alpha-const"
        command("local", *opts, "--alpha", 0.01, "--save-posteriors", "--out", out_a)
        log_a = readLog(out_a)
        self.assertEqual(float(log_a["Alpha"]), 0.01)
        self.assertNotIn("Distance unit", log_a)
        exp_p = [
            cy.posterior(cy.emissions(Z.T.copy(), table, c, use, 3, beg, end), q, 0.01)[0].argmax(
                axis=2
            )
            for beg, end in regions
        ]
        np.testing.assert_array_equal(np.loadtxt(f"{out_a}.path"), np.hstack(exp_p))

    def test_target_selection_fixed_time_refinement_and_stale_dates(self):
        ref, g, _ = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--map", g]
        ids, out = self.root / "targets", self.root / "target-fit"
        ids.write_text("s0\ns3\ns2\ns7\n")
        command("local", *opts, "--dating", "--date-samples", ids, "--out", out)
        self.assertEqual(np.loadtxt(f"{out}.path").shape[0], 48)
        row = Path(f"{out}.date").read_text().splitlines()
        self.assertEqual(dict(zip(row[0].split(), row[1].split()))["samples"], "4")
        before = Path(f"{out}.path").read_bytes()
        for text in ("unknown\n", "s0\ns0\n", "s0 s3\n", ""):
            ids.write_text(text)
            res = command(
                "local", *opts, "--dating", "--date-samples", ids, "--out", out, success=False
            )
            self.assertIn("error:", res.stderr)
            self.assertEqual(before, Path(f"{out}.path").read_bytes())
        for flag in ([], ["--regularized"]):
            command("local", *opts, "--time", 30, "--iter", 2, *flag, "--out", out)
            self.assertFalse(Path(f"{out}.date").exists())
            self.assertEqual(readLog(out)["Iterations"], "2")

        # A flat likelihood must preserve the previous result set
        before = Path(f"{out}.path").read_bytes()
        g.write_text(g.read_text().replace("59.9", "0"))
        res = command("local", *opts, "--dating", "--out", out, success=False)
        self.assertIn("not identifiable", res.stderr)
        self.assertEqual(before, Path(f"{out}.path").read_bytes())

    def test_zero_distance_coldspot_backward_overflow(self):
        # 80-window chain with a 39-window zero-cM coldspot where state 1 is zeroed at w=0
        W, K = 80, 2
        P = np.zeros((W, 2, K), dtype=np.float64)
        P[0] = [[1.0, 0.0], [0.0, 1.0]]
        P[1:40] = [[1e-10, 1.0], [1.0 - 1e-10, 0.0]]
        P[40:] = [[0.7, 0.3], [0.3, 0.7]]
        Z = np.zeros((2, W), dtype=np.uint8)
        c = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        use = np.ones(W, dtype=np.uint8)
        Q = np.array([[0.5, 0.5]])
        q = np.repeat(Q, 2, axis=0)
        dist = np.full(W, 0.002, dtype=np.float64)
        dist[0] = 0.0
        dist[1:40] = 0.0
        table = cy.emissionTable(P.ravel(), c, K)
        cache = cy.scaleTable(table, c, Q)
        E = cy.emissions(Z, table, c, use, K, 0, W)

        # Reference log-space forward/backward for any variable step distance
        def log_fb_ref(E_h, q_h, rate):
            lq = np.log(q_h)
            F = np.empty((W, K))
            F[0] = lq + E_h[0]
            sh = np.empty(W)
            sh[0] = np.logaddexp.reduce(F[0])
            F[0] -= sh[0]
            for w in range(1, W):
                aw = rate * dist[w]
                ls = np.log(-np.expm1(-aw)) if aw > 0 else -np.inf
                for k in range(K):
                    F[w, k] = E_h[w, k] + np.logaddexp(-aw + F[w - 1, k], ls + lq[k])
                sh[w] = np.logaddexp.reduce(F[w])
                F[w] -= sh[w]
            beta = np.zeros(K)
            G = np.empty((W, K))
            C = np.zeros(K)
            for w in range(W - 1, -1, -1):
                v = F[w] + beta
                nrm = np.logaddexp.reduce(v)
                G[w] = np.exp(v - nrm)
                if w == 0:
                    C += G[0]
                else:
                    aw = rate * dist[w]
                    ls = np.log(-np.expm1(-aw)) if aw > 0 else -np.inf
                    C += np.exp(ls + lq + E_h[w] + beta - (nrm + sh[w]))
                    tot = np.logaddexp.reduce(lq + E_h[w] + beta)
                    beta = np.logaddexp(-aw + E_h[w] + beta, ls + tot)
                    beta -= np.logaddexp.reduce(beta)
            return G, C, float(sh.sum())

        for rate in (0.01, 10.0, 100.0):
            ref_G, ref_C, ref_L = log_fb_ref(E[0], q[0], rate)
            G, C, L = cy.posterior(E, q, rate, resets=True, dist=dist)
            self.assertTrue(np.isfinite(G).all() and np.isfinite(C).all() and np.isfinite(L).all())
            np.testing.assert_allclose(G[0], ref_G, atol=1e-12)
            np.testing.assert_allclose(C[0], ref_C, atol=1e-12)
            np.testing.assert_allclose(L[0], ref_L, atol=1e-10)
            D, Pr, Ld = cy.posteriorDecode(E, q, rate, confidence=True, dist=dist)
            np.testing.assert_array_equal(D[0], ref_G.argmax(axis=1))
            np.testing.assert_allclose(Pr[0], ref_G.max(axis=1), atol=1e-12)
            np.testing.assert_allclose(Ld[0], ref_L, atol=1e-10)

            # Exercise fused refineRegion and decodeRegion directly on the same coldspot
            countP = np.zeros_like(table)
            countQ = np.zeros_like(Q)
            ll_sub = np.zeros(2)
            cy.refineRegion(
                Z, table, cache, Q, c, use, 0, W, rate, dist, False, countP, countQ, ll_sub
            )
            self.assertTrue(np.isfinite(countP).all() and np.isfinite(countQ).all())
            np.testing.assert_allclose(countQ[0], 2 * ref_C, atol=1e-12)
            np.testing.assert_allclose(ll_sub, ref_L, atol=1e-10)
            D_reg = np.empty((2, W), np.uint8)
            P_reg = np.empty((2, W))
            ll_reg = np.zeros(2)
            cy.decodeRegion(Z, table, cache, Q, c, use, 0, W, rate, dist, D_reg, P_reg, ll_reg)
            np.testing.assert_array_equal(D_reg[0], ref_G.argmax(axis=1))
            np.testing.assert_allclose(P_reg[0], ref_G.max(axis=1), atol=1e-12)

    def test_dating_uses_single_backing_file_across_many_regions(self):
        from hapla.dating import fit

        rng = np.random.default_rng(111)
        n_reg, w_reg, N, K = 29, 40, 6, 3
        W = n_reg * w_reg
        Z = rng.integers(0, K, (W, 2 * N), dtype=np.uint8)
        c = np.arange(0, (W + 1) * K, K, dtype=np.int64)
        use = np.ones(W, dtype=np.uint8)
        regions = [(r * w_reg, (r + 1) * w_reg) for r in range(n_reg)]
        chroms = [[f"chr{r + 1}" for r in range(n_reg)]]
        P = [np.tile(np.eye(K) * 0.8 + 0.2 / K, (W, 1)).ravel()]
        Q = rng.dirichlet(np.ones(K), N)
        d = np.full(W, 0.002, dtype=np.float64)
        for beg, _ in regions:
            d[beg] = 0.0
        ids = [f"s{i}" for i in range(N)]
        args = Namespace(date_samples=None, date_jackknife=False, date_min=1.0, date_max=200.0)
        tmp = self.root / "date-tmp"
        tmp.mkdir()
        info = fit([(Z, c, use, regions, 4)], P, Q, chroms, ids, [d], args, tmp)
        self.assertEqual(info["chromosomes"], n_reg)
        self.assertEqual([p.name for p in tmp.iterdir()], ["labels"])

        # CR-only genetic map falling back to Python line parsing must split on \r
        cr_map = self.root / "cr_only.map"
        cr_map.write_bytes("chrα 100 0.0\rchrα 200 1.5\r".encode("utf-8"))
        got = readMap(cr_map)
        self.assertIn("α", got)
        np.testing.assert_allclose(got["α"], [[100.0, 0.0], [200.0, 1.5]])

    def test_phase_swap_kernel_and_validation(self):
        W, K = 30, 2
        c = np.arange(0, (W + 1) * K, K, dtype=np.int64)
        use = np.ones(W, dtype=np.uint8)
        use[5] = 0
        P = np.tile([[0.95, 0.05], [0.05, 0.95]], (W, 1)).ravel()
        d = np.full(W, 0.001, dtype=np.float64)
        d[0] = 0.0
        d[15] = 0.0  # recombination coldspot right at a switch must not double-flip

        # Pair 0 has one switch at w=15 plus missing window, pair 1 is unadmixed
        Z_true = np.array([[0] * W, [1] * W, [0] * W, [0] * W], dtype=np.uint8)
        Z_true[0, 3] = 255
        Z_sw = Z_true.copy()
        Z_sw[0, 15:], Z_sw[1, 15:] = Z_true[1, 15:].copy(), Z_true[0, 15:].copy()
        Q = np.array([[0.5, 0.5], [1.0, 0.0]], dtype=np.float64)

        work = {}
        z_a = Z_sw.copy()
        n_a = cy.phaseSwap(z_a, P, c, use, Q, 5.0, d, 1000.0, work, 0)
        self.assertEqual(n_a, 1)
        np.testing.assert_array_equal(z_a, Z_true)

        # Tight memory budget must cap threads cleanly and stay bit-identical
        z_b = Z_sw.copy()
        n_b = cy.phaseSwap(z_b, P, c, use, Q, 5.0, d, 1000.0, {}, 1)
        self.assertEqual(n_b, n_a)
        np.testing.assert_array_equal(z_b, z_a)

        # Edge shapes and validation checks
        self.assertEqual(cy.phaseSwap(Z_sw[:, :1].copy(), P[:4], c[:2], use[:1], Q, 5.0), 0)
        self.assertEqual(
            cy.phaseSwap(np.empty((0, W), np.uint8), P, c, use, np.empty((0, K)), 5.0), 0
        )
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_sw.copy(), P, c, use, np.array([0.5, 0.5]), 5.0)
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_sw.copy(), P, c, use, Q, 5.0, d, 0.5)
        bad_z = Z_sw.copy()
        bad_z[0, 2] = 7
        with self.assertRaises(ValueError):
            cy.phaseSwap(bad_z, P, c, use, Q, 5.0, d, 1000.0)
        # Unadmixed pair (Ka == 1) must still validate observed cluster bounds
        bad_unadmixed = Z_sw.copy()
        bad_unadmixed[2, 2] = 7
        with self.assertRaises(ValueError):
            cy.phaseSwap(bad_unadmixed, P, c, use, Q, 5.0, d, 1000.0)
        # Corrupt P (NaN / negative) and malformed dist on W == 1 must raise ValueError
        bad_p = P.copy()
        bad_p[0] = np.nan
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_sw.copy(), bad_p, c, use, Q, 5.0, d, 1000.0)
        bad_p[0] = -0.1
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_sw.copy(), bad_p, c, use, Q, 5.0, d, 1000.0)
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_sw[:, :1].copy(), P[:4], c[:2], use[:1], Q, 5.0, np.array([-1.0]))

        # Long recombination coldspot (aa*bb underflow -> INFINITY) must still catch switches
        Wc = 90
        cc = np.arange(0, (Wc + 1) * K, K, dtype=np.int64)
        usec = np.ones(Wc, dtype=np.uint8)
        Pc = np.tile([[0.99, 0.01], [0.01, 0.99]], (Wc, 1)).ravel()
        dc = np.zeros(Wc, dtype=np.float64)
        Zc = np.array([[0] * 45 + [1] * 45, [1] * 45 + [0] * 45], dtype=np.uint8)
        Qc = np.array([[0.5, 0.5]], dtype=np.float64)
        z_cs = Zc.copy()
        self.assertEqual(cy.phaseSwap(z_cs, Pc, cc, usec, Qc, 10.0, dc, 1000.0), 1)
        np.testing.assert_array_equal(z_cs, np.array([[0] * Wc, [1] * Wc], dtype=np.uint8))
        Ec = cy.emissions(Zc.copy(), cy.emissionTable(Pc, cc, K), cc, usec, K, 0, Wc)
        Dc, _, nc = cy.phaseDecode(Ec, Qc, 10.0, dc, False)
        self.assertEqual(nc, 1)
        np.testing.assert_array_equal(Dc, Zc)

        # threshold == 1.0 must not emit spurious flips on neutral chains
        Z_neu = np.array([[0] * W, [1] * W], dtype=np.uint8)
        self.assertEqual(cy.phaseSwap(Z_neu.copy(), P, c, use, Qc, 5.0, d, 1.0), 0)

        # Subnormal denominators must not cause false-positive swaps or 0*inf NaN aborts
        c2 = np.array([0, 2, 4], dtype=np.int64)
        u2 = np.ones(2, dtype=np.uint8)
        P_sub_fp = np.array([1e-310, 1.0, 1e-315, 1.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        Z_sub_fp = np.array([[0, 0], [1, 1]], dtype=np.uint8)
        d2 = np.zeros(2, dtype=np.float64)
        self.assertEqual(cy.phaseSwap(Z_sub_fp.copy(), P_sub_fp, c2, u2, Qc, 10.0, d2, 1000.0), 0)
        E_sub_fp = cy.emissions(Z_sub_fp, cy.emissionTable(P_sub_fp, c2, 2), c2, u2, 2, 0, 2)
        _, _, n_sub_fp = cy.phaseDecode(E_sub_fp, Qc, 10.0, d2, False)
        self.assertEqual(n_sub_fp, 0)

        # Subnormal aa with ba == 0 must not trigger NaN abort of an earlier real switch
        c4 = np.arange(0, 10, 2, dtype=np.int64)
        u4 = np.ones(4, dtype=np.uint8)
        d4 = np.array([0.0, 1e-4, 1e-4, 0.0], dtype=np.float64)
        Q3 = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        P_nan = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1e-314, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        ).ravel()
        Z_nan = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.uint8)
        self.assertEqual(cy.phaseSwap(Z_nan.copy(), P_nan, c4, u4, Q3, 1.0, d4, 10.0), 1)
        E_nan = cy.emissions(Z_nan, cy.emissionTable(P_nan, c4, 3), c4, u4, 3, 0, 4)
        _, _, n_nan = cy.phaseDecode(E_nan, Q3, 1.0, d4, False)
        self.assertEqual(n_nan, 1)

        # Subnormal P rows and subnormal forward normalizers must not overflow 1/m or 1/u
        P_tiny = P.copy()
        P_tiny[0:2] = [1e-315, 0.0]
        self.assertEqual(cy.phaseSwap(Z_sw.copy(), P_tiny, c, use, Q, 5.0, d, 1000.0), 1)
        E_tiny = cy.emissions(Z_sw[:2], cy.emissionTable(P, c, K), c, use, K, 0, W)
        E_tiny[0, 0] = [0.0, -np.inf]
        E_tiny[0, 1] = [-725.0, 0.0]
        d_tiny = d.copy()
        d_tiny[1] = 0.0
        _, _, n_tiny = cy.phaseDecode(E_tiny, Qc, 5.0, d_tiny, False)
        self.assertGreaterEqual(n_tiny, 1)

        # Zero-probability row before an out-of-range allele must still raise ValueError
        P_zero = P.copy()
        P_zero[0:2] = 0.0
        Z_bad_after = Z_sw[:2].copy()
        Z_bad_after[0, 0] = 0
        Z_bad_after[1, 4] = 9
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_bad_after, P_zero, c, use, Qc, 5.0, d, 1000.0)
        Q_sub3 = np.array([[0.5, 0.5, 0.0]], dtype=np.float64)
        P_zero3 = np.zeros(c[-1] * 3, dtype=np.float64)
        with self.assertRaises(ValueError):
            cy.phaseSwap(Z_bad_after, P_zero3, c, use, Q_sub3, 5.0, d, 1000.0)

    def test_dating_phase_correct_recovers_age_with_switches_and_threads(self):
        rng = np.random.default_rng(2026)
        N, C, w_chr, K = 48, 3, 250, 2
        W = C * w_chr
        step_M = 0.002  # 0.2 cM per window -> 0.5 M per chromosome
        T_true, sw_rate = 4.0, 5.0
        Q = np.full((N, K), 0.5, dtype=np.float64)
        P_chr = np.zeros((W, K, K), dtype=np.float64)
        P_chr[:, 0, 0] = P_chr[:, 1, 1] = 0.92
        P_chr[:, 0, 1] = P_chr[:, 1, 0] = 0.08
        P_mat = P_chr.reshape(-1, K)
        c = np.arange(0, (W + 1) * K, K, dtype=np.int64)

        H = 2 * N
        S_clean = np.zeros((H, W), dtype=np.uint8)
        e = np.exp(-T_true * step_M)
        for ch in range(C):
            a, b = ch * w_chr, (ch + 1) * w_chr
            for h in range(H):
                cur = int(rng.integers(0, K))
                S_clean[h, a] = cur
                u = rng.random(w_chr)
                draws = rng.integers(0, K, size=w_chr)
                for j in range(1, w_chr):
                    if u[j] > e:
                        cur = int(draws[j])
                    S_clean[h, a + j] = cur

        S_sw = S_clean.copy()
        p_sw = -np.expm1(-sw_rate * step_M)
        for ch in range(C):
            a, b = ch * w_chr, (ch + 1) * w_chr
            for i in range(N):
                flips = rng.random(w_chr) < p_sw
                flips[0] = False
                par = np.cumsum(flips) & 1
                x, y = S_sw[2 * i, a:b].copy(), S_sw[2 * i + 1, a:b].copy()
                S_sw[2 * i, a:b] = np.where(par, y, x)
                S_sw[2 * i + 1, a:b] = np.where(par, x, y)

        def sample_z(S):
            u = rng.random((W, H))
            return np.where(u < 0.92, S.T, 1 - S.T).astype(np.uint8)

        Z_sw = sample_z(S_sw)
        Z_clean = sample_z(S_clean)

        # Build 3-chromosome cluster prefix and matching 0.2 cM genetic map
        gmap = self.root / "three.map"
        map_lines = []
        for ch in range(C):
            map_lines.append(f"chr{ch + 1}\t1\t0.0000\n")
            for j in range(w_chr):
                bp = (j + 1) * 200_000
                map_lines.append(f"chr{ch + 1}\t{bp}\t{(j + 1) * 0.2:.4f}\n")
            map_lines.append(f"chr{ch + 1}\t{(w_chr + 1) * 200_000}\t{(w_chr + 1) * 0.2:.4f}\n")
        gmap.write_text("".join(map_lines), encoding="utf-8")

        def write_multichr(name, Z):
            ref = writeClusters(self.root, name, Z, c)
            win_lines = []
            for ch in range(C):
                for j in range(w_chr):
                    bp = (j + 1) * 200_000
                    win_lines.append(f"chr{ch + 1}\t{bp - 500}\t{bp + 500}\t1000\t16\t{K}\n")
            Path(f"{ref}.win").write_text("".join(win_lines), encoding="utf-8")
            np.savetxt(f"{ref}.P", P_mat)
            np.savetxt(f"{ref}.Q", Q)
            return ref

        ref_sw = write_multichr("sw_date", Z_sw)
        base_opts = [
            "local",
            "--clusters",
            ref_sw,
            "--pfile",
            f"{ref_sw}.P",
            "--qfile",
            f"{ref_sw}.Q",
            "--fixed-model",
            "--emission-weight",
            "1.0",
            "--dating",
            "--date-jackknife",
            "--map",
            gmap,
        ]
        out_raw = self.root / "date_raw"
        out_pc1 = self.root / "date_pc1"
        out_pc2 = self.root / "date_pc2"
        command(*base_opts, "--threads", 1, "--out", out_raw)
        command(*base_opts, "--phase-correct", "--threads", 1, "--out", out_pc1)
        command(*base_opts, "--phase-correct", "--threads", 2, "--out", out_pc2)

        def read_date(pfx):
            lines = Path(f"{pfx}.date").read_text().splitlines()
            return dict(zip(lines[0].split("\t"), lines[1].split("\t")))

        raw_d = read_date(out_raw)
        pc1_d = read_date(out_pc1)
        self.assertGreater(float(raw_d["generations"]), 6.5)
        self.assertLess(float(pc1_d["generations"]), 5.5)
        self.assertGreater(float(pc1_d["generations"]), 2.5)
        self.assertEqual(pc1_d["status"], "converged")
        self.assertNotEqual(pc1_d["lower"], "NA")
        self.assertEqual(Path(f"{out_pc1}.date").read_bytes(), Path(f"{out_pc2}.date").read_bytes())
        self.assertEqual(Path(f"{out_pc1}.path").read_bytes(), Path(f"{out_pc2}.path").read_bytes())
        self.assertIn("Phase corrections:", Path(f"{out_pc1}.log").read_text())

        # Random clean data stays closely aligned without downward distortion
        ref_clean = write_multichr("clean_date", Z_clean)
        clean_opts = [
            "local",
            "--clusters",
            ref_clean,
            "--pfile",
            f"{ref_clean}.P",
            "--qfile",
            f"{ref_clean}.Q",
            "--fixed-model",
            "--emission-weight",
            "1.0",
            "--dating",
            "--map",
            gmap,
        ]
        out_c0 = self.root / "clean_raw"
        out_c1 = self.root / "clean_pc"
        command(*clean_opts, "--out", out_c0)
        command(*clean_opts, "--phase-correct", "--out", out_c1)
        self.assertAlmostEqual(
            float(read_date(out_c0)["generations"]),
            float(read_date(out_c1)["generations"]),
            delta=0.15,
        )

        # Deterministic non-coincident switches exercise the zero-switch fast path cleanly
        S_sep = np.zeros((H, W), dtype=np.uint8)
        for ch in range(C):
            a, b = ch * w_chr, (ch + 1) * w_chr
            S_sep[0::2, a + 60 : a + 180] = 1
            S_sep[1::2, a + 120 : b] = 1
        ref_sep = write_multichr("sep_date", S_sep.T.copy())
        sep_opts = [
            "local",
            "--clusters",
            ref_sep,
            "--pfile",
            f"{ref_sep}.P",
            "--qfile",
            f"{ref_sep}.Q",
            "--fixed-model",
            "--emission-weight",
            "1.0",
            "--dating",
            "--map",
            gmap,
        ]
        out_s0 = self.root / "sep_raw"
        out_s1 = self.root / "sep_pc"
        command(*sep_opts, "--out", out_s0)
        command(*sep_opts, "--phase-correct", "--out", out_s1)
        self.assertEqual(Path(f"{out_s0}.date").read_bytes(), Path(f"{out_s1}.date").read_bytes())
        dating_block = Path(f"{out_s1}.log").read_text().split("Dating:", 1)[1].split("\n\n", 1)[0]
        self.assertNotIn("Phase corrections:", dating_block)
