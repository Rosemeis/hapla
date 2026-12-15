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
                target, count, ll, states, scores = exact(E[0], q, 30 * np.array(dist))
                G, C, L = cy.posterior(E, q[None], 30, resets=True, dist=dist)
                np.testing.assert_allclose(G[0], target, atol=2e-12)
                np.testing.assert_allclose(C[0], count, atol=2e-12)
                np.testing.assert_allclose(L, ll, atol=2e-12)
                D, prob, score = cy.posteriorDecode(E, q[None], 30, confidence=True, dist=dist)
                np.testing.assert_array_equal(D, G.argmax(axis=2))
                np.testing.assert_allclose(prob, G.max(axis=2), atol=2e-12)
                np.testing.assert_allclose(score, L)
                path = cy.viterbi(E, q[None], 30, dist=dist)[0]
                self.assertAlmostEqual(scores[np.all(states == path, axis=1)][0], scores.max())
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
        np.testing.assert_array_equal(cy.viterbi(E, q, 30, dist=d), cy.viterbi(E, q, 0.03))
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
        for batch_fn in (None, lambda xs: [-((x - np.log(27)) ** 2) for x in xs]):
            t, _, status = maximize(lambda x: -((x - np.log(27)) ** 2), 1, 500, batch=batch_fn)
            self.assertAlmostEqual(t, 27, delta=0.01)
            self.assertEqual(status, "converged")
        for fun, stop in ((lambda x: x, "upper_bound"), (lambda x: -x, "lower_bound")):
            self.assertEqual(maximize(fun, 1, 500)[2], stop)
            self.assertEqual(maximize(fun, 1, 500, batch=lambda xs: [fun(x) for x in xs])[2], stop)
        self.assertEqual(maximize(lambda x: 1, 1, 500), (None, 1, "flat"))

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
                    Z, table, scaled, Q, c, use, beg, end, rate, dist_in, False, D1, P1, ld1, {}
                )
                cy.decodeRegion(
                    Z, table, None, Q, c, use, beg, end, rate, dist_in, False, D2, P2, ld2, {}
                )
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

        # Verify lazy variable-step FB, compaction, zero plateaus, and Viterbi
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
                    cy.decodeRegion(
                        Z, table, cache, Q, c, use, 0, W, rate, d, False, Dr, Pr_r, ll_r
                    )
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

                    # Verify variable-step Viterbi matches dense reference
                    v_ref = cy.viterbi(E, q, rate, dist=d)
                    Dv = np.empty((N, W), np.uint8)
                    cy.decodeRegion(Z, table, None, Q, c, use, 0, W, rate, d, True, Dv, None, None)
                    np.testing.assert_array_equal(Dv, v_ref)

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
        np.testing.assert_array_equal(
            cy.viterbi(E_u, q_u, 10.0, dist=d_u), cy.viterbi(E_u, q_u, 0.01)
        )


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

        # Genetic map with fixed --time Viterbi decoding
        out_vit = self.root / "map-vit"
        command("local", *opts, "--map", g, "--time", 25, "--viterbi", "--out", out_vit)
        exp_v = [
            cy.viterbi(
                cy.emissions(Z.T.copy(), table, c, use, 3, beg, end), q, [25.0], dist=d_gen[beg:end]
            )
            for beg, end in regions
        ]
        np.testing.assert_array_equal(np.loadtxt(f"{out_vit}.path"), np.hstack(exp_v))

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

    def test_zero_distance_coldspot_backward_overflow_and_mixed_viterbi(self):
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
            cy.decodeRegion(
                Z, table, cache, Q, c, use, 0, W, rate, dist, False, D_reg, P_reg, ll_reg
            )
            np.testing.assert_array_equal(D_reg[0], ref_G.argmax(axis=1))
            np.testing.assert_allclose(P_reg[0], ref_G.max(axis=1), atol=1e-12)

        # Mixed step sizes (0, <=0.02, 0.02..0.5, >0.5) in variable-step Viterbi match dense DP
        rng = np.random.default_rng(909)
        E_m = np.log(rng.uniform(0.05, 0.9, (4, 30, 4)))
        q_m = rng.dirichlet(np.ones(4), 4)
        d_m = np.array([0.0] + [0.0, 1e-4, 0.002, 0.01, 0.05, 0.2] * 4 + [0.003] * 5)
        for r in (0.01, 1.0, 100.0):
            got = cy.viterbi(E_m, q_m, r, dist=d_m)
            for i in range(4):
                lq = np.log(q_m[i])
                f = E_m[i, 0] + lq
                prev = np.empty((30, 4), int)
                for w in range(1, 30):
                    aw = r * d_m[w]
                    s = -np.expm1(-aw)
                    T = np.exp(-aw) * np.eye(4) + s * q_m[i][:, None]
                    with np.errstate(divide="ignore"):
                        sc = np.log(T) + f
                    prev[w] = sc.argmax(axis=1)
                    f = E_m[i, w] + sc.max(axis=1)
                    f -= f.max()
                path = np.empty(30, np.uint8)
                path[-1] = f.argmax()
                for w in range(28, -1, -1):
                    path[w] = prev[w + 1, path[w + 1]]
                np.testing.assert_array_equal(got[i], path)

    def test_dating_uses_single_backing_file_across_many_regions(self):
        from hapla.dating import fit

        rng = np.random.default_rng(111)
        n_reg, w_reg, N, K = 20, 40, 6, 3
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
        fit([(Z, c, use, regions, 4)], P, Q, chroms, ids, [d], args, tmp)
        self.assertEqual([p.name for p in tmp.iterdir()], ["labels"])

        # CR-only genetic map falling back to Python line parsing must split on \r
        cr_map = self.root / "cr_only.map"
        cr_map.write_bytes("chrα 100 0.0\rchrα 200 1.5\r".encode("utf-8"))
        got = readMap(cr_map)
        self.assertIn("α", got)
        np.testing.assert_allclose(got["α"], [[100.0, 0.0], [200.0, 1.5]])
