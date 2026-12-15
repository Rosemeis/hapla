"""Independent HMM enumeration, dense recursions, refinement, and streaming contracts."""

__author__ = "Jonas Meisner"

import itertools
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from helpers import TemporaryTests, command, readLog, writeClusters

from hapla import local_cy as cy
from hapla.formats import readMetadata
from hapla.local import decode, refine


### Construct the dense haploid transition matrix
def transition(q, alpha):
    e, s = np.exp(-alpha), -np.expm1(-alpha)
    return e * np.eye(len(q)) + s * q[:, None]


### Enumerate state paths and latent refresh events for short chains
def enumerateHMM(E, q, alpha):
    W, K = E.shape
    states = np.array(list(itertools.product(range(K), repeat=W)))
    T = transition(q, alpha)
    with np.errstate(divide="ignore"):
        scores = np.log(q[states[:, 0]]) + E[0, states[:, 0]]
        for w in range(1, W):
            scores += np.log(T[states[:, w], states[:, w - 1]]) + E[w, states[:, w]]
    ll = np.logaddexp.reduce(scores)
    weights = np.exp(scores - ll)
    G = np.array([[weights[states[:, w] == k].sum() for k in range(K)] for w in range(W)])
    C = G[0].copy()
    for row, weight in zip(states, weights):
        if weight == 0:
            continue
        for w in range(1, W):
            C[row[w]] += weight * (-np.expm1(-alpha)) * q[row[w]] / T[row[w], row[w - 1]]
    return G, C, ll, states, scores


### Dense log-space reference independent of the structured transition algebra
def denseHMM(E, q, alpha):
    K, W = len(q), len(E)
    ls = np.log(-np.expm1(-alpha))
    with np.errstate(divide="ignore"):
        lq = np.log(q)
    T = np.broadcast_to(ls + lq[:, None], (K, K)).copy()
    np.fill_diagonal(T, np.logaddexp(-alpha, ls + lq))
    F, B = np.empty_like(E), np.zeros_like(E)
    F[0] = E[0] + lq
    for w in range(1, W):
        F[w] = E[w] + np.logaddexp.reduce(T + F[w - 1], axis=1)
    for w in range(W - 2, -1, -1):
        B[w] = np.logaddexp.reduce(T + (E[w + 1] + B[w + 1])[:, None], axis=0)
    ll = np.logaddexp.reduce(F[-1])
    return np.exp(F + B - ll), ll


### Compare HMM inference with enumerated and dense references
class HMMCorrectness(unittest.TestCase):
    def test_viterbi_dense_reference_across_kernel_boundary(self):
        rng = np.random.default_rng(918)
        for K in (1, 4, 5, 6, 8, 9, 20, 255):
            W = 193
            q = rng.dirichlet(np.ones(K))
            E = np.log(rng.uniform(0.001, 1, (W, K)))

            # Cross periodic score recentering and large block log offsets
            E[97] -= 1e6
            with np.errstate(divide="ignore"):
                T = np.log(transition(q, 0.1))
            f = E[0] + np.log(q)
            prev = np.empty((W, K), int)
            for w in range(1, W):
                score = T + f
                prev[w] = score.argmax(axis=1)
                f = E[w] + score.max(axis=1)
                f -= f.max()
            path = np.empty(W, np.uint8)
            path[-1] = f.argmax()
            for w in range(W - 2, -1, -1):
                path[w] = prev[w + 1, path[w + 1]]
            np.testing.assert_array_equal(cy.viterbi(E[None], q[None], 0.1)[0], path)

    def test_full_ancestry_range_and_score_only_recursion(self):
        rng = np.random.default_rng(69)
        Q = rng.dirichlet(np.ones(255), 2)
        E = np.log(rng.uniform(0.001, 1, (2, 7, 255)))
        G, _, L = cy.posterior(E, Q, 0.1)
        empty, counts, score = cy.posterior(E, Q, 0.1, score=True)
        self.assertEqual(empty.size + counts.size, 0)
        np.testing.assert_allclose(score, L, rtol=1e-12, atol=1e-12)
        for i in range(2):
            exact, ll = denseHMM(E[i], Q[i], 0.1)
            np.testing.assert_allclose(G[i], exact, atol=2e-14)
            self.assertAlmostEqual(L[i], ll, places=10)
        self.assertTrue(np.all(cy.viterbi(E, Q, 0.1) < 255))

    def test_scaled_emission_cache_preserves_posteriors_counts_and_scores(self):
        rng = np.random.default_rng(833)
        H, W = 7, 19
        n = rng.integers(1, 8, W)
        n[0] = 0
        c = np.r_[0, n.cumsum()]
        Z = np.array([rng.integers(0, max(1, C), H) for C in n], np.uint8).T.copy()
        Z[:, 0], Z[1, 3] = 255, 255
        use = np.ones(W, np.uint8)
        use[5] = 0
        for K in (1, 5, 6, 255):
            P = rng.uniform(0.001, 1, (c[-1], K))
            for a, b in zip(c[:-1], c[1:]):
                P[a:b] /= P[a:b].sum(axis=0)
            Q = rng.dirichlet(np.ones(K), H)
            Q[0] = np.eye(K)[0]
            table = cy.emissionTable(P.ravel(), c, K)
            self.assertIsNone(cy.scaleTable(table, c, Q[:1]))
            self.assertIsNone(cy.scaleTable(table, c, Q[1:2]))
            for extreme in (False, True):
                logs = table.copy()
                if extreme:
                    logs.reshape(-1, K)[:, 1:] -= 400
                scaled = cy.scaleTable(logs, c, Q)
                for beg, end in ((0, W), (7, W - 2)):
                    E = cy.emissions(Z, logs, c, use, K, beg, end)
                    cache = scaled, Z, c, use, beg
                    dist = np.r_[0, rng.uniform(0, 0.01, end - beg - 1)]
                    for alpha, step in ((0.03, None), (100.0, dist)):
                        for score, resets in ((False, False), (False, True), (True, False)):
                            opts = dict(score=score, resets=resets, dist=step)
                            ref = cy.posterior(E, Q, alpha, **opts)
                            out = cy.posterior(E, Q, alpha, cache=cache, **opts)
                            for a, b in zip(ref, out):
                                self.assertTrue(np.isfinite(b).all())
                                np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)
                        ref = cy.posteriorDecode(E, Q, alpha, confidence=True, dist=step)
                        out = cy.posteriorDecode(
                            E, Q, alpha, confidence=True, dist=step, cache=cache
                        )
                        np.testing.assert_array_equal(ref[0], out[0])
                        for a, b in zip(ref[1:], out[1:]):
                            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13)

    def test_score_matches_posterior_with_mapped_and_log_recursions(self):
        rng = np.random.default_rng(903)
        for K in (5, 6):
            Q = rng.dirichlet(np.ones(K), 3)
            Q[0] = np.eye(K)[0]
            E = np.log(rng.uniform(0.001, 1, (3, 31, K)))
            dist = rng.uniform(0, 0.01, 31)
            dist[::7] = 0
            for step in (None, dist):
                for log in (False, True):
                    e = E.copy()
                    if log:
                        e[:, :, 1:] -= 400
                    _, _, L = cy.posterior(e, Q, 0.1, dist=step)
                    _, _, S = cy.posterior(e, Q, 0.1, score=True, dist=step)
                    np.testing.assert_allclose(S, L, rtol=1e-12, atol=1e-12)

    def test_posterior_validates_unreachable_states_and_emission_support(self):
        Q = np.array([[1.0, 0.0]])
        for E in (
            [[0.0, np.nan]],
            [[0.0, np.inf]],
            [[-np.inf, 0.0]],
            [[0.0, -np.inf], [-np.inf, 0.0]],
        ):
            for score in (False, True):
                with (
                    self.subTest(E=E, score=score),
                    self.assertRaisesRegex(ValueError, "supported"),
                ):
                    cy.posterior(np.array([E]), Q, 0.1, score=score)

    def test_enumerated_posteriors_paths_likelihood_and_reset_counts(self):
        rng = np.random.default_rng(143)
        for K, W, alpha in itertools.product((1, 2, 3), (1, 2, 4), (1e-15, 0.03, 1.5)):
            q = rng.dirichlet(np.ones(K))
            E = np.log(rng.uniform(0.005, 1, (W, K)))
            exact, count, ll, states, scores = enumerateHMM(E, q, alpha)
            G, C, L = cy.posterior(E[None], q[None], alpha, resets=True)
            np.testing.assert_allclose(G[0], exact, atol=2e-13)
            np.testing.assert_allclose(L, ll, atol=2e-13)
            np.testing.assert_allclose(C[0], count, atol=2e-13)
            D = cy.viterbi(E[None], q[None], alpha)
            selected = np.flatnonzero(np.all(states == D[0], axis=1))[0]
            self.assertAlmostEqual(scores[selected], scores.max(), places=12)

    def test_single_rate_validation_and_singleton_alpha(self):
        rng = np.random.default_rng(7)
        E = np.log(rng.uniform(0.01, 1, (4, 17, 3)))
        Q = rng.dirichlet(np.ones(3), 4)
        G, C, L = cy.posterior(E, Q, 0.03, resets=True)
        Gs, Cs, Ls = cy.posterior(E, Q, [0.03], resets=True)
        np.testing.assert_array_equal(G, Gs)
        np.testing.assert_array_equal(C, Cs)
        np.testing.assert_array_equal(L, Ls)
        np.testing.assert_allclose(G.sum(axis=2), 1, atol=2e-15)
        self.assertEqual(L.shape, (4,))
        np.testing.assert_array_equal(cy.viterbi(E, Q, [0.03]), cy.viterbi(E, Q, 0.03))
        for bad in ([1e-5, 0.02], [], 0.0, -0.1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "single finite positive"):
                cy.posterior(E, Q, bad)
            with self.assertRaisesRegex(ValueError, "single finite positive"):
                cy.viterbi(E, Q, bad)

    def test_direct_decode_matches_posterior(self):
        rng = np.random.default_rng(31)
        E = np.log(rng.uniform(0.001, 1, (4, 23, 5)))
        Q = rng.dirichlet(np.ones(5), 4)
        for alpha in (1e-9, 1e-5, 0.1):
            G, _, L = cy.posterior(E, Q, alpha)
            D, P, score = cy.posteriorDecode(E, Q, alpha, True)
            np.testing.assert_array_equal(D, G.argmax(axis=2))
            np.testing.assert_allclose(P, G.max(axis=2), rtol=0, atol=1e-13)
            np.testing.assert_allclose(score, L, rtol=1e-13, atol=1e-13)
            path, empty, score = cy.posteriorDecode(E, Q, alpha)
            np.testing.assert_array_equal(path, D)
            self.assertEqual(empty.size, 0)
            np.testing.assert_allclose(score, L, rtol=1e-13, atol=1e-13)

    def test_extreme_log_ranges_zero_priors_and_long_neutral_chains(self):
        cases = [
            (np.array([[-1000.0, 0], [0, -1000.0], [-1000.0, 0]]), [0.8, 0.2], 1e-250),
            (np.array([[-10000.0, 0], [-12000.0, 0]]), [1.0, 0], 0.01),
            (np.array([[-600.0, 0], [0, -600.0], [-600.0, 0]]), [1.0, 1e-250], 0.01),
            (np.array([[0.0, -np.inf], [-np.inf, 0.0]]), [0.3, 0.7], 0.1),
        ]
        for E, q, alpha in cases:
            Q = np.array([q])
            G, C, L = cy.posterior(E[None], Q, alpha, resets=True)
            _, count, _, _, _ = enumerateHMM(E, Q[0], alpha)
            np.testing.assert_allclose(C[0], count, atol=2e-10)
            exact, ll = denseHMM(E, Q[0], alpha)
            np.testing.assert_allclose(G[0], exact, atol=2e-10)
            np.testing.assert_allclose(L, ll, atol=2e-10)
            D, P, score = cy.posteriorDecode(E[None], Q, alpha, confidence=True)
            np.testing.assert_array_equal(D, G.argmax(axis=2))
            np.testing.assert_allclose(P, G.max(axis=2), atol=2e-10)
            np.testing.assert_allclose(score, L, rtol=1e-13, atol=1e-13)
        Q = np.array([[0.7, 0.2, 0.1], [1, 0, 0]])
        E = np.zeros((2, 10000, 3))
        for alpha in (1e-20, 0.1, 1000.0):
            G, _, L = cy.posterior(E, Q, alpha)
            np.testing.assert_allclose(G, np.broadcast_to(Q[:, None], E.shape), atol=3e-14)
            np.testing.assert_allclose(L, 0, atol=2e-10)
        with self.assertRaisesRegex(ValueError, "supported"):
            cy.posterior(np.full((1, 2, 2), -np.inf), np.array([[0.5, 0.5]]), 0.1)
        with self.assertRaisesRegex(ValueError, "supported"):
            cy.viterbi(np.full((1, 2, 2), -np.inf), np.array([[0.5, 0.5]]), 0.1)

    def test_scaled_likelihood_accumulation_on_long_forced_paths(self):
        W = 1201
        for alpha in (1e-125, 0.1):
            for K in (5, 6):
                q = np.arange(1, K + 1, dtype=float)
                q /= q.sum()
                path = np.arange(W) % K
                shift = -np.arange(W) / 20
                E = np.full((1, W, K), -np.inf)
                E[0, np.arange(W), path] = shift
                G, C, L = cy.posterior(E, q[None], alpha, resets=True)
                exact = np.eye(K)[path]
                ll = shift.sum() + np.log(q[path]).sum() + (W - 1) * np.log(-np.expm1(-alpha))
                np.testing.assert_allclose(G[0], exact, atol=2e-12)
                np.testing.assert_allclose(C[0], exact.sum(axis=0), atol=2e-10)
                np.testing.assert_allclose(L[0], ll, rtol=1e-12, atol=1e-8)
                D, P, score = cy.posteriorDecode(E, q[None], alpha, confidence=True)
                np.testing.assert_array_equal(D[0], path)
                np.testing.assert_allclose(P, 1, atol=2e-12)
                np.testing.assert_allclose(score, L, rtol=1e-13, atol=1e-13)
                _, _, score = cy.posterior(E, q[None], alpha, score=True)
                np.testing.assert_allclose(score, L, rtol=1e-12, atol=1e-12)

    def test_soft_emissions_use_each_candidate_and_stable_likelihoods(self):
        P, c = np.array([0.9, 0.2, 0.1, 0.8]), np.array([0, 2], np.int64)
        likes = np.log(np.array([0.8, 0.2, 0.1, 0.9], np.float32))
        expected = np.array([[0.74, 0.32], [0.18, 0.74]])
        table = cy.emissionTable(P, c, 2, likes)
        np.testing.assert_allclose(np.exp(table.reshape(2, 2)), expected, rtol=5e-7)
        table = cy.emissionTable(P, c, 2, np.full(4, -1000, np.float32))
        np.testing.assert_allclose(np.exp(table), 0.5, atol=2e-15)
        with self.assertRaisesRegex(ValueError, "finite support"):
            cy.emissionTable(P, c, 2, np.full(4, -np.inf, np.float32))

        # A tiny candidate likelihood must survive even when another ancestry has zero frequency
        rare = cy.emissionTable(
            np.array([1.0, 0.0, 0.0, 1.0]), c, 2, np.array([0.0, -1000.0, -1000.0, 0.0], np.float32)
        )
        np.testing.assert_allclose(rare, [0.0, -1000.0, -1000.0, 0.0], atol=1e-12)
        Z = np.array([[0], [255]], np.uint8)
        E = cy.emissions(Z, table, c, np.ones(1, np.uint8), 2, 0, 1)
        np.testing.assert_allclose(E[0, 0], np.log(0.5))
        np.testing.assert_array_equal(E[1], 0)

    def test_hard_emissions_missingness_and_mask(self):
        rng = np.random.default_rng(49)
        k = np.array([2, 0, 3, 2, 1], np.int64)
        c = np.r_[0, np.cumsum(k)]
        P = np.concatenate([rng.dirichlet(np.ones(C), 3).T for C in k if C]).ravel()
        Z = np.array([[0, 255, 2, 0, 0], [1, 255, 255, 1, 0]], np.uint8)
        use = np.array([1, 1, 1, 0, 1], np.uint8)
        table = cy.emissionTable(P, c, 3)
        expected = np.zeros((2, 5, 3))
        for i in range(2):
            for w in range(5):
                if use[w] and Z[i, w] != 255:
                    expected[i, w] = np.log(P.reshape(-1, 3)[c[w] + Z[i, w]])
        np.testing.assert_allclose(cy.emissions(Z, table, c, use, 3, 0, 5), expected)

    def test_joint_em_step_matches_enumeration_with_missingness_and_priors(self):
        rng = np.random.default_rng(105)
        K, N = 3, 3
        Q = rng.dirichlet(np.ones(K), N)
        data, P, cp, cq = [], [], [], np.zeros_like(Q)
        ll = 0.0
        alpha = 0.05
        n = 0
        for W, regions in ((3, [(0, 3)]), (4, [(0, 2), (2, 4)])):
            sizes = [2, 2, 2] if W == 3 else [2, 0, 255, 2]
            c = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
            p = np.concatenate([rng.dirichlet(np.ones(C), K).T for C in sizes if C])
            Z = np.array(
                [rng.integers(0, C, 2 * N) if C else np.full(2 * N, 255) for C in sizes], np.uint8
            )
            if W == 4:
                Z[2, -1] = 254
            Z[:, :2] = 255
            Z[0, 2] = 255
            use = np.ones(W, np.uint8)
            use[1] = 0
            n += int(np.sum((Z != 255) & use[:, None]))
            count = np.zeros_like(p)
            for h in range(2 * N):
                for beg, end in regions:
                    E = np.array(
                        [
                            np.log(p[c[w] + Z[w, h]]) if use[w] and Z[w, h] != 255 else np.zeros(K)
                            for w in range(beg, end)
                        ]
                    )
                    G, C, L, _, _ = enumerateHMM(E, Q[h // 2], alpha)
                    ll += L
                    cq[h // 2] += C
                    for w in range(beg, end):
                        if use[w] and Z[w, h] != 255:
                            count[c[w] + Z[w, h]] += G[w - beg]
            data.append((Z, c, use, regions, 2))
            P.append(p.ravel())
            cp.append(count)
        for reg, tp, tq in ((False, 17, 29), (True, 0, 0), (True, 3, 7)):
            args = Namespace(regularized=reg, p_prior=tp, q_prior=tq, iter=1, tole=0)
            pp, qq, info = refine(data, P, Q, alpha, args)
            tp, tq = (tp, tq) if reg else (0, 0)
            expected = (cq + tq * Q) / (cq.sum(axis=1, keepdims=True) + tq)
            expected[0] = Q[0]
            np.testing.assert_allclose(qq, expected, atol=2e-14)
            self.assertEqual(info["observed_assignments"], n)
            self.assertEqual(info["unobserved_samples"], 1)
            self.assertEqual(info["stop"], "iteration_limit")
            self.assertAlmostEqual(info["history"][0]["log_likelihood"], ll, places=10)
            penalty = tq * np.sum(Q * np.log(qq / Q))
            for p, base, count, (_, c, use, _, _) in zip(pp, P, cp, data):
                expected = base.reshape(-1, K).copy()
                for w in range(len(use)):
                    C = count[c[w] : c[w + 1]]
                    if use[w]:
                        expected[c[w] : c[w + 1]] = (C + tp * expected[c[w] : c[w + 1]]) / (
                            C.sum(axis=0) + tp
                        )
                np.testing.assert_allclose(p.reshape(-1, K), expected, atol=2e-14)
                if tp:
                    penalty += tp * np.sum(base * np.log(p / base))
            last = info["history"][-1]
            self.assertAlmostEqual(last["objective"], last["log_likelihood"] + penalty, places=10)
            self.assertGreater(last["objective"], info["history"][0]["objective"])

    def test_refinement_history_is_independent_of_batches(self):
        rng = np.random.default_rng(721)
        N, W, K = 17, 37, 5
        Q = rng.dirichlet(np.ones(K), N)
        Z = rng.integers(3, size=(W, 2 * N), dtype=np.uint8)
        Z[:, :2] = 255
        Z[3] = 255
        c = np.arange(W + 1, dtype=np.int64) * 3
        P = rng.dirichlet(np.ones(3), (W, K)).transpose(0, 2, 1).copy().ravel()
        for reg in (False, True):
            args = Namespace(regularized=reg, p_prior=10, q_prior=10, iter=2, tole=0)
            expected = None
            for size in (2, 8, 2 * N):
                data = [
                    (Z, c, np.ones(W, np.uint8), regions, size)
                    for regions in ([(0, 19), (19, W)], [(0, W)])
                ]
                with redirect_stdout(StringIO()):
                    pp, qq, info = refine(data, [P, P], Q, 0.05, args)
                actual = info["history"], info["stop"], info["iterations"]
                if expected is None:
                    expected = pp, qq, actual
                for a, b in zip(pp, expected[0]):
                    np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(qq, expected[1])
                self.assertEqual(actual, expected[2])

    def test_convergence_empty_data_and_rejected_proposal(self):
        c = np.array([0, 2], np.int64)
        Z = np.zeros((1, 2), np.uint8)
        use = np.ones(1, np.uint8)
        data = [(Z, c, use, [(0, 1)], 2)]
        P = [np.array([0.8, 0.2, 0.2, 0.8])]
        Q = np.array([[0.9, 0.1]])
        args = Namespace(regularized=True, p_prior=10, q_prior=10, iter=50, tole=1e-6)
        pp, qq, info = refine(data, P, Q, [0.1], args)
        self.assertEqual(info["stop"], "converged")
        self.assertLess(info["iterations"], 50)
        self.assertTrue(np.all(np.diff([r["objective"] for r in info["history"]]) >= -1e-12))

        # An invalid M-step must never replace the last accepted model
        with patch.object(cy, "refineP", return_value=np.array([0.01, 0.01, 0.99, 0.99])):
            pp, qq, info = refine(data, P, Q, [0.1], args)
        np.testing.assert_array_equal(pp[0], P[0])
        np.testing.assert_array_equal(qq, Q)
        self.assertEqual(info["stop"], "objective_decreased")
        self.assertEqual(info["iterations"], 0)
        for z, mask in ((np.full_like(Z, 255), use), (Z, np.zeros_like(use))):
            pp, qq, info = refine([(z, c, mask, [(0, 1)], 2)], P, Q, [0.1], args)
            np.testing.assert_array_equal(pp[0], P[0])
            np.testing.assert_array_equal(qq, Q)
            self.assertEqual(info["stop"], "no_observations")
            self.assertEqual(info["iterations"], 0)

    def test_emission_weight_tempers_refinement(self):
        rng = np.random.default_rng(5)
        W, N, K, tp, ew = 4, 3, 2, 4.0, 0.4
        c = np.arange(0, 3 * W + 1, 3, dtype=np.int64)
        Z = rng.integers(0, 3, (W, 2 * N), dtype=np.uint8)
        base = np.concatenate([rng.dirichlet([0.5] * 3, K).T for _ in range(W)])
        Q = rng.dirichlet([1.0] * K, N)
        data = [(Z, c, np.ones(W, np.uint8), [(0, W)], 2 * N)]
        count, ll = np.zeros_like(base), 0.0
        for h in range(2 * N):
            E = ew * np.log(base[c[:-1] + Z[:, h]])
            G, _, L, _, _ = enumerateHMM(E, Q[h // 2], 0.1)
            ll += L
            np.add.at(count, c[:-1] + Z[:, h], G)
        args = Namespace(
            regularized=True, p_prior=tp, q_prior=0, iter=1, tole=0, emission_weight=ew
        )
        pp, _, info = refine(data, [base.ravel()], Q, [0.1], args)
        expected = base.copy()
        for w in range(W):
            C = count[c[w] : c[w + 1]]
            expected[c[w] : c[w + 1]] = (ew * C + tp * base[c[w] : c[w + 1]]) / (
                ew * C.sum(axis=0) + tp
            )
        np.testing.assert_allclose(pp[0].reshape(-1, K), expected, atol=1e-12)
        first, last = info["history"]
        self.assertAlmostEqual(first["log_likelihood"], ll, places=10)
        self.assertEqual(info["emission_weight"], ew)
        penalty = tp * np.sum(base * np.log(pp[0].reshape(-1, K) / base))
        self.assertAlmostEqual(last["objective"], last["log_likelihood"] + penalty, places=8)
        self.assertGreater(last["objective"], first["objective"])

    def test_progress_times_completed_updates_and_final_partial_block(self):
        rng = np.random.default_rng(0)
        W, N, K = 7, 4, 3
        c = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        Z = rng.integers(0, 2, (W, 2 * N), dtype=np.uint8)
        P = [np.concatenate([rng.dirichlet([0.4, 0.4], K).T for _ in range(W)]).ravel()]
        Q = rng.dirichlet([0.4] * K, N)
        data = [(Z, c, np.ones(W, np.uint8), [(0, W)], 2 * N)]
        refine_region = cy.refineRegion
        clock = [0.0]

        def advance(*args, **kwargs):
            clock[0] += 2
            return refine_region(*args, **kwargs)

        for reg in (False, True):
            args = Namespace(regularized=reg, p_prior=10, q_prior=10, iter=12, tole=0)
            text = StringIO()
            clock[0] = 0
            with (
                patch("hapla.local.perf_counter", side_effect=lambda: clock[0]),
                patch("hapla.local.printTiming") as timing,
                patch.object(cy, "refineRegion", side_effect=advance),
                redirect_stdout(text),
            ):
                _, _, info = refine(data, P, Q, [0.2], args)
            self.assertEqual(
                [c.args[0].split()[0] for c in timing.call_args_list], ["(5)", "(10)", "(12)"]
            )
            self.assertEqual([c.args[1] for c in timing.call_args_list], [10, 10, 4])
            self.assertIn("Initial ", text.getvalue())
            self.assertEqual(info["iterations"], 12)
            self.assertEqual(info["seconds"], 26)

    def test_frequency_update_and_penalty_ignore_missing(self):
        c = np.array([0, 2, 2, 4], np.int64)
        C = np.array([0.9, 0.1, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0])
        base = np.full(8, 0.5)
        actual = cy.refineP(base, C, c, 2, 0)
        np.testing.assert_allclose(actual[:4], [0.9 / 1.1, 0.1 / 0.9, 0.2 / 1.1, 0.8 / 0.9])
        np.testing.assert_array_equal(actual[4:], base[4:])
        self.assertAlmostEqual(
            cy.penalty(np.array([1.0, 0.0]), np.array([0.4, 0.6]), 3), 3 * np.log(0.4)
        )
        self.assertEqual(cy.penalty(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0), 0)
        self.assertEqual(cy.penalty(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 3), -np.inf)
        table = cy.emissionTable(actual, c, 2)
        self.assertAlmostEqual(
            cy.penalty(base, actual, 3, table), cy.penalty(base, actual, 3), places=12
        )

    def test_map_accepts_likelihood_decrease_when_penalized_objective_improves(self):
        rng = np.random.default_rng(0)
        W, N, K = 7, 4, 3
        c = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        Z = rng.integers(0, 2, (W, 2 * N), dtype=np.uint8)
        P = [np.concatenate([rng.dirichlet([0.4, 0.4], K).T for _ in range(W)]).ravel()]
        Q = rng.dirichlet([0.4] * K, N)
        args = Namespace(regularized=True, p_prior=1, q_prior=10, iter=50, tole=1e-8)
        _, _, info = refine([(Z, c, np.ones(W, np.uint8), [(0, W)], 4)], P, Q, [0.1], args)
        self.assertEqual(info["stop"], "converged")
        self.assertTrue(np.any(np.diff([v["log_likelihood"] for v in info["history"]]) < -1e-5))
        self.assertTrue(np.all(np.diff([v["objective"] for v in info["history"]]) >= -1e-12))

    def test_phase_correction_swaps_confidence_with_labels(self):
        D = np.array([[0, 0, 1, 1, 0], [1, 1, 0, 0, 1]], np.uint8)
        d = D.copy()
        P = np.arange(10, dtype=float).reshape(2, 5)
        self.assertEqual(cy.phaseCorrect(D, 0, P), 2)
        self.assertEqual(cy.phaseCorrect(d, 0), 2)
        np.testing.assert_array_equal(d, D)
        np.testing.assert_array_equal(D, [[0] * 5, [1] * 5])
        np.testing.assert_array_equal(P, [[0, 1, 7, 8, 4], [5, 6, 2, 3, 9]])

    def test_lazy_fb_compaction_viterbi_and_transpose_kernels(self):
        rng = np.random.default_rng(2026)

        # Verify cache-blocked transpose across prime and partial-tile dimensions
        for W, N in ((1, 2), (31, 33), (65, 96), (257, 130)):
            Z = rng.integers(0, 256, (W, N), dtype=np.uint8)
            for beg, end in ((0, N), (2, N - 2) if N > 4 else (0, N)):
                out = np.empty((end - beg, W), np.uint8)
                cy.transposeBatch(Z, beg, end, out)
                np.testing.assert_array_equal(out, Z[:, beg:end].T)

        # Verify lazy rescaling (<1e-50), active-state compaction, and direct decode
        for K in (2, 5, 8, 9, 16):
            W = 140
            Q = rng.dirichlet(np.ones(K), 4)
            Q[0] = np.eye(K)[0]
            Q[1, 1::2] = 0
            Q[1] /= Q[1].sum()
            E = np.log(rng.uniform(0.01, 0.3, (4, W, K)))
            for alpha in (1e-7, 1e-4, 0.01):
                G0, _, L0 = cy.posterior(E, Q, alpha)
                G, C, L = cy.posterior(E, Q, alpha, resets=True)
                _, _, S = cy.posterior(E, Q, alpha, score=True)
                D, P, Ld = cy.posteriorDecode(E, Q, alpha, confidence=True)
                np.testing.assert_allclose(S, L, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(L0, L, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(Ld, L, rtol=1e-13, atol=1e-13)
                np.testing.assert_array_equal(D, G0.argmax(axis=2))
                np.testing.assert_allclose(P, G0.max(axis=2), rtol=0, atol=1e-13)
                np.testing.assert_allclose(G, G0, atol=2e-15)
                for i in range(4):
                    g_ref, ll_ref = denseHMM(E[i], Q[i], alpha)
                    np.testing.assert_allclose(G[i], g_ref, atol=1e-12)
                    np.testing.assert_allclose(L[i], ll_ref, rtol=1e-13, atol=1e-11)

        # Verify Viterbi in decodeRegion matches dense viterbi across rates and K
        for K in (1, 2, 5, 8, 12):
            W, N = 73, 6
            c = np.arange(0, 3 * W + 1, 3, dtype=np.int64)
            P = np.concatenate([rng.dirichlet(np.ones(3), K).T for _ in range(W)]).ravel()
            Q = rng.dirichlet(np.ones(K), N // 2)
            Q[0] = np.eye(K)[0]
            Z = rng.integers(0, 3, (N, W), dtype=np.uint8)
            Z[0, ::11] = 255
            use = np.ones(W, np.uint8)
            use[17] = 0
            table = cy.emissionTable(P, c, K)
            E = cy.emissions(Z, table, c, use, K, 0, W)
            q = np.repeat(Q, 2, axis=0)
            for alpha in (1e-8, 1e-4, 0.01):
                ref = cy.viterbi(E, q, alpha)
                D = np.empty((N, W), np.uint8)
                cy.decodeRegion(Z, table, None, Q, c, use, 0, W, alpha, None, True, D, None, None)
                np.testing.assert_array_equal(D, ref)

        # Verify large parallel writeRows formatting matches %.8g and exact integers
        import tempfile

        D = rng.integers(0, 255, (160, 512), dtype=np.uint8)
        P = rng.uniform(0, 1, (160, 512))
        P[0, :6] = [0.0, 1e-5, 0.001, 0.01, 0.1, 1.0]
        with tempfile.TemporaryDirectory() as td:
            for key, arr in (("D", D), ("P", P)):
                pth = Path(td) / f"par_{key}"
                with pth.open("w") as dst:
                    cy.writeRows(dst.fileno(), **{key: arr})
                lines = pth.read_text().splitlines()
                self.assertEqual(len(lines), 160)
                if key == "D":
                    self.assertEqual(lines[0], " ".join(map(str, D[0])))
                    self.assertEqual(lines[-1], " ".join(map(str, D[-1])))
                else:
                    self.assertEqual(lines[0], " ".join(f"{x:.8g}" for x in P[0]))
                    self.assertEqual(lines[-1], " ".join(f"{x:.8g}" for x in P[-1]))


### Check local ancestry fitting, streaming, and saved output
class LocalPipeline(TemporaryTests):
    def test_saved_q_ids_must_match_cluster_order(self):
        ref, _, _, _, _ = self.fixture()
        qfile = self.root / "swapped.Q"
        qfile.write_bytes(Path(f"{ref}.Q").read_bytes())
        side = qfile.with_suffix(".ids")
        side.write_text("".join(f"s{i}\n" for i in reversed(range(7))))
        opts = ("--clusters", ref, "--pfile", f"{ref}.P", "--qfile", qfile, "--fixed-model")
        out = self.root / "order"
        res = command("local", *opts, "--out", out, success=False)
        self.assertIn("Q sample IDs differ", res.stderr)
        side.unlink()
        command("local", *opts, "--out", out)

    def test_native_text_output_appends_across_buffer_boundaries(self):
        D = np.tile(np.arange(255, dtype=np.uint8), (1200, 1))
        P = np.linspace(0, 1, D.size).reshape(D.shape)
        for name, data in (("path", D), ("prob", P)):
            pth = self.root / name
            with pth.open("w") as dst:
                for rows in (data[:400], data[400:]):
                    cy.writeRows(dst.fileno(), **({"D": rows} if name == "path" else {"P": rows}))
            np.testing.assert_allclose(np.loadtxt(pth), data, atol=5e-9)
        edge = np.array(
            [[0.001, 0.00987654321, 0.01, 0.0987654321, 0.1, 0.987654321, 1, 0, -0.5, 1.5]]
        )
        pth = self.root / "edge"
        with pth.open("w") as dst:
            cy.writeRows(dst.fileno(), P=edge)
        self.assertEqual(pth.read_text(), " ".join(f"{x:.8g}" for x in edge[0]) + "\n")
        with (self.root / "path").open("r") as src:
            with self.assertRaises(OSError):
                cy.writeRows(src.fileno(), D=D[:1])

    def fixture(self, name="input", N=7, W=13, missing=True):
        rng = np.random.default_rng(249)
        c = np.arange(0, W * 2 + 1, 2, dtype=np.int64)
        Z = rng.integers(0, 2, (W, 2 * N), dtype=np.uint8)
        if missing:
            Z[3] = 255
            Z[:, :2] = 255
        ref = writeClusters(self.root, name, Z, c)
        P = np.concatenate([rng.dirichlet([0.5, 0.5], 3).T for _ in range(W)])
        Q = rng.dirichlet([1, 1, 1], N)
        np.savetxt(f"{ref}.P", P)
        np.savetxt(f"{ref}.Q", Q)
        return ref, Z, c, P, Q

    def test_thread_and_batch_invariance_in_fitting_and_decoding(self):
        ref, _, _, _, _ = self.fixture(N=91, W=521)
        rows = Path(f"{ref}.win").read_text().splitlines()
        rows[261:] = ["2" + r[1:] for r in rows[261:]]
        Path(f"{ref}.win").write_text("\n".join(rows) + "\n")
        opts = (
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--iter",
            2,
            "--tole",
            0,
        )
        const = ("--alpha", 0.05)
        for flags in (
            (),
            (*const, "--no-regularized"),
            const,
            (*const, "--fixed-model"),
            (*const, "--fixed-model", "--viterbi"),
        ):
            expected = None
            save = () if "--viterbi" in flags else ("--save-posteriors",)
            for threads in (1, 2, 4, 8):
                out = self.root / f"fit{threads}"
                command(
                    *opts,
                    *flags,
                    *save,
                    "--threads",
                    threads,
                    "--buffer-mb",
                    256 if threads == 1 else 1,
                    "--out",
                    out,
                )
                suffixes = (".P", ".Q", ".ids", ".path") + ((".prob",) if save else ())
                files = [Path(f"{out}{s}").read_bytes() for s in suffixes]
                log = readLog(out)
                keys = ("Mode", "Iterations", "Stop", "Log-like", "Generations")
                score = {k: log.get(k) for k in keys}
                if save:
                    self.assertIsNotNone(score["Log-like"])
                history = Path(f"{out}.log").read_text().partition("  History:\n")[2]
                if "--fixed-model" not in flags:
                    self.assertTrue(history)
                actual = files, score, history.partition("\n\n")[0]
                if expected is None:
                    expected = actual
                self.assertEqual(actual, expected)
                # 182 haplotypes with posteriors outgrows 1 MiB at 8 threads
                if threads in (1, 8) and "--viterbi" not in flags:
                    self.assertEqual(int(log["Batch haplotypes"]) == 182, threads == 1)

    def test_decode_likelihood_is_independent_of_batches(self):
        _, Z, c, P, Q = self.fixture()
        table = cy.emissionTable(P.ravel(), c, 3)
        path, prob = self.root / "path", self.root / "prob"
        for viterbi in (False, True):
            args = Namespace(viterbi=viterbi, phase_correct=None)
            expected = None
            for size in (2, 8, Z.shape[1]):
                info = decode(
                    Z,
                    table,
                    Q,
                    c,
                    np.ones(len(Z), np.uint8),
                    [(0, 6), (6, len(Z))],
                    size,
                    0.05,
                    args,
                    path,
                    None if viterbi else prob,
                )
                actual = info, path.read_bytes(), None if viterbi else prob.read_bytes()
                if expected is None:
                    expected = actual
                self.assertEqual(actual, expected)

    def test_constant_alpha_bounded_batches_threads_and_single_filelist(self):
        ref, Z, c, P, Q = self.fixture(W=1031)
        files, pfiles = self.root / "files", self.root / "pfiles"
        files.write_text(f"{ref}\n")
        pfiles.write_text(f"\n {ref}.P \r\n\n")
        result = []
        for i, threads in enumerate((1, 4)):
            out = self.root / f"out{i}"
            command(
                "local",
                "--filelist",
                files,
                "--pfilelist",
                pfiles,
                "--qfile",
                f"{ref}.Q",
                "--fixed-model",
                "--alpha",
                0.01,
                "--threads",
                threads,
                "--buffer-mb",
                1,
                "--save-posteriors",
                "--out",
                out,
            )
            result.append((np.loadtxt(f"{out}.path"), np.loadtxt(f"{out}.prob")))
        for a, b in zip(*result):
            np.testing.assert_array_equal(a, b)
        table = cy.emissionTable(P.ravel(), c, 3)
        E = cy.emissions(Z.T.copy(), table, c, np.ones(len(Z), np.uint8), 3, 0, len(Z))
        Ga, _, _ = cy.posterior(E, np.repeat(Q, 2, axis=0), 0.01)
        np.testing.assert_array_equal(result[0][0], Ga.argmax(axis=2))
        np.testing.assert_allclose(result[0][1], Ga.max(axis=2), atol=5e-9)

        # Fixed distance-scaled time reproduces direct physical-distance decoding
        out_t = self.root / "phys-time"
        command(
            "local",
            "--filelist",
            files,
            "--pfilelist",
            pfiles,
            "--qfile",
            f"{ref}.Q",
            "--fixed-model",
            "--time",
            25,
            "--emission-weight",
            1,
            "--buffer-mb",
            1,
            "--save-posteriors",
            "--out",
            out_t,
        )
        d = np.full(len(Z), 1e-8)
        d[0] = 0.0
        Gt, _, _ = cy.posterior(E, np.repeat(Q, 2, axis=0), 25.0, dist=d)
        np.testing.assert_array_equal(np.loadtxt(f"{out_t}.path"), Gt.argmax(axis=2))
        np.testing.assert_allclose(np.loadtxt(f"{out_t}.prob"), Gt.max(axis=2), atol=5e-9)

    def test_multichromosome_resets_and_no_phase_correction_across_boundary(self):
        ref, Z, c, P, Q = self.fixture(W=8, missing=False)
        rows = Path(f"{ref}.win").read_text().splitlines()
        rows[5:] = ["2" + r[1:] for r in rows[5:]]
        Path(f"{ref}.win").write_text("\n".join(rows) + "\n")
        out = self.root / "joined"
        command(
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--fixed-model",
            "--alpha",
            0.3,
            "--phase-correct",
            "--save-posteriors",
            "--out",
            out,
        )
        expected, confidence = [], []
        table = cy.emissionTable(P.ravel(), c, 3)
        for beg, end in ((0, 4), (4, 8)):
            E = cy.emissions(Z.T.copy(), table, c, np.ones(8, np.uint8), 3, beg, end)
            G, _, _ = cy.posterior(E, np.repeat(Q, 2, axis=0), 0.3)
            d = G.argmax(axis=2).astype(np.uint8).copy()
            p = G.max(axis=2).copy()
            cy.phaseCorrect(d, 0, p)
            expected.append(d)
            confidence.append(p)
        np.testing.assert_array_equal(np.loadtxt(f"{out}.path"), np.concatenate(expected, axis=1))
        np.testing.assert_allclose(
            np.loadtxt(f"{out}.prob"), np.concatenate(confidence, axis=1), atol=5e-9
        )

    def test_emission_weight_cli(self):
        ref, *_ = self.fixture()
        common = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--alpha", 0.1]
        for bad in (0, 1.5, "nan"):
            r = command(
                "local",
                *common,
                "--emission-weight",
                bad,
                "--out",
                self.root / "bad",
                success=False,
            )
            self.assertIn("--emission-weight must be in (0, 1]", r.stderr + r.stdout)
        command("local", *common, "--out", self.root / "default")
        command("local", *common, "--emission-weight", 1, "--out", self.root / "one")
        self.assertEqual(
            Path(f"{self.root / 'default'}.path").read_bytes(),
            Path(f"{self.root / 'one'}.path").read_bytes(),
        )
        command("local", *common, "--emission-weight", 0.5, "--out", self.root / "half")
        self.assertEqual(readLog(self.root / "half")["Emission weight"], "0.5")

    def test_fitting_modes_and_saved_model_reuse(self):
        ref, _, _, _, Q = self.fixture()
        for flag, mode in (
            (["--no-regularized"], "baum-welch"),
            ([], "regularized"),
            (["--fixed-model"], "fixed"),
        ):
            out = self.root / mode
            res = command(
                "local",
                "--clusters",
                ref,
                "--pfile",
                f"{ref}.P",
                "--qfile",
                f"{ref}.Q",
                "--alpha",
                0.1,
                "--tole",
                0,
                "--save-posteriors",
                "--out",
                out,
                *flag,
            )
            log = Path(f"{out}.log").read_text()
            stats = readLog(out)
            self.assertNotIn("tolerance", res.stdout)
            self.assertNotIn("(0)", res.stdout)
            self.assertEqual(stats["Mode"], mode)
            if mode != "fixed":
                self.assertEqual(stats["Unobserved samples"], "1")
                self.assertEqual(stats["Iterations"], "10")
                self.assertEqual(
                    [r.split()[0] for r in res.stdout.splitlines() if r.startswith("(")],
                    ["(5)", "(10)"],
                )
                rows = log.split("History:\n", 1)[1].split("\n\n", 1)[0].splitlines()
                col = rows[0].split().index("Objective" if mode == "regularized" else "Log-like")
                self.assertTrue(
                    np.all(np.diff([float(r.split()[col]) for r in rows[1:] if r.strip()]) >= -1e-9)
                )
            q = np.loadtxt(f"{out}.Q")
            np.testing.assert_allclose(q[0], Q[0], atol=5e-10)
            repeat = self.root / f"{mode}-reuse"
            command(
                "local",
                "--clusters",
                ref,
                "--pfile",
                f"{out}.P",
                "--qfile",
                f"{out}.Q",
                "--alpha",
                0.1,
                "--fixed-model",
                "--save-posteriors",
                "--out",
                repeat,
            )
            np.testing.assert_array_equal(np.loadtxt(f"{out}.path"), np.loadtxt(f"{repeat}.path"))
            np.testing.assert_allclose(
                np.loadtxt(f"{out}.prob"), np.loadtxt(f"{repeat}.prob"), atol=1e-8
            )
            self.assertEqual(Path(f"{out}.ids").read_text(), Path(f"{ref}.ids").read_text())

    def test_joint_chromosomes_and_thread_batch_invariance(self):
        ref, Z, c, P, _ = self.fixture(N=300, W=67)
        rows = Path(f"{ref}.win").read_text().splitlines()
        rows[33:] = ["2" + r[1:] for r in rows[33:]]
        Path(f"{ref}.win").write_text("\n".join(rows) + "\n")
        files, pfiles = self.root / "files", self.root / "pfiles"
        a = writeClusters(self.root, "a", Z[:32], c[:33])
        b = writeClusters(self.root, "b", Z[32:], c[32:] - c[32])
        np.savetxt(f"{a}.P", P[: c[32]])
        np.savetxt(f"{b}.P", P[c[32] :])
        files.write_text(f"{a}\n{b}\n")
        pfiles.write_text(f"{a}.P\n{b}.P\n")
        inputs = (
            ["--clusters", ref, "--pfile", f"{ref}.P"],
            ["--filelist", files, "--pfilelist", pfiles],
            ["--clusters", a, b, "--pfile", f"{a}.P", f"{b}.P"],
            ["--clusters", a, b, "--pfilelist", pfiles],
            ["--filelist", files, "--pfile", f"{a}.P", f"{b}.P"],
        )
        for reg in ([], ["--regularized"]):
            results = []
            for i, inp in enumerate(inputs):
                multi, threads, buf = i > 0, 4 if i else 1, 1 if i else 256
                out = self.root / f"joint{i}{bool(reg)}"
                command(
                    "local",
                    *inp,
                    "--qfile",
                    f"{ref}.Q",
                    "--alpha",
                    0.2,
                    "--iter",
                    3,
                    "--tole",
                    0,
                    "--threads",
                    threads,
                    "--buffer-mb",
                    buf,
                    "--save-posteriors",
                    "--out",
                    out,
                    *reg,
                )
                stems = [f"{out}.chr1", f"{out}.chr2"] if multi else [str(out)]
                results.append(
                    (
                        np.loadtxt(f"{out}.Q"),
                        np.concatenate([np.loadtxt(f"{s}.P") for s in stems]),
                        np.concatenate([np.loadtxt(f"{s}.path") for s in stems], axis=1),
                        np.concatenate([np.loadtxt(f"{s}.prob") for s in stems], axis=1),
                    )
                )
                if multi:
                    from hapla.runtime import resolveOutput

                    pfx = resolveOutput(out)
                    self.assertEqual(
                        Path(f"{out}.plist").read_text(), f"{pfx}.chr1.P\n{pfx}.chr2.P\n"
                    )
            for result in results[1:]:
                for x, y in zip(results[0], result):
                    np.testing.assert_allclose(x, y, atol=1e-8)

    def test_invalid_fit_options(self):
        ref, *_ = self.fixture()
        for flags in (
            ["--iter", 0],
            ["--tole", -1],
            ["--p-prior", "nan"],
            ["--q-prior", -1],
            ["--regularized", "--fixed-model"],
            ["--baum-welch"],
            ["--simple"],
            ["--loo"],
            ["--medians", "--regularized"],
            ["--medians", "--no-regularized"],
            ["--medians"],
            ["--medians", "--fixed-model"],
            ["--alpha-ensemble"],
            ["--alpha-min", 4],
            ["--alpha-max", 9],
            ["--alpha-num", 5],
            ["--block", 2],
            ["--time-min", 1],
            ["--time-max", 10],
            ["--time-num", 5],
        ):
            result = command(
                "local",
                "--clusters",
                ref,
                "--pfile",
                f"{ref}.P",
                "--qfile",
                f"{ref}.Q",
                "--out",
                self.root / "bad",
                *flags,
                success=False,
            )
            self.assertIn("error:", result.stderr)

    def test_one_sample_one_window_one_ancestry_and_empty_windows(self):
        ref = writeClusters(
            self.root, "single", np.array([[255, 255], [0, 255]], np.uint8), np.array([0, 0, 1])
        )
        Path(f"{ref}.Q").write_text("1\n")
        Path(f"{ref}.P").write_text("1\n")
        for mode in ([], ["--viterbi"], ["--fixed-model"]):
            command(
                "local",
                "--clusters",
                ref,
                "--pfile",
                f"{ref}.P",
                "--qfile",
                f"{ref}.Q",
                "--out",
                self.root / "one",
                *mode,
            )
            np.testing.assert_array_equal(np.loadtxt(self.root / "one.path"), 0)
        empty = writeClusters(self.root, "empty", np.full((1, 2), 255, np.uint8), np.array([0, 0]))
        Path(f"{empty}.P").touch()
        command(
            "local",
            "--clusters",
            empty,
            "--pfile",
            f"{empty}.P",
            "--qfile",
            f"{ref}.Q",
            "--out",
            self.root / "empty-result",
        )

    def test_invalid_inputs_preserve_outputs_and_stale_confidence_is_removed(self):
        ref, _, _, P, _ = self.fixture()
        out = self.root / "protected"
        command(
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--fixed-model",
            "--save-posteriors",
            "--out",
            out,
        )
        before = Path(f"{out}.path").read_bytes()
        P[0, 0] = np.nan
        np.savetxt(f"{ref}.P", P)
        r = command(
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--out",
            out,
            success=False,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(Path(f"{out}.path").read_bytes(), before)
        self.assertTrue(Path(f"{out}.prob").exists())
        ref, *_ = self.fixture()
        command(
            "local", "--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--out", out
        )
        self.assertFalse(Path(f"{out}.prob").exists())
        r = command(
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--out",
            ref,
            success=False,
        )
        self.assertIn("conflicts with input", r.stderr)

    def test_sample_identifiers_with_hash_are_preserved(self):
        ref, *_ = self.fixture(N=3)
        Path(f"{ref}.ids").write_text("A#1\nA#2\nB\n")
        _, ids, _, _ = readMetadata(ref)
        np.testing.assert_array_equal(ids, ["A#1", "A#2", "B"])
        Path(f"{ref}.ids").write_text("A\nA\nB\n")
        with self.assertRaisesRegex(ValueError, "unique"):
            readMetadata(ref)

    def test_batch_size_and_native_bounds(self):
        from hapla.local import batchSize

        # Longer regions reduce batch size. Viterbi needs less scratch
        args = Namespace(
            viterbi=False, save_posteriors=False, fixed_model=True, threads=16, buffer_mb=128
        )
        n_long = batchSize(200, 65537, [(0, 65537)], 8, args, decode=True)
        n_split = batchSize(200, 65537, [(0, 32769), (32769, 65537)], 8, args, decode=True)
        self.assertLessEqual(n_long, n_split)
        args_v = Namespace(
            viterbi=True, save_posteriors=False, fixed_model=True, threads=16, buffer_mb=128
        )
        self.assertGreaterEqual(batchSize(200, 65537, [(0, 65537)], 8, args_v, decode=True), n_long)

        # Direct native bounds validation on refineP
        with self.assertRaises(ValueError):
            cy.refineP(np.empty(0), np.empty(0), np.empty(0, np.int64), 2, 0.0)
        with self.assertRaises(ValueError):
            cy.refineP(np.ones(2), np.ones(2), np.array([1, 2], np.int64), 1, 0.0)
        with self.assertRaises(ValueError):
            cy.refineP(np.ones(2), np.ones(2), np.array([0, 2, 1, 2], np.int64), 1, 0.0)
        with self.assertRaises(ValueError):
            cy.normalizeP(np.ones((2, 1)), np.array([0, 2, 1, 2], np.int64))
        with self.assertRaisesRegex(ValueError, "outside"):
            cy.emissions(
                np.array([[2]], np.uint8),
                np.zeros(4),
                np.array([0, 2], np.int64),
                np.ones(1, np.uint8),
                2,
                0,
                1,
            )

    def test_refinement_workspace_with_mixed_priors_and_flat_maps(self):
        from hapla import sharing_cy
        from hapla.local import batchSize

        args = Namespace(
            regularized=False,
            iter=1,
            tole=0,
            viterbi=False,
            fixed_model=False,
            threads=sharing_cy.maxThreads(),
        )
        region = cy.refineRegion

        def check(z, *params):
            region(z, *params)
            buf = z if z.base is None else z.base
            used = buf.nbytes + sum(a.nbytes for a in params[-1].values())
            self.assertLessEqual(used, args.buffer_mb * 1024**2)

        # Reuse across ordinary, flat and mixed-prior chains, including a short tail
        K = 5
        for W, H, mb in ((32, 160, 1), (1024, 64, 1), (5000, 350, 16), (513, 3500, 10)):
            args.buffer_mb = mb
            regions = [(0, 512), (512, W)] if W == 513 else [(0, W)]
            n = batchSize(H, W, regions, K, args)
            c, p = np.arange(W + 1, dtype=np.int64), np.ones(W * K)
            Z, use = np.zeros((W, H), np.uint8), np.ones(W, np.uint8)
            Q = np.full((H // 2, K), 1 / K)
            if W in (32, 5000):
                Q[5:] = np.eye(K)[0]
            dist = [np.full(W, 1e-4), np.zeros(W)] if W == 1024 else [np.full(W, 1e-4)]
            data = [(Z, c, use, regions, n)] * len(dist)
            with patch.object(cy, "refineRegion", check), redirect_stdout(StringIO()):
                refine(data, [p] * len(dist), Q, 0.1, args, dist)

    def test_subnormal_refineP_mapScore_underflow_empty_map_and_plist_norm(self):
        # Subnormal total posterior counts in refineP must stay finite in [0, 1]
        sub = cy.refineP(
            np.full(4, 0.5), np.array([1e-315, 0.5, 0.0, 0.5]), np.array([0, 2], np.int64), 2, 0.0
        )
        np.testing.assert_allclose(sub, [1.0, 0.5, 0.0, 0.5])

        # Default unregularized Baum-Welch over a 160-window 0-cM coldspot stays finite
        W, N_samp, K = 160, 2, 2
        Z0 = np.zeros((W, 2 * N_samp), dtype=np.uint8)
        c0 = np.arange(0, 2 * W + 1, 2, dtype=np.int64)
        use0 = np.ones(W, dtype=np.uint8)
        P0 = np.tile(np.array([[0.01, 0.99], [0.99, 0.01]]), (W, 1)).ravel()
        Q0 = np.full((N_samp, K), 0.5)
        args0 = Namespace(regularized=False, p_prior=10.0, q_prior=10.0, iter=3, tole=0.0)
        pp, qq, info = refine([(Z0, c0, use0, [(0, W)], 4)], [P0], Q0, 10.0, args0, [np.zeros(W)])
        self.assertTrue(np.all(np.isfinite(pp[0])) and np.all(np.isfinite(qq)))
        self.assertTrue(np.all(np.diff([h["objective"] for h in info["history"]]) >= -1e-9))

        # mapScore must fall back to log space when s * q[k] underflows to 0.0
        for K_m in (2, 3, 9):
            Wm = 51
            cm = np.arange(0, 2 * Wm + 1, 2, dtype=np.int64)
            Zm = np.zeros((1, Wm), dtype=np.uint8)
            um = np.ones(Wm, dtype=np.uint8)
            Pm = np.zeros((Wm, 2, K_m))
            Pm[0, 0, 0] = 1.0
            Pm[0, 1, 1:] = 1.0
            Pm[1:, 0, 0] = 1e-10
            Pm[1:, 1, 0] = 1.0 - 1e-10
            Pm[1:, 0, 1:] = 1.0
            Qm = np.zeros((1, K_m))
            Qm[0, 0] = 1.0 - (K_m - 1) * 1e-200
            Qm[0, 1:] = 1e-200
            dm = np.full(Wm, 1e-200)
            dm[0] = 0.0
            got = cy.mapScore(Zm, Pm.ravel(), cm, um, Qm, dm, 1.0)
            table = cy.emissionTable(Pm.ravel(), cm, K_m)
            E = cy.emissions(Zm, table, cm, um, K_m, 0, Wm)
            ref_ll = cy.posterior(E, Qm, 1.0, score=True, dist=dm)[2]
            np.testing.assert_allclose(got, ref_ll, rtol=1e-12, atol=1e-10)
            # Also verify min-subnormal distance with balanced Q
            Qb = np.full((1, K_m), 1.0 / K_m)
            ds = np.full(Wm, 5e-324)
            ds[0] = 0.0
            got_s = cy.mapScore(Zm, Pm.ravel(), cm, um, Qb, ds, 1.0)
            ref_s = cy.posterior(E, Qb, 1.0, score=True, dist=ds)[2]
            np.testing.assert_allclose(got_s, ref_s, rtol=1e-12, atol=1e-10)

        # Empty --map "" must be rejected, and normalized .plist paths must resolve ".."
        ref, Z, c, P, _ = self.fixture(N=4, W=8)
        res = command(
            "local",
            "--clusters",
            ref,
            "--pfile",
            f"{ref}.P",
            "--qfile",
            f"{ref}.Q",
            "--map",
            "",
            "--out",
            self.root / "badmap",
            success=False,
        )
        self.assertIn("must not be empty", res.stderr)
        a = writeClusters(self.root, "pl_a", Z[:4], c[:5])
        b = writeClusters(self.root, "pl_b", Z[4:], c[4:] - c[4])
        np.savetxt(f"{a}.P", P[: c[4]])
        np.savetxt(f"{b}.P", P[c[4] :])
        trav = self.root / "no_such_dir" / ".." / "pl_out"
        command(
            "local",
            "--clusters",
            a,
            b,
            "--pfile",
            f"{a}.P",
            f"{b}.P",
            "--qfile",
            f"{ref}.Q",
            "--fixed-model",
            "--out",
            trav,
        )
        self.assertFalse((self.root / "no_such_dir").exists())
        plist = (self.root / "pl_out.plist").read_text().splitlines()
        self.assertEqual(len(plist), 2)
        for line in plist:
            self.assertNotIn("no_such_dir", line)
            self.assertTrue(Path(line).is_file())

        # Ka == 1 overflowed shift_sum and negative normalizeP entries must raise ValueError
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            cy.posterior(np.array([[[-1e308], [-1e308]]]), np.array([[1.0]]), 0.1)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            cy.normalizeP(np.array([[2.0], [-1.0]]), np.array([0, 2], np.int64))

        # Empty --date-samples "" must be rejected with and without --dating
        for extra in ((), ("--dating", "--map", str(self.root / "missing.map"))):
            res = command(
                "local",
                "--clusters",
                ref,
                "--pfile",
                f"{ref}.P",
                "--qfile",
                f"{ref}.Q",
                "--date-samples",
                "",
                *extra,
                "--out",
                self.root / "baddate",
                success=False,
            )
            self.assertIn("must not be empty", res.stderr)

        # scaleTable(P=...) with subnormal probabilities must stay finite without 0 * inf -> NaN
        sub_p = np.array([1e-315, 0.0, 0.5e-315, 1e-315], dtype=np.float64)
        scaled = cy.scaleTable(
            np.zeros(4, dtype=np.float64), np.array([0, 2], np.int64), np.full((3, 2), 0.5), P=sub_p
        )
        self.assertIsNotNone(scaled)
        self.assertTrue(np.all(np.isfinite(scaled[:, :2])))
        np.testing.assert_allclose(scaled[0, :2], [1.0, 0.0])
        np.testing.assert_allclose(scaled[1, :2], [0.5, 1.0])

        # _Brent must reject a zero parabolic step and fall back to golden section
        from hapla.dating import _Brent

        opt = _Brent(0.0, 10.0, [(5.0, 1.0), (3.0, 0.0), (7.0, 0.0)], -5.0, -5.0)
        prop = opt.proposal()
        self.assertIsNotNone(prop)
        self.assertGreaterEqual(abs(prop - 5.0), 5e-4)
