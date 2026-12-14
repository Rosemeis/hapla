"""Emission weight estimated from autocorrelated window evidence."""

__author__ = "Thomas Bøggild"

import unittest
from pathlib import Path

import numpy as np
from helpers import TemporaryTests, command, readLog, writeClusters

from hapla import weight


### Persistent atypical stretches: the evidence indicator has autocorrelation phi^lag
def stretches(rng, n, phi, rate):
    s = np.empty(n, bool)
    s[0] = rng.random() < rate
    for w in range(1, n):
        s[w] = s[w - 1] if rng.random() < phi else rng.random() < rate
    return s


### Pure-Python reference autocovariance of one centred run at lags 0..L
def refAcov(x, L):
    x = x - x.mean()
    m = 1 << (len(x) + L - 1).bit_length()
    f = np.fft.rfft(x, m)
    return np.fft.irfft(f * np.conj(f), m)[: L + 1]


### Pure-Python reference expected per-window LLR under called ancestry a against competitor b
def refExpectedLLR(p, table, c, K, beg, end, a, b):
    lo, hi = int(c[beg]), int(c[end])
    if hi == lo:
        return np.zeros(end - beg)
    P = p.reshape(-1, K)[lo:hi]
    L = table.reshape(-1, K)[lo:hi]
    cs = np.empty(hi - lo + 1)
    cs[0] = 0.0
    np.cumsum(P[:, a] * (L[:, a] - L[:, b]), out=cs[1:])
    return np.diff(cs[c[beg : end + 1] - lo])


class Weight(TemporaryTests):
    def test_tau_recovers_ar1_integrated_autocorrelation(self):
        rng = np.random.default_rng(11)
        H, W, L, phi = 40, 3000, 40, 0.5
        x = np.empty((H, W))
        x[:, 0] = rng.normal(size=H)
        for w in range(1, W):
            x[:, w] = phi * x[:, w - 1] + np.sqrt(1 - phi**2) * rng.normal(size=H)
        # One cluster per haplotype and window carries its evidence for ancestry 0 over 1
        c = np.arange(0, H * W + 1, H, dtype=np.int64)
        table = np.zeros(H * W * 2)
        table[0::2] = x.T.ravel()
        z = np.tile(np.arange(H, dtype=np.uint8), (W, 1)).T.copy()
        D = np.zeros((H, W), np.uint8)
        data = [(None, c, np.ones(W, np.uint8), [(0, W)], H)]
        t, runs, rho1 = weight.tau([(z, table, D)], data, 2, L)
        self.assertEqual(runs, H)
        self.assertAlmostEqual(rho1, phi, delta=0.03)
        self.assertAlmostEqual(t, (1 + phi) / (1 - phi), delta=0.3)
        # Runs shorter than three horizons are skipped and leave the weight at one
        self.assertEqual(weight.tau([(z, table, D)], data, 2, W)[:2], (1.0, 0))

    def test_subset_dating_matches_sample_file(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace

        from hapla.dating import fit
        from hapla.local import subset

        rng = np.random.default_rng(3)
        N, W, t, step = 40, 2000, 10, 2.5e-4
        Q = rng.dirichlet([2, 2], N)
        Z = np.empty((W, 2 * N), np.uint8)
        for h in range(2 * N):
            a = np.empty(W, int)
            a[0] = rng.random() > Q[h // 2, 0]
            for w in range(1, W):
                jump = rng.random() < -np.expm1(-t * step)
                a[w] = (rng.random() > Q[h // 2, 0]) if jump else a[w - 1]
            Z[:, h] = 2 * a + rng.integers(0, 2, W)
        p = np.tile([[0.45, 0.05], [0.45, 0.05], [0.05, 0.45], [0.05, 0.45]], (W, 1)).ravel()
        c = np.arange(0, 4 * W + 1, 4, dtype=np.int64)
        d = np.full(W, step)
        d[0] = 0
        data = [(Z, c, np.ones(W, np.uint8), [(0, W)], 16)]
        ids = np.array([f"s{i}" for i in range(N)])
        args = SimpleNamespace(date_samples=None, date_min=1, date_max=500, date_jackknife=False)
        args.__dict__.update(viterbi=False, fixed_model=False, save_posteriors=False)
        args.__dict__.update(buffer_mb=256, threads=1)
        pick = weight.spread(N, 10)
        self.assertEqual(pick.tolist(), [0, 4, 8, 13, 17, 21, 26, 30, 34, 39])
        sub = self.root / "sub.txt"
        sub.write_text("\n".join(ids[pick]) + "\n")
        part, q, names = subset(data, Q, list(ids), 10, args)
        self.assertEqual(names, list(ids[pick]))
        np.testing.assert_array_equal(part[0][0], Z[:, (2 * pick[:, None] + [0, 1]).ravel()])
        with redirect_stdout(StringIO()):
            dates = [fit(part, [p], q, [["1"]], names, [d], args, self.root)]
            args.date_samples = sub
            dates.append(fit(data, [p], Q, [["1"]], ids, [d], args, self.root))
        self.assertEqual(dates[0]["samples"], 10)
        np.testing.assert_allclose(
            dates[0]["generations"], dates[1]["generations"], rtol=1e-12, atol=0
        )
        self.assertTrue(5 < dates[0]["generations"] < 20, dates[0]["generations"])

    def test_horizon_from_window_spacing(self):
        rows = [("1", 25000 * w, 25000 * w + 1000, 0, 1, 2) for w in range(10)]
        self.assertEqual(weight.horizon([weight.gaps(rows, [(0, 10)])]), 60)
        self.assertEqual(weight.horizon([weight.gaps(rows, [(0, 1)])]), 20)

    def fixture(self, seed=7):
        rng = np.random.default_rng(seed)
        N, C, W, K, t, step = 30, 2, 900, 2, 5, 25000
        Q = np.vstack([np.eye(K)[np.arange(16) % K] * 0.998 + 0.001, rng.dirichlet([2, 2], 14)])
        P1 = np.array([[0.45, 0.05], [0.45, 0.05], [0.05, 0.45], [0.05, 0.45]])
        Z = np.empty((C * W, 2 * N), np.uint8)
        for h in range(2 * N):
            q = Q[h // 2]
            for j in range(C):
                a = np.empty(W, int)
                a[0] = rng.random() > q[0]
                for w in range(1, W):
                    jump = rng.random() < -np.expm1(-t * step * 1e-8)
                    a[w] = (rng.random() > q[0]) if jump else a[w - 1]
                odd = stretches(rng, W, 0.8, 0.1)
                own = 2 * a + rng.integers(0, 2, W)
                Z[j * W : (j + 1) * W, h] = np.where(odd, (own + 2) % 4, own)
        c = np.arange(0, 4 * C * W + 1, 4, dtype=np.int64)
        ref = writeClusters(self.root, "input", Z, c)
        rows = "".join(
            f"{1 + w // W} {1 + step * (w % W)} {step * (w % W + 1)} {step - 1} 8 4\n"
            for w in range(C * W)
        )
        Path(f"{ref}.win").write_text("#CHROM START END LENGTH SIZE K\n" + rows)
        np.savetxt(f"{ref}.P", np.tile(P1, (C * W, 1)))
        np.savetxt(f"{ref}.Q", Q)
        g = self.root / "map"
        g.write_text(
            "#CHROM BP CM\n"
            + "".join(f"{j} 1 0\n{j} {step * W} {step * W / 1e6}\n" for j in (1, 2))
        )
        return ref, g

    def test_auto_weight_reduces_spurious_switches_and_is_thread_invariant(self):
        ref, g = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--time", 20]
        opts += ["--regularized"]
        command("local", *opts, "--emission-weight", 1, "--out", self.root / "plain")
        runs = {}
        for threads in (1, 4):
            out = self.root / f"auto{threads}"
            command("local", *opts, "--emission-weight", "auto", "--threads", threads, "--out", out)
            runs[threads] = (
                Path(f"{out}.path").read_bytes(),
                np.loadtxt(f"{out}.P"),
                np.loadtxt(f"{out}.Q"),
            )
        self.assertEqual(runs[1][0], runs[4][0])
        np.testing.assert_allclose(runs[1][1], runs[4][1], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(runs[1][2], runs[4][2], rtol=1e-9, atol=1e-9)
        w = float(readLog(self.root / "auto1")["Emission weight"])
        self.assertTrue(0.05 < w < 0.3, w)
        switches = {}
        for name in ("plain", "auto1"):
            path = np.loadtxt(f"{self.root / name}.path")[:32]  # unadmixed individuals
            switches[name] = int(np.count_nonzero(np.diff(path, axis=1)))
        self.assertLess(switches["auto1"], switches["plain"] / 2)

    def test_auto_weight_dates_refined_model(self):
        ref, g = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--map", g]
        out = self.root / "dated"
        command(
            "local", *opts, "--dating", "--regularized", "--emission-weight", "auto", "--out", out
        )
        log = readLog(out)
        self.assertEqual(float(log["Pilot generations"]), weight.PILOT)
        self.assertIn("regularized", log["Mode"])
        values = Path(f"{out}.date").read_text().splitlines()
        date = dict(zip(values[0].split(), values[1].split()))
        self.assertAlmostEqual(float(log["Generations"]), float(date["generations"]), places=6)
        weights = [float(x) for x in log["Weights"].split(",")]  # fixed-point iteration from INIT
        self.assertLessEqual(len(weights), weight.ROUNDS)
        if len(weights) < weight.ROUNDS:
            self.assertLess(abs(weights[-1] - weights[-2]), weight.TOLERANCE)
        # Stretches have tau = 9 and the fixture is dated 5 generations, unweighted above 100
        self.assertTrue(0.08 < float(log["Emission weight"]) < 0.2)
        self.assertTrue(3 < float(date["generations"]) < 12)
        # With the supplied model fixed, dating and decoding keep the input P/Q
        fixed = self.root / "fixed"
        command(
            "local", *opts, "--dating", "--fixed-model", "--emission-weight", "auto", "--out", fixed
        )
        np.testing.assert_allclose(np.loadtxt(f"{fixed}.Q"), np.loadtxt(f"{ref}.Q"), atol=1e-9)
        self.assertTrue(3 < float(readLog(fixed)["Generations"]) < 12)

    def test_defaults_estimate_weight_date_and_regularize(self):
        ref, g = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q"]
        sfx = (".path", ".P", ".Q", ".date")
        flags = ["--dating", "--regularized", "--emission-weight", "auto"]
        for name, extra in (("default", []), ("explicit", flags)):
            command("local", *opts, "--map", g, *extra, "--out", self.root / name)
        for s in sfx:
            self.assertEqual(
                *(Path(f"{self.root / n}{s}").read_bytes() for n in ("default", "explicit"))
            )
        # Without a map, dating uses the 1 cM/Mb physical proxy
        command("local", *opts, "--out", self.root / "proxy")
        log = readLog(self.root / "proxy")
        self.assertEqual(log["Distance unit"], "Morgans (1 cM/Mb)")
        self.assertTrue(Path(f"{self.root / 'proxy'}.date").exists())
        # A fixed weight still dates a refined model; constant alpha keeps weight 1 without dating
        command("local", *opts, "--map", g, "--emission-weight", 1, "--out", self.root / "one")
        log = readLog(self.root / "one")
        self.assertEqual(float(log["Pilot generations"]), weight.PILOT)
        self.assertIn("regularized", log["Mode"])
        command("local", *opts, "--alpha", 1e-4, "--out", self.root / "const")
        log = readLog(self.root / "const")
        self.assertEqual(float(log["Emission weight"]), 1.0)
        self.assertIn("regularized", log["Mode"])
        self.assertFalse(Path(f"{self.root / 'const'}.date").exists())
        command("local", *opts, "--time", 20, "--no-regularized", "--out", self.root / "plain")
        self.assertNotIn("regularized", readLog(self.root / "plain")["Mode"])

    def test_auto_weight_validation(self):
        ref, g = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q"]
        for flags, message in (
            (["--emission-weight", "a"], "invalid weight value"),
            (["--emission-weight", 0], "--emission-weight must be in (0, 1] or auto"),
            (["--fixed-model", "--medians", "--dating"], "not --medians"),
            (["--fixed-model", "--medians", "--emission-weight", "auto"], "not --medians"),
        ):
            res = command("local", *opts, *flags, "--out", self.root / "bad", success=False)
            self.assertIn(message, res.stderr + res.stdout)

    def test_expected_llr_centering_eliminates_heterogeneity_bias_and_keeps_ld(self):
        rng = np.random.default_rng(7)
        H, W, L = 40, 3000, 60
        phase = np.sin(2 * np.pi * np.arange(W) / 400.0)
        Cw = np.round(17 + 12 * phase).astype(int)
        c = np.r_[0, np.cumsum(Cw)]
        P_list = []
        z_ind = np.empty((H, W), dtype=np.uint8)
        z_ld = np.empty((H, W), dtype=np.uint8)
        for w in range(W):
            C = Cw[w]
            p_anc = rng.dirichlet(np.ones(C))
            p0 = np.clip(rng.dirichlet(np.maximum(1e-3, 6.0 * p_anc)), 1e-5, 1.0)
            p1 = np.clip(rng.dirichlet(np.maximum(1e-3, 6.0 * p_anc)), 1e-5, 1.0)
            p0 /= p0.sum()
            p1 /= p1.sum()
            P_list.append(np.column_stack([p0, p1]))
            z_ind[:, w] = rng.choice(C, size=H, p=p0)
        for h in range(H):
            odd = stretches(rng, W, 0.8, 0.15)
            for w in range(W):
                z_ld[h, w] = rng.choice(Cw[w], p=P_list[w][:, int(odd[w])])
        p = np.vstack(P_list).ravel()
        table = np.maximum(np.log(p), weight.FLOOR)
        D = np.zeros((H, W), dtype=np.uint8)
        data = [(None, c, np.ones(W, np.uint8), [(0, W)], H)]

        # Without expected-LLR centering, smooth C_w shifts inflate tau on independent data
        t_raw, _, _ = weight.tau([(z_ind, table, D)], data, 2, L)
        # Default: tract-mean centring, as without frequencies
        t_mean, _, _ = weight.tau([(z_ind, table, D, p)], data, 2, L)
        self.assertAlmostEqual(t_mean, t_raw, places=12)
        t_cen, _, rho1 = weight.tau([(z_ind, table, D, p)], data, 2, L, centring="expected")
        self.assertGreater(t_raw, 5.0)
        self.assertAlmostEqual(t_cen, 1.0, delta=0.25)
        self.assertAlmostEqual(rho1, 0.0, delta=0.05)

        # True LD stretches are preserved after expected-LLR centering
        t_ld, _, rho1_ld = weight.tau([(z_ld, table, D, p)], data, 2, L, centring="expected")
        self.assertGreater(t_ld, 2.5)
        self.assertGreater(rho1_ld, 0.15)

        # Reference FFT autocovariance matches direct dot products exactly
        x = rng.normal(size=1009)
        x0 = x - x.mean()
        exact = np.array([np.dot(x0[: len(x0) - k], x0[k:]) for k in range(L + 1)])
        np.testing.assert_allclose(refAcov(x, L), exact, rtol=1e-9, atol=1e-9)

    def test_k1_skip_horizon_fallback_first_round_fit_and_subset_modes(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch

        from hapla import local

        # K=1 skips both dating and auto emission weight without logging lag1=nan
        W1, N1, step = 200, 4, 25000
        Z1 = np.zeros((W1, 2 * N1), np.uint8)
        c1 = np.arange(0, 2 * W1 + 1, 2, dtype=np.int64)
        ref1 = writeClusters(self.root, "k1", Z1, c1)
        Path(f"{ref1}.win").write_text(
            "#CHROM START END LENGTH SIZE K\n"
            + "".join(f"1 {1 + step * w} {step * (w + 1)} {step - 1} 8 2\n" for w in range(W1))
        )
        np.savetxt(f"{ref1}.P", np.full((2 * W1, 1), 0.5))
        np.savetxt(f"{ref1}.Q", np.ones((N1, 1)))
        out1 = self.root / "out_k1"
        command(
            "local",
            "--clusters",
            ref1,
            "--pfile",
            f"{ref1}.P",
            "--qfile",
            f"{ref1}.Q",
            "--out",
            out1,
        )
        log1 = Path(f"{out1}.log").read_text()
        self.assertNotIn("Weight estimate:", log1)
        self.assertNotIn("nan", log1.lower())
        self.assertEqual(weight.tau([], [], 1, 20)[:2], (1.0, 0))

        # Adaptive horizon halving recovers weight when all tracts are shorter than 3*L
        rng = np.random.default_rng(19)
        H, W, K = 16, 120, 2
        c = np.arange(0, 4 * W + 1, 4, dtype=np.int64)
        P1 = np.array([[0.45, 0.05], [0.45, 0.05], [0.05, 0.45], [0.05, 0.45]])
        p = np.tile(P1, (W, 1)).ravel()
        Q = np.full((H // 2, K), [0.99, 0.01])
        Z = np.empty((W, H), dtype=np.uint8)
        for h in range(H):
            odd = stretches(rng, W, 0.8, 0.15)
            own = rng.integers(0, 2, W)
            Z[:, h] = np.where(odd, own + 2, own)
        data = [(Z, c, np.ones(W, np.uint8), [(0, W)], H)]
        d = np.full(W, 25000 * 1e-8)
        d[0] = 0.0
        a_ns = SimpleNamespace(iter=5, viterbi=False, threads=1)
        with redirect_stdout(StringIO()):
            ew, info, _ = weight.estimate(data, [p], Q, 20.0, [d], a_ns, 60, lambda w, it: ([p], Q))
        self.assertEqual(info["max_lag"], 30)
        self.assertTrue(0.05 < ew < 0.5, ew)
        self.assertEqual(info["centring"], "mean")
        self.assertTrue(info["converged"])
        a_ex = SimpleNamespace(iter=5, viterbi=False, threads=1, weight_centring="expected")
        with redirect_stdout(StringIO()):
            _, info_ex, _ = weight.estimate(
                data, [p], Q, 20.0, [d], a_ex, 60, lambda w, it: ([p], Q)
            )
        self.assertEqual(info_ex["centring"], "expected")

        # Fixed-point calibration: short first fit at INIT, full fits until the weight settles; the
        # converged fit is reused for dating, then the final fit runs
        ref, g = self.fixture(seed=13)

        def baseArgs(out, **kw):
            opts = dict(
                clusters=[str(ref)],
                filelist=None,
                pfile=[f"{ref}.P"],
                pfilelist=None,
                qfile=f"{ref}.Q",
                map=str(g),
                threads=1,
                buffer_mb=256,
                min_length=None,
                max_length=None,
                quantile=None,
                alpha=None,
                medians=False,
                viterbi=False,
                save_posteriors=False,
                phase_correct=None,
                prefix="chr",
                dating=None,
                time=None,
                date_samples=None,
                date_min=1,
                date_max=500,
                date_jackknife=False,
                regularized=None,
                fixed_model=False,
                iter=10,
                tole=1e-5,
                p_prior=10.0,
                q_prior=10.0,
                emission_weight=None,
                out=str(out),
            )
            opts.update(kw)
            return SimpleNamespace(**opts)

        # Programmatic int emission_weight is accepted while bool is rejected
        a_ok = baseArgs(self.root / "int_w", emission_weight=1)
        local.checkArgs(a_ok)
        self.assertIsInstance(a_ok.emission_weight, float)
        with self.assertRaisesRegex(ValueError, "emission-weight"):
            local.checkArgs(baseArgs(self.root / "bool_w", emission_weight=True))

        # Round 1 runs FIRST=5 iterations at INIT, round 2 (full) converges at 1/tau = 0.25 and is reused
        # for dating, then the final fit
        refine_calls = []
        real_refine = local.refine

        def spyRefine(data_in, P_in, Q_in, rates_in, args_in, dist_in=None, ew_in=None, iters=None):
            refine_calls.append((ew_in, iters))
            return real_refine(data_in, P_in, Q_in, rates_in, args_in, dist_in, ew_in, iters)

        with (
            patch.object(local, "refine", side_effect=spyRefine),
            patch.object(weight, "tau", return_value=(4.0, 10, 0.5)),
            redirect_stdout(StringIO()),
        ):
            local.main(baseArgs(self.root / "fixed_point", iter=8))
        self.assertEqual(refine_calls, [(weight.INIT, weight.FIRST), (0.25, None), (0.25, None)])

        # If round 1 finds no usable runs, the weight falls back to 1.0 and a full fit runs before dating
        refine_calls.clear()
        with (
            patch.object(local, "refine", side_effect=spyRefine),
            patch.object(weight, "tau", return_value=(1.0, 0, float("nan"))),
            redirect_stdout(StringIO()),
        ):
            local.main(baseArgs(self.root / "no_runs", iter=8))
        self.assertEqual(refine_calls, [(weight.INIT, weight.FIRST), (1.0, None), (1.0, None)])
        self.assertEqual(float(readLog(self.root / "no_runs")["Emission weight"]), 1.0)

        # Subsetting messaging and --date-samples still subsetting weight estimation
        sub_file = self.root / "dsub.txt"
        sub_file.write_text("s0\ns1\ns2\ns3\ns4\ns5\ns6\ns7\ns8\ns9\n")
        for label, extra, expected in (
            ("w_only", dict(time=20.0), "Emission weight from 10 of 30 samples."),
            ("d_only", dict(emission_weight=0.5), "Date from 10 of 30 samples."),
            ("d_file", dict(date_samples=str(sub_file)), "Emission weight from 10 of 30 samples."),
        ):
            buf = StringIO()
            with patch.object(weight, "SUBSET", 10), redirect_stdout(buf):
                local.main(baseArgs(self.root / label, iter=2, **extra))
            self.assertIn(expected, buf.getvalue())

    def test_tau_region_direct_fft_and_thread_invariance(self):
        rng = np.random.default_rng(77)
        W, H, K = 700, 8, 3
        c = np.arange(0, 4 * W + 1, 4, dtype=np.int64)
        P = np.vstack([rng.dirichlet(np.ones(4), K).T for _ in range(W)]).astype(np.float64)
        table = np.maximum(np.log(np.maximum(P, 1e-300)), weight.FLOOR).ravel()
        Z = rng.integers(0, 4, (H, W), dtype=np.uint8)
        Z[0, 50] = 255
        D = np.zeros((H, W), dtype=np.uint8)
        D[4:, :] = 1
        use = np.ones(W, dtype=np.uint8)
        use[100] = 0
        data = [(None, c, use, [(0, W)], 2)]
        # Verify both direct SIMD path (L=40) and radix-2 FFT path (L=160 > 128)
        for L, centring in ((40, "expected"), (160, "expected"), (40, "mean"), (160, "mean")):
            t1, r1, rho1 = weight.tau([(Z, table, D, P.ravel())], data, K, L, 1, centring)
            t4, r4, rho4 = weight.tau([(Z, table, D, P.ravel())], data, K, L, 4, centring)
            self.assertEqual(r1, r4)
            np.testing.assert_allclose([t1, rho1], [t4, rho4], rtol=1e-12, atol=1e-12)
            self.assertEqual(r1, H)
            # Compare against pure-Python acov (+ expectedLLR reference when requested)
            num_ref, den_ref = np.zeros(L + 1), np.zeros(L + 1)
            tbl = table.reshape(-1, K)
            for h in range(H):
                a = int(D[h, 0])
                mask = (Z[h] != 255) & use.astype(bool)
                e_run = tbl[c[:-1][mask] + Z[h, mask]]
                tot = e_run.sum(0)
                tot[a] = -np.inf
                b = int(tot.argmax())
                mu = (
                    refExpectedLLR(P.ravel(), table, c, K, 0, W, a, b)
                    if centring == "expected"
                    else np.zeros(W)
                )
                x = e_run[:, a] - e_run[:, b] - mu[mask]
                num_ref += refAcov(x, L)
                den_ref += len(x) - np.arange(L + 1)
            rho_ref = num_ref / den_ref
            rho_ref /= rho_ref[0]
            t_ref = 1.0
            for k in range(1, L // 2 + 1):
                pair = rho_ref[2 * k - 1] + rho_ref[2 * k]
                if pair <= 0:
                    break
                t_ref += 2 * pair
            np.testing.assert_allclose(t1, t_ref, rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(rho1, float(rho_ref[1]), rtol=1e-8, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
