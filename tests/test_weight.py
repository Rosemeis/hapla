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
        p = np.exp(x.T.ravel())
        p = np.column_stack((p / (1 + p), 1 / (1 + p))).ravel()
        z = np.tile(np.arange(H, dtype=np.uint8), (W, 1)).T.copy()
        D = np.zeros((H, W), np.uint8)
        data = [(None, c, np.ones(W, np.uint8), [(0, W)], H)]
        t, runs, rho1 = weight.tau([(z, p, D)], data, 2, L)
        self.assertEqual(runs, H)
        self.assertAlmostEqual(rho1, phi, delta=0.03)
        self.assertAlmostEqual(t, (1 + phi) / (1 - phi), delta=0.3)
        # Runs shorter than three horizons are skipped and leave the weight at one
        self.assertEqual(weight.tau([(z, p, D)], data, 2, W)[:2], (1.0, 0))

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
        args.__dict__.update(fixed_model=False, save_posteriors=False)
        args.__dict__.update(buffer_mb=256, threads=1)
        pick = weight.spread(N, 10)
        self.assertEqual(pick.tolist(), [0, 4, 8, 13, 17, 21, 26, 30, 34, 39])
        sub = self.root / "sub.txt"
        sub.write_text("\n".join(ids[pick]) + "\n")
        part = subset(data, pick, Q.shape[1], args)
        np.testing.assert_array_equal(part[0][0], Z[:, (2 * pick[:, None] + [0, 1]).ravel()])
        with redirect_stdout(StringIO()):
            dates = [fit(part, [p], Q[pick], [["1"]], ids[pick], [d], args, self.root)]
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
        ref, _ = self.fixture()
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q", "--time", 20]
        command("local", *opts, "--emission-weight", 1, "--out", self.root / "plain")
        self.assertNotIn("Contributing chromosomes", readLog(self.root / "plain"))
        runs = []
        for threads in (1, 4):
            out = self.root / f"auto{threads}"
            command("local", *opts, "--emission-weight", "auto", "--threads", threads, "--out", out)
            self.assertEqual(readLog(out)["Contributing chromosomes"], "2/2")
            log = out.with_suffix(".log").read_text()
            table = log.split("Chromosome ", 1)[1].split("\n\n", 1)[0]
            runs.append([table] + [out.with_suffix(s).read_bytes() for s in (".path", ".P", ".Q")])
        self.assertEqual(runs[0], runs[1])
        w = float(readLog(self.root / "auto1")["Emission weight"])
        self.assertTrue(0.05 < w < 0.3, w)
        switches = {}
        for name in ("plain", "auto1"):
            path = np.loadtxt(f"{self.root / name}.path")[:32]  # unadmixed individuals
            switches[name] = int(np.count_nonzero(np.diff(path, axis=1)))
        self.assertLess(switches["auto1"], switches["plain"] / 2)

    def test_chromosome_weights_use_shared_lag_and_skip_short_chains(self):
        ref, _ = self.fixture()
        # Keep a short tail on X and group the two chains labelled 1 and chr1
        win = ref.with_suffix(".win")
        rows = win.read_text().replace("\n2 ", "\nchr1 ").splitlines()
        rows[-30:] = [r.replace("chr1", "chrX") for r in rows[-30:]]
        win.write_text("\n".join(rows) + "\n")
        out = self.root / "auto"
        opts = ["--clusters", ref, "--pfile", f"{ref}.P", "--qfile", f"{ref}.Q"]
        res = command("local", *opts, "--time", 20, "--out", out)
        self.assertEqual(res.stdout.count("Only chromosome 1"), 1)
        log = readLog(out)
        self.assertEqual(log["Contributing chromosomes"], "1/2")
        table = out.with_suffix(".log").read_text().split("Chromosome ", 1)[1]
        a, b = table.splitlines()[1:3]
        name, runs, obs, w = a.split()
        self.assertEqual((name, runs), ("1", log["Runs"].split()[-1]))
        self.assertGreater(int(obs.replace(",", "")), 0)
        self.assertEqual(w, f"{float(log['Emission weight']):.4f}")
        self.assertEqual(b.split(), ["X", "0", "0", "NA"])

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
        self.assertEqual(log["Converged"], "yes")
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
        flags = ["--dating", "--regularized", "--match", "--emission-weight", "auto"]
        base = self.root / "default"
        command("local", *opts, "--map", g, "--out", base)
        self.assertEqual(readLog(base)["Matching"], "yes")
        # Matching only affects the final decode
        for name, extra, match in (("explicit", flags, "yes"), ("unmatched", ["--no-match"], "no")):
            out = self.root / name
            command("local", *opts, "--map", g, *extra, "--out", out)
            self.assertEqual(readLog(out)["Matching"], match)
            sfx = (".P", ".Q", ".date") + ((".path",) if match == "yes" else ())
            for s in sfx:
                self.assertEqual(base.with_suffix(s).read_bytes(), out.with_suffix(s).read_bytes())
        # Without a map, dating uses the 1 cM/Mb physical proxy
        command("local", *opts, "--out", self.root / "proxy")
        log = readLog(self.root / "proxy")
        self.assertEqual(log["Distance unit"], "Morgans (1 cM/Mb)")
        self.assertTrue(Path(f"{self.root / 'proxy'}.date").exists())
        # A fixed weight still dates a refined model. Constant alpha skips dating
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

    def test_run_mean_centering_preserves_ld_and_matches_fft_reference(self):
        rng = np.random.default_rng(7)
        H, W, L = 40, 3000, 60
        C = 4
        c = np.arange(0, C * W + 1, C, dtype=np.int64)
        P1 = np.array([[0.45, 0.05], [0.45, 0.05], [0.05, 0.45], [0.05, 0.45]])
        p = np.tile(P1, (W, 1)).ravel()
        z_ind = np.empty((H, W), dtype=np.uint8)
        z_ld = np.empty((H, W), dtype=np.uint8)
        for h in range(H):
            z_ind[h] = rng.choice(C, size=W, p=P1[:, 0])
            odd = stretches(rng, W, 0.8, 0.15)
            z_ld[h] = np.where(odd, rng.integers(2, 4, W), rng.integers(0, 2, W))
        D = np.zeros((H, W), dtype=np.uint8)
        data = [(None, c, np.ones(W, np.uint8), [(0, W)], H)]

        t_ind, _, rho1_ind = weight.tau([(z_ind, p, D)], data, 2, L)
        self.assertAlmostEqual(t_ind, 1.0, delta=0.25)
        self.assertAlmostEqual(rho1_ind, 0.0, delta=0.05)

        t_ld, _, rho1_ld = weight.tau([(z_ld, p, D)], data, 2, L)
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
        a_ns = SimpleNamespace(iter=5, threads=1)
        # A long file split into short chains cannot supply a run, even at the minimum lag
        short = [(Z, c, data[0][2], [(0, 40), (40, 80), (80, W)], H)]
        with redirect_stdout(StringIO()):
            ew, info, last = weight.estimate(short, Q, 20.0, [d], a_ns, 60, None, [["1", "2", "3"]])
        self.assertEqual((ew, info["runs"], last), (1.0, [0], None))
        self.assertEqual(info["contributing_chromosomes"], "0/3")
        self.assertEqual(info["chromosome_weights"], [(s, 0, 0, None) for s in "123"])

        with redirect_stdout(StringIO()):
            ew, info, _ = weight.estimate(
                data, Q, 20.0, [d], a_ns, 60, lambda w, it: ([p], Q, True)
            )
        self.assertEqual(info["max_lag"], 30)
        self.assertTrue(0.05 < ew < 0.5, ew)
        self.assertNotIn("chromosome_weights", info)

        # A failed second round keeps the first round's lag and chromosome evidence
        z, D = Z.T.copy(), np.zeros((H, W), np.uint8)
        z[0, 0] = 255
        good = z, p, D
        flat = z, np.full_like(p, 0.25), D
        chroms = [["1"], ["2"], ["chr1"]]
        with (
            patch.object(weight, "calls", side_effect=[[good, flat, good], [flat] * 3]),
            redirect_stdout(StringIO()),
        ):
            ew, info, _ = weight.estimate(
                data * 3, Q, 20.0, [d] * 3, a_ns, 60, lambda w, it: ([p] * 3, Q, True), chroms
            )
        self.assertEqual(info["max_lag"], 30)
        self.assertEqual(info["weights"], [round(ew, 4)])
        a, b = info["chromosome_weights"]
        self.assertEqual(a[:3], ("1", 2 * H, 2 * (H * W - 1)))
        self.assertEqual(b, ("2", H, H * W - 1, None))
        self.assertAlmostEqual(a[3], 1 / weight.tau([good], data, K, 30)[0])

        # Reuse the converged full fit for dating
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
                save_posteriors=False,
                phase_correct=False,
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

        # Start at 0.5 and converge at 0.25 in the second round
        refine_calls = []
        real_refine = local.refine

        def spyRefine(data, P, Q, rate, args, dist, ew, iters=None, obs=None):
            refine_calls.append((ew, iters))
            return real_refine(data, P, Q, rate, args, dist, ew, iters, obs)

        with (
            patch.object(local, "refine", side_effect=spyRefine),
            patch.object(weight, "tau", return_value=(4.0, 10, 0.5)),
            redirect_stdout(StringIO()),
        ):
            local.main(baseArgs(self.root / "fixed_pt", iter=8))
        self.assertEqual(refine_calls, [(0.5, weight.FIRST), (0.25, None), (0.25, None)])
        self.assertEqual(readLog(self.root / "fixed_pt")["Converged"], "yes")

        # A stable weight after five steps only suffices if EM also converged
        for tole, rounds in ((1e-14, 2), (1.0, 1)):
            refine_calls.clear()
            with (
                patch.object(local, "refine", side_effect=spyRefine),
                patch.object(weight, "tau", return_value=(2.0, 10, 0.5)) as tau,
                redirect_stdout(StringIO()),
            ):
                local.main(baseArgs(self.root / "pilot", iter=8, tole=tole))
            self.assertEqual(tau.call_count, rounds)
            self.assertEqual(refine_calls, [(0.5, weight.FIRST)] + [(0.5, None)] * rounds)

        # No usable runs in round one, revert to 1.0 and refit before dating
        refine_calls.clear()
        with (
            patch.object(local, "refine", side_effect=spyRefine),
            patch.object(weight, "tau", return_value=(1.0, 0, float("nan"))),
            redirect_stdout(StringIO()),
        ):
            local.main(baseArgs(self.root / "no_runs", iter=8))
        self.assertEqual(refine_calls, [(0.5, weight.FIRST), (1.0, None), (1.0, None)])
        self.assertEqual(float(readLog(self.root / "no_runs")["Emission weight"]), 1.0)
        self.assertEqual(readLog(self.root / "no_runs")["Converged"], "no")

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
        table = np.maximum(np.log(P), weight.FLOOR)
        Z = rng.integers(0, 4, (H, W), dtype=np.uint8)
        Z[0, 50] = 255
        D = np.zeros((H, W), dtype=np.uint8)
        D[4:, :] = 1
        use = np.ones(W, dtype=np.uint8)
        use[100] = 0
        data = [(None, c, use, [(0, W)], 2)]
        # Verify both direct SIMD path (L=40) and radix-2 FFT path (L=160 > 128)
        for L in (40, 160):
            t1, r1, rho1 = weight.tau([(Z, P.ravel(), D)], data, K, L, threads=1)
            t4, r4, rho4 = weight.tau([(Z, P.ravel(), D)], data, K, L, threads=4)
            self.assertEqual(r1, r4)
            np.testing.assert_allclose([t1, rho1], [t4, rho4], rtol=1e-12, atol=1e-12)
            self.assertEqual(r1, H)
            # Compare against pure-Python run-mean acov reference
            num_ref, den_ref = np.zeros(L + 1), np.zeros(L + 1)
            for h in range(H):
                a = int(D[h, 0])
                mask = (Z[h] != 255) & use.astype(bool)
                e_run = table[c[:-1][mask] + Z[h, mask]]
                tot = e_run.sum(0)
                tot[a] = -np.inf
                b = int(tot.argmax())
                x = e_run[:, a] - e_run[:, b]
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

        # Constant-LLR runs have zero variance and must fall back cleanly to tau=1.0
        W_c, H_c, K_c, L_c = 120, 4, 2, 20
        c_c = np.arange(0, 2 * W_c + 1, 2, dtype=np.int64)
        P_c = np.tile(np.array([[0.3, 0.7], [0.7, 0.3]]), (W_c, 1)).ravel()
        Z_c = np.zeros((H_c, W_c), dtype=np.uint8)
        D_c = np.zeros((H_c, W_c), dtype=np.uint8)
        data_c = [(None, c_c, np.ones(W_c, np.uint8), [(0, W_c)], H_c)]
        t_c, runs_c, rho_c = weight.tau([(Z_c, P_c, D_c)], data_c, K_c, L_c, threads=1)
        self.assertEqual((t_c, runs_c), (1.0, H_c))
        self.assertTrue(np.isnan(rho_c))


if __name__ == "__main__":
    unittest.main()
