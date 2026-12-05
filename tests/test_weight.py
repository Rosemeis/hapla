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
        part, q, names = subset(data, Q, list(ids), 10, 1, args)
        self.assertEqual(names, list(ids[pick]))
        np.testing.assert_array_equal(part[0][0], Z[:, (2 * pick[:, None] + [0, 1]).ravel()])
        with redirect_stdout(StringIO()):
            dates = [fit(part, [p], q, [["1"]], names, [d], args, self.root)]
            args.date_samples = sub
            dates.append(fit(data, [p], Q, [["1"]], ids, [d], args, self.root))
        self.assertEqual(dates[0]["samples"], 10)
        self.assertEqual(dates[0]["generations"], dates[1]["generations"])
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
            runs[threads] = [Path(f"{out}{s}").read_bytes() for s in (".path", ".P", ".Q")]
        self.assertEqual(runs[1], runs[4])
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
        # A fixed weight still dates a refined model; constant alphas keep the paper model
        command("local", *opts, "--map", g, "--emission-weight", 1, "--out", self.root / "one")
        log = readLog(self.root / "one")
        self.assertEqual(float(log["Pilot generations"]), weight.PILOT)
        self.assertIn("regularized", log["Mode"])
        command("local", *opts, "--alpha-ensemble", "--out", self.root / "paper")
        log = readLog(self.root / "paper")
        self.assertEqual(float(log["Emission weight"]), 1.0)
        self.assertIn("regularized", log["Mode"])
        self.assertFalse(Path(f"{self.root / 'paper'}.date").exists())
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


if __name__ == "__main__":
    unittest.main()
