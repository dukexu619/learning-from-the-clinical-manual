"""Unit tests for bench5_text.py (CPU, no data or model needed)."""
import tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import bench5_text as B


class Stats(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(1)
        self.y = r.integers(0, 5, 400); self.g = np.sort(r.integers(0, 60, 400))
        self.g = pd.factorize(self.g)[0]
        self.p = np.where(r.random(400) < 0.6, self.y, r.integers(-1, 5, 400))
        self.q = np.where(r.random(400) < 0.7, self.y, r.integers(0, 5, 400))

    def test_metrics_match_sklearn(self):
        for p in (self.p, self.q):
            c = B.conf(self.y, p)
            self.assertAlmostEqual(B.score(c, "accuracy"), accuracy_score(self.y, p))
            self.assertAlmostEqual(B.score(c, "macro-F1"),
                                   f1_score(self.y, p, average="macro", labels=range(5), zero_division=0))

    def test_groups_sum_to_total(self):
        np.testing.assert_array_equal(B.conf(self.y, self.p, self.g).sum(0), B.conf(self.y, self.p))

    def test_bootstrap_matches_explicit_resampling(self):
        G = self.g.max() + 1; rows = [np.flatnonzero(self.g == k) for k in range(G)]
        w = np.random.default_rng(0).multinomial(G, np.full(G, 1 / G), size=20)
        for metric, f in (("accuracy", accuracy_score),
                          ("macro-F1", lambda y, p: f1_score(y, p, average="macro", labels=range(5), zero_division=0))):
            b = B.bootstrap({"a": B.conf(self.y, self.p, self.g)[None]}, metric, nboot=20)["a"]
            for i in range(20):
                ix = np.concatenate([np.tile(rows[k], w[i, k]) for k in range(G) if w[i, k]])
                self.assertAlmostEqual(b[i], f(self.y[ix], self.p[ix]))

    def test_identical_predictions_give_zero_difference(self):
        c = B.conf(self.y, self.q, self.g)
        b = B.bootstrap({"a": c[None], "b": np.stack([c, c])}, "macro-F1", nboot=50)
        np.testing.assert_allclose(b["a"], b["b"])


class Splits(unittest.TestCase):
    def test_validation_is_disjoint_and_fixed(self):
        tr, va = B.val_split(1000)
        self.assertEqual((len(tr), len(va), len(set(tr) & set(va))), (900, 100, 0))
        np.testing.assert_array_equal(va, B.val_split(1000)[1])

    def test_parsers(self):
        self.assertEqual([B.parse("pubmed", f"LABEL: {r}") for r in B.PM.ROLES], list(range(5)))
        self.assertEqual([B.parse("medabs", f"CLASS: {c}") for c in B.MA.CLASSES], list(range(5)))
        self.assertEqual((B.parse("pubmed", "none"), B.parse("medabs", "none")), (-1, -1))

    def test_pubmed_abstract_sizes(self):
        self.assertEqual(len(np.unique(B.test_groups("pubmed", [""] * 29493))), 2500)
        with self.assertRaises(ValueError):
            B.test_groups("pubmed", [""] * 10)

    def test_clean_task_has_no_shared_or_multi_label_text(self):
        old = B.DATA, B.OUT
        with tempfile.TemporaryDirectory() as d:
            B.DATA = B.OUT = Path(d)
            tr = pd.DataFrame(dict(condition_label=[1, 2, 3, 4, 5, 5], medical_abstract=["a", "b", "C ", "d", "e", "e"]))
            te = pd.DataFrame(dict(condition_label=[2, 3, 1, 4, 4], medical_abstract=["a", "f", "g", "c", "f2"]))
            tr.to_csv(B.DATA / "medical_tc_train.csv", index=False); te.to_csv(B.DATA / "medical_tc_test.csv", index=False)
            y = tr.condition_label.to_numpy() - 1
            pd.DataFrame(dict(idx=range(6), pseudo=[0, 1, 2, -1, 4, 4], real=y)).to_csv(B.OUT / "pool_medabs.csv", index=False)
            c, f = B.load_task("medabs_clean"), B.load_task("medabs")
            pd.DataFrame(dict(idx=range(6), pseudo=0, real=y[::-1])).to_csv(B.OUT / "pool_medabs.csv", index=False)
            with self.assertRaises(ValueError):
                B.load_task("medabs")
        B.DATA, B.OUT = old
        self.assertEqual(c["pool_x"], ["b", "e"]); self.assertEqual(c["test_x"], ["f", "g", "f2"])
        self.assertEqual((len(f["pool_x"]), len(f["test_x"])), (5, 5))


if __name__ == "__main__":
    unittest.main()
