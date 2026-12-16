"""bench_tests.py - unit tests for the parts of the benchmark where silent errors hide.
Run:  python bench_tests.py   (CPU, seconds; exits non-zero on failure)"""
import numpy as np
from bench_common import (macro_f1, cohen_kappa, sample_gold, boot_ci_diff, class_weights, n_steps, _group_index)


def test_metrics_match_sklearn():
    from sklearn.metrics import f1_score, cohen_kappa_score
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 5, 300); p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 5, 300))
        assert abs(macro_f1(y, p) - f1_score(y, p, average="macro", labels=range(5), zero_division=0)) < 1e-9
        assert abs(cohen_kappa(y, p) - cohen_kappa_score(y, p)) < 1e-9
    # class absent from both y and p counts as F1 0 (same convention as the paper: labels=range(5))
    y = np.array([0, 0, 1, 1]); p = y.copy()
    assert abs(macro_f1(y, p) - 0.4) < 1e-9


def test_sample_gold_ecg():
    rng = np.random.default_rng(1)
    y = rng.choice(5, 5000, p=[.45, .2, .16, .13, .06]); g = np.arange(5000)
    for N in (50, 200, 1000):
        i = sample_gold("ecg", y, g, N, seed=3)
        assert len(i) == N, (N, len(i)); assert len(np.unique(i)) == N
        assert (np.bincount(y[i], minlength=5) >= 1).all()
        assert np.array_equal(i, sample_gold("ecg", y, g, N, seed=3))          # seeded
        assert not np.array_equal(i, sample_gold("ecg", y, g, N, seed=4))
    assert len(sample_gold("ecg", y, g, 0, 0)) == 5000


def test_sample_gold_sleep_whole_nights():
    g = np.repeat(np.arange(40), 100); y = np.random.default_rng(2).integers(0, 5, 4000)
    i = sample_gold("sleep", y, g, 8, seed=0)
    subs = np.unique(g[i]); assert len(subs) == 8
    for s in subs:                                                             # whole nights only
        assert (g[i] == s).sum() == 100


def test_boot_ci():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 5, 600); g = np.repeat(np.arange(60), 10)
    p = np.where(rng.random(600) < .7, y, rng.integers(0, 5, 600))
    lo, hi = boot_ci_diff(y, g, [p], [p], "macro_f1", nboot=200)
    assert lo == 0 and hi == 0                                                 # identical -> 0 exactly
    worse = np.where(rng.random(600) < .5, p, rng.integers(0, 5, 600))
    lo, hi = boot_ci_diff(y, g, [p], [worse], "macro_f1", nboot=300)
    assert lo > 0, (lo, hi)                                                    # clearly better -> CI > 0
    idx = _group_index(g); assert sum(len(a) for a in idx) == 600 and len(idx) == 60


def test_class_weights_and_steps():
    w = class_weights(np.array([0] * 990 + [1] * 10))
    assert abs(w.sum() - 5) < 1e-9 and w[1] > w[0]
    assert np.isfinite(class_weights(np.array([0, 0, 0]))).all()             # absent classes floored
    assert n_steps(50, "ecg") == 300 and n_steps(17084, "ecg") == 5340
    assert n_steps(10 ** 7, "ecg") == 6000 and n_steps(10 ** 7, "ecg", stage2=True) == 3000


def test_calibration_vectorized_matches_and_is_fast():
    """Regression: per-item calibrate() recomputed set(ref) every call and hung on 340k epochs."""
    import time
    from signal_findings import FindingDetector
    keys = ["delta", "theta", "binary"]
    rng = np.random.default_rng(7)
    FE = np.c_[rng.random(4000), rng.random(4000), rng.integers(0, 2, 4000)].astype(np.float32)
    det = FindingDetector("sleep", "classical").fit_raw([dict(zip(keys, r)) for r in FE[:2000]])
    PM = det.calibrate_matrix(FE, keys)
    for i in (0, 1999, 3999):
        d = det.calibrate(dict(zip(keys, FE[i])))
        assert all(abs(d[k] - PM[i, j]) < 1e-12 for j, k in enumerate(keys))
    assert set(np.unique(PM[:, 2])) <= {0.0, 1.0}                              # binary passes through
    big = rng.random((340000, 7)); kk = [f"k{j}" for j in range(7)]
    det2 = FindingDetector("sleep", "classical").fit_raw([dict(zip(kk, r)) for r in big[:170000]])
    t = time.time(); det2.calibrate_matrix(big, kk); assert time.time() - t < 10, time.time() - t


if __name__ == "__main__":
    import sys
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn(); print(f"PASS {name}")
            except Exception as e:
                fails += 1; print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
