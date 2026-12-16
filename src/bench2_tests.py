"""bench2_tests.py - unit tests for the bench2 additions (run first in the prep job; ~30 s on CPU)."""
import numpy as np


def test_qwk_balacc_match_sklearn():
    from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score
    from bench_common import qwk, bal_acc, macro_f1
    rng = np.random.default_rng(0)
    for _ in range(5):
        y = rng.integers(0, 7, 400); p = np.where(rng.random(400) < .5, y, rng.integers(0, 7, 400))
        assert abs(qwk(y, p, 7) - cohen_kappa_score(y, p, weights="quadratic", labels=range(7))) < 1e-9
        yb, pb = (y == 3).astype(int), (p == 3).astype(int)
        assert abs(bal_acc(yb, pb, 2) - balanced_accuracy_score(yb, pb)) < 1e-9
        assert 0 <= macro_f1(y, p, 7) <= 1


def test_sample_gold_7_classes():
    from bench_common import sample_gold
    y = np.random.default_rng(1).choice(7, 3000, p=[.03, .05, .11, .01, .11, .67, .02])
    idx = sample_gold("skin", y, np.arange(3000), 50, 0)
    assert len(idx) == 50 and len(np.unique(idx)) == 50 and len(np.unique(y[idx])) == 7


def test_gce_loss():
    import torch
    from bench_common import gce_loss
    y = torch.tensor([0, 1, 2])
    good = torch.tensor([[9., 0, 0], [0, 9., 0], [0, 0, 9.]]); bad = -good
    assert gce_loss(good, y) < 0.01 and gce_loss(bad, y) > 1.3
    assert gce_loss(bad, y) <= 1 / 0.7 + 1e-6                        # bounded loss (noise robustness)


def test_image_models_and_input():
    import torch
    from bench_common import build_model, to_input, param_groups
    x = (np.random.default_rng(2).random((2, 64, 64, 3)) * 255).astype(np.uint8)
    for arm, task, k in (("r18_224", "dr", 5), ("cnx_512", "skin", 7)):
        m = build_model(task, arm, ckpt_dir="random")
        t = to_input(task, arm, x, "cpu", train=True)
        r = int(arm.split("_")[1])
        assert tuple(t.shape) == (2, 3, r, r) and abs(float(t.mean())) < 3
        with torch.no_grad():
            assert tuple(m.eval()(t).shape) == (2, k)
        assert param_groups(m, arm)[0]["weight_decay"] == 0.05


def test_rows_view():
    from bench2_run import Rows
    X = np.arange(50).reshape(10, 5); R = Rows(X, [7, 2, 9])
    assert len(R) == 3 and (R[np.array([0, 2])] == X[[7, 9]]).all() and (R[0:2] == X[[7, 2]]).all()


def test_hmm_smoothing_helps_on_structured_nights():
    from sleep_hmm import smooth_hard, smooth_soft, AASM_TRANS
    assert np.allclose(AASM_TRANS.sum(1), 1)
    rng = np.random.default_rng(3)
    true = np.repeat([0, 1, 2, 3, 2, 4, 2, 0], [30, 5, 50, 40, 30, 25, 40, 20]); g = np.zeros(len(true), int)
    noisy = np.where(rng.random(len(true)) < .55, true, rng.integers(0, 5, len(true)))
    assert (smooth_hard(noisy, g) == true).mean() > (noisy == true).mean() + 0.1
    P = np.full((len(true), 5), .1); P[np.arange(len(true)), noisy] = .6
    assert (smooth_soft(P, g) == true).mean() > (noisy == true).mean()


def test_ecg_v2_synthetic():
    from ecg_v2 import _synthetic, ecg_v2_features, findings_v2, ecg_rule_v2, SUPER, FEATURE_NAMES
    want = {"normal": "NORM", "avb1": "CD", "qwave": "MI", "tinv": "STTC"}
    for kind, w in want.items():
        f = ecg_v2_features(_synthetic(kind))
        assert len(f) == len(FEATURE_NAMES)
        assert SUPER[ecg_rule_v2(findings_v2(f))[0]] == w, kind
    f = ecg_v2_features(np.zeros((5000, 12)))                          # flat line -> NaN, rule -> NORM, no crash
    assert SUPER[ecg_rule_v2(findings_v2(f))[0]] == "NORM"


def test_ecg_v2_sex_specific_thresholds():
    from ecg_v2 import findings_v2, FEATURE_NAMES
    f = {k: 0.0 for k in FEATURE_NAMES}; f.update(qrs=90.0, cornell=2.4, sokolow=2.0)
    assert findings_v2(f, sex=1)["lvh"] and not findings_v2(f, sex=0)["lvh"]   # Cornell 2.0 (F) vs 2.8 (M)


if __name__ == "__main__":
    import sys, time
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            try:
                fn(); print(f"[ok]   {name} ({time.time() - t:.1f}s)")
            except Exception as e:
                fails += 1; print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
