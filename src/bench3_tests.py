"""bench3_tests.py - unit tests for the bench3 additions (run first in the prep job)."""
import os, tempfile
import numpy as np


def _beats(times, fs=500, sec=10, p_wave=True, wide=()):
    from ecg_v2 import LEADS
    t = np.arange(sec * fs) / fs; sig = np.zeros((len(t), 12)); rng = np.random.default_rng(0)
    for li in range(12):
        g = 1.0 if li not in (3, 6) else -0.6
        for k, b in enumerate(times):
            w = 0.03 if k in wide else 0.012
            if p_wave:
                sig[:, li] += 0.12 * np.exp(-((t - (b - 0.16)) / 0.02) ** 2)
            sig[:, li] += g * np.exp(-((t - b) / w) ** 2) + 0.25 * np.sign(g) * np.exp(-((t - (b + 0.28)) / 0.05) ** 2)
    return sig + 0.01 * rng.standard_normal(sig.shape)


def test_rhythm_rules():
    import ecg_v2 as E
    reg = E.ecg_rhythm_features(_beats(np.arange(0.5, 9.5, 0.857)))
    assert not any(E.rhythm_rules(reg).values()), E.rhythm_rules(reg)
    rr = np.random.default_rng(1).uniform(0.45, 1.1, 14); af_t = 0.5 + np.cumsum(rr); af_t = af_t[af_t < 9.4]
    af = E.ecg_rhythm_features(_beats(af_t, p_wave=False))
    assert E.rhythm_rules(af)["AFIB"], af
    slow = E.ecg_rhythm_features(_beats(np.arange(0.5, 9.5, 1.2)))
    assert E.rhythm_rules(slow)["SBRAD"]
    t = list(np.arange(0.5, 9.5, 0.857)); t[5] = t[4] + 0.45
    pvc = E.ecg_rhythm_features(_beats(np.array(t), wide=(5,)))
    assert E.rhythm_rules(pvc)["PVC"], pvc


def test_dose_response_groups():
    import ecg_v2 as E
    f = E.ecg_v2_features(E._synthetic("qwave"))
    allk = [k for _, ks in E.CRITERION_GROUPS for k in ks]
    assert E.SUPER[E.rule_with_groups(f, allk)] == "MI"
    assert E.SUPER[E.rule_with_groups(f, E.CRITERION_GROUPS[0][1])] != "MI"     # v1 scope has no Q-wave criterion


def test_sleep_mm():
    import sleep_mm
    sleep_mm._selftest()


def test_chapman_header_parse():
    import wfdb
    from bench3_prep import _read_chapman
    d = tempfile.mkdtemp()
    sig = _beats(np.arange(0.5, 9.5, 0.857))
    wfdb.wrsamp("JS00001", fs=500, units=["mV"] * 12, sig_name=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                p_signal=sig, fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=d,
                comments=["Age: 63", "Sex: Female", "Dx: 426783006,270492004"])
    rec, s, dx, age, sex = _read_chapman((d, "JS00001"))
    assert s.shape == (5000, 12) and dx == {426783006, 270492004} and age == 63 and sex == 1


def test_auc_helpers():
    from bench3_collect import auroc, auc_ci_diff
    y = np.r_[np.zeros(50), np.ones(50)]; s = np.r_[np.zeros(50), np.ones(50)] + 0.01 * np.arange(100)
    assert auroc(y, s) == 1.0
    lo, hi = auc_ci_diff(y, s, np.random.default_rng(0).random(100), 100)
    assert lo > 0


if __name__ == "__main__":
    import sys, time, warnings
    warnings.filterwarnings("ignore")
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            t = time.time()
            try:
                fn(); print(f"[ok]   {name} ({time.time() - t:.1f}s)")
            except Exception as e:
                fails += 1; print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
