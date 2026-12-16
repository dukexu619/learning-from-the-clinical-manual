"""
eval_rich_features.py - the decisive "headroom" test for the interpretable-feature path.

From the EXISTING spectrograms (no raw EDF needed), compute a rich, interpretable feature bank
that encodes BOTH the manual's stage-defining quantities AND generic signal-physics descriptors
(1/f aperiodic slope, spectral entropy/edge/centroid, Hjorth-like temporal variance, spindle-band
burstiness, per-channel band fractions). Then measure the SUPERVISED CEILING (real labels) of:
  - a basic band-power feature set (~ Phase-1's 10-D analogue), vs
  - the rich feature bank.
This tells us whether richer interpretable features have headroom over Phase-1 before we invest in
the label-free (manual-simulator + CORAL) version. CPU-only, runs in minutes.

Subject-independent: real-dev vs real-test are subject-disjoint (data_r2.dev_test_split).
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_HERE); sys.path.append(os.path.dirname(_HERE))
import config as CFG
import data_r2 as D

FMAX = 40.0
def _band(F): return {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
                      "beta": (16, 30), "spindle": (11, 16)}
def _sl(F, lo, hi): return slice(int(lo/FMAX*F), max(int(lo/FMAX*F)+1, int(hi/FMAX*F)))


def spec_features(spec, rich=True):
    """spec: (N, 3, F, T) log-spectrogram -> (N, K) features. Vectorized over N."""
    spec = spec.astype(np.float32)                        # float16 breaks linalg / overflows exp
    e = np.log1p(np.exp(np.clip(spec, -30, 30)))          # softplus -> positive energy proxy
    N, C, F, T = e.shape
    freqs = np.linspace(0, FMAX, F) + 1e-3
    feats = []
    bands = _band(F)
    for c in range(C):
        ec = e[:, c]                                       # (N, F, T)
        psd = ec.mean(2)                                   # (N, F) avg over time
        tot = psd.sum(1, keepdims=True) + 1e-6
        # band fractions (manual-relevant)
        for b, (lo, hi) in bands.items():
            feats.append(psd[:, _sl(F, lo, hi)].sum(1) / tot[:, 0])
        if rich:
            p = psd / tot                                  # normalized spectrum (N, F)
            feats.append(-(p * np.log(p + 1e-8)).sum(1))   # spectral entropy
            cum = np.cumsum(psd, 1) / tot                  # spectral edge (95%)
            feats.append(freqs[(cum >= 0.95).argmax(1)])
            feats.append((psd * freqs).sum(1) / tot[:, 0]) # spectral centroid
            # 1/f aperiodic slope: linear fit log(psd) vs log(freq)
            lf = np.log(freqs); lp = np.log(psd + 1e-8)
            slope = np.polyfit(lf, lp.T, 1)[0]             # (N,)
            feats.append(slope)
            feats.append(ec.sum(1).var(1))                 # Hjorth-activity-like temporal variance
            sp = ec[:, _sl(F, 11, 16)].mean(1)             # spindle-band over time (N, T)
            feats.append(sp.var(1) / (sp.mean(1) + 1e-6))  # spindle burstiness
            feats.append(ec.mean((1, 2)))                  # overall channel energy
    return np.stack(feats, 1).astype(np.float32)


def load_feats(paths, rich):
    Xs, Ys, Ss = [], [], []
    for si, p in enumerate(paths):
        d = np.load(p); spec, y = d["spec"], d["y"].astype(np.int64)
        m = y >= 0; spec, y = spec[m], y[m]
        # per-recording z-normalize the features (the Phase-1 representation lesson)
        f = spec_features(spec, rich)
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
        Xs.append(f); Ys.append(y); Ss.append(np.full(len(y), si))
    return np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ss)


def ceiling(Xdev, ydev, Xtest, ytest, tag, kinds=("logreg",)):
    from sklearn.ensemble import HistGradientBoostingClassifier
    sc = StandardScaler().fit(Xdev)
    for kind in kinds:
        if kind == "gb":
            clf = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.1,
                                                 class_weight="balanced").fit(Xdev, ydev)
            p = clf.predict(Xtest)
        else:
            clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xdev), ydev)
            p = clf.predict(sc.transform(Xtest))
        k = cohen_kappa_score(ytest, p, labels=range(len(CFG.STAGES)))
        f = f1_score(ytest, p, average="macro", labels=range(len(CFG.STAGES)), zero_division=0)
        print(f"  {tag:26s} dim={Xdev.shape[1]:>2d} [{kind:6s}]  CEILING kappa={k:.3f}  macro-F1={f:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec_dir", default="/scratch-shared/%s/handbook_r2/spec" % os.environ.get("USER",""))
    ap.add_argument("--dataset", default="mesa")
    args = ap.parse_args()
    devp, testp = D.dev_test_split(args.spec_dir, [args.dataset])
    print(f"[data] dev {len(devp)} / test {len(testp)} recordings", flush=True)
    Xd_b, yd, _ = load_feats(devp, rich=False); Xt_b, yt, _ = load_feats(testp, rich=False)
    Xd_r, _, _ = load_feats(devp, rich=True);   Xt_r, _, _ = load_feats(testp, rich=True)
    print("\n=== SUPERVISED CEILING on real MESA (subject-independent) ===")
    ceiling(Xd_b, yd, Xt_b, yt, "basic band-powers", kinds=("logreg", "gb"))
    ceiling(Xd_r, yd, Xt_r, yt, "rich manual+generic", kinds=("logreg", "gb"))
    print("\n(Phase-1 label-free 10-D = 0.25 ; deterministic AASM rules = 0.42 ; human ~0.76)")
    print("If the rich ceiling is well above the basic one, the interpretable-feature path has")
    print("headroom -> build the label-free (manual-simulator + CORAL) version next.", flush=True)


if __name__ == "__main__":
    main()
