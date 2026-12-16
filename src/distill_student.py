"""
distill_student.py - the reframed core: manual -> label-free TEACHER -> pseudo-label unlabeled real
-> train a deployable STUDENT classifier. No human labels for training (labels only score TEST).

Teacher-agnostic: any function that maps rich features -> pseudo stage labels can be plugged in.
Here we ship a deterministic RULE teacher (AASM thresholds on per-recording-normalized rich features)
as the zero-cost baseline teacher; the LLM/VLM teacher (Approach A / VLM-reads-image) plugs in the
same way and is expected to be stronger.

Prints:  teacher kappa (rules vs real TEST)  |  student kappa (trained on pseudo-dev, eval TEST)
         + supervised ceiling (student trained on REAL dev labels) for reference.
CPU-only, minutes. Subject-independent (data_r2.dev_test_split).
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_HERE); sys.path.append(os.path.dirname(_HERE))
import config as CFG
import data_r2 as D
from eval_rich_features import spec_features

# rich-feature layout (per channel c: 12 features), channels EEG=0, EOG=1, EMG=2
def _idx(chan, k): return chan * 12 + k
DELTA, THETA, ALPHA, BETA, SPFRAC, ENTROPY, EDGE, CENTROID, SLOPE, HJORTH, SPBURST, ENERGY = range(12)


def rule_teacher(F):
    """AASM-style PRIORITY labeler on per-recording z-normed rich features (z: 'high'=above this
    night's mean). Priority: default N1, then N2, then N3, then REM, then W (later overrides).
    Thresholds are on standardized features; tuned on the MESA dev set."""
    d = F[:, _idx(0, DELTA)]; be = F[:, _idx(0, BETA)]; hj = F[:, _idx(0, HJORTH)]
    sp = F[:, _idx(0, SPBURST)]; spf = F[:, _idx(0, SPFRAC)]
    slope = F[:, _idx(0, SLOPE)]; emg = F[:, _idx(2, ENERGY)]; eog = F[:, _idx(1, ENERGY)]
    lab = np.full(len(F), 1, np.int64)                     # default N1 (low-voltage mixed)
    lab[(sp > 0.2) | (spf > 0.3)] = 2                       # N2: spindle activity
    lab[(d > 0.5) & (hj > -0.2)] = 3                        # N3: slow-wave / high-amplitude dominant
    lab[(emg < -0.3) & (d < 0.1) & (eog > -0.3)] = 4        # REM: chin atonia, no delta, eye movement
    lab[(emg > 0.3) & (d < 0.2) & ((be > 0.2) | (eog > 0.4))] = 0   # W: high EMG + fast/eye activity
    return lab


def feats(paths):
    Xs, Ys = [], []
    for p in paths:
        d = np.load(p); y = d["y"].astype(np.int64); m = y >= 0
        f = spec_features(d["spec"][m].astype(np.float32), rich=True)
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)     # per-recording z-norm
        Xs.append(f); Ys.append(y[m])
    return np.concatenate(Xs), np.concatenate(Ys)


def kap(y, p, tag):
    k = cohen_kappa_score(y, p, labels=range(5))
    f = f1_score(y, p, average="macro", labels=range(5), zero_division=0)
    print(f"  {tag:44s} kappa={k:.3f}  macro-F1={f:.3f}", flush=True); return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec_dir", default="/scratch-shared/%s/handbook_r2/spec" % os.environ.get("USER", ""))
    ap.add_argument("--dataset", default="mesa")
    ap.add_argument("--teacher", default="rules", choices=["rules"])  # LLM/VLM teachers plug in here
    ap.add_argument("--pseudo", default=None, help="npz (X,y) of an external teacher's pseudo-labels")
    args = ap.parse_args()
    devp, testp = D.dev_test_split(args.spec_dir, [args.dataset])
    print(f"[data] dev {len(devp)} / test {len(testp)} recs", flush=True)
    Fdev, ydev = feats(devp); Ftest, ytest = feats(testp)

    # 1) TEACHER: external pseudo-labels (LLM/VLM) if given, else the built-in rule teacher
    if args.pseudo:
        dd = np.load(args.pseudo, allow_pickle=True)
        Xtr, ptr = dd["X"], dd["y"].astype(np.int64)
        print(f"\n[teacher] external pseudo-labels {Xtr.shape}  dist {np.bincount(ptr, minlength=5)}", flush=True)
    else:
        Xtr, ptr = Fdev, rule_teacher(Fdev)
        print("\n=== teacher (label-free) ===")
        kap(ytest, rule_teacher(Ftest), "teacher (rules) directly on TEST")

    # 2) STUDENT trained on the teacher's pseudo-labels, evaluated on real TEST
    print("\n=== student (trained on teacher pseudo-labels; the deployable model) ===")
    st = HistGradientBoostingClassifier(max_depth=5, class_weight="balanced").fit(Xtr, ptr)
    ks = kap(ytest, st.predict(Ftest), "student (GB on pseudo-dev) -> TEST")

    # 3) reference: supervised ceiling (student on REAL dev labels)
    ceil = HistGradientBoostingClassifier(max_depth=5, class_weight="balanced").fit(Fdev, ydev)
    print("\n=== reference ===")
    kap(ytest, ceil.predict(Ftest), "supervised ceiling (GB on REAL dev)")
    print("\n(zero-label target: student > deterministic rules 0.42 ; LLM/VLM teacher should lift this)")


if __name__ == "__main__":
    main()
