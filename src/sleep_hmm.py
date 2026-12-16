"""sleep_hmm.py - the OTHER half of the AASM manual: stage continuity / transition rules (bench2 H7).

The per-epoch rule teacher scores every 30-s epoch independently, i.e. it uses only the per-epoch criteria of
the AASM manual. The manual also prescribes how stages continue and change (N2 continues until an arousal /
K-complex-free criterion, REM continuation rules, sleep onset through N1, no direct Wake->REM in adults,
N3 entered from N2). We encode those rules as a FIXED transition matrix (written down here before any result;
no label is used to set it) and decode each night with Viterbi.

  emission (hard teacher): P(teacher says j | true i) = alpha if i == j else (1 - alpha) / 4   (alpha 0.6 main;
                           0.5 / 0.7 sensitivity)
  emission (soft scores) : per-epoch class probabilities used as scaled likelihoods (student smoothing)
"""
from __future__ import annotations
import numpy as np

STAGES = ["W", "N1", "N2", "N3", "REM"]
_E = 1e-3
# rows = from, cols = to (W N1 N2 N3 REM). Qualitative AASM structure -> persistence + permitted transitions.
AASM_TRANS = np.array([
    [0.90, 0.08, 0.02, _E,   _E],     # W   -> sleep onset via N1 (some direct N2); no W->N3, no W->REM
    [0.08, 0.60, 0.30, _E,   0.02],   # N1  -> unstable; mostly to N2, back to W, occasionally REM
    [0.02, 0.03, 0.90, 0.03, 0.02],   # N2  -> continuation rule: persistent; enters N3 and REM
    [0.01, _E,   0.06, 0.93, _E],     # N3  -> persistent; leaves via N2 (or arousal to W)
    [0.03, 0.03, 0.02, _E,   0.92],   # REM -> continuation rule: persistent; ends with W/N1/N2
])
AASM_TRANS = AASM_TRANS / AASM_TRANS.sum(1, keepdims=True)
AASM_INIT = np.array([0.80, 0.10, 0.10, _E, _E]); AASM_INIT = AASM_INIT / AASM_INIT.sum()


def viterbi(logE, logA=None, logpi=None):
    """logE [T, K] log emission; returns the MAP state path (int8)."""
    logA = np.log(AASM_TRANS) if logA is None else logA
    logpi = np.log(AASM_INIT) if logpi is None else logpi
    T, K = logE.shape
    if T == 0:
        return np.zeros(0, np.int8)
    d = logpi + logE[0]; bp = np.zeros((T, K), np.int16)
    for t in range(1, T):
        s = d[:, None] + logA                      # [from, to]
        bp[t] = s.argmax(0); d = s.max(0) + logE[t]
    path = np.empty(T, np.int64); path[-1] = int(d.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path.astype(np.int8)


def smooth_hard(labels, groups, alpha=0.6, k=5):
    """Viterbi-smooth hard per-epoch teacher labels night by night (groups = subject id per epoch, in time order)."""
    labels = np.asarray(labels); out = np.empty_like(labels, dtype=np.int8)
    E = np.full((k, k), (1 - alpha) / (k - 1)); np.fill_diagonal(E, alpha); logE_tab = np.log(E)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        out[idx] = viterbi(logE_tab[:, labels[idx]].T)
    return out


def smooth_soft(probs, groups, prior=None, floor=1e-4):
    """Viterbi with per-epoch class probabilities as emissions (divided by the class prior -> scaled likelihoods)."""
    P = np.clip(np.asarray(probs, np.float64), floor, 1.0)
    if prior is not None:
        P = P / np.clip(np.asarray(prior, np.float64), floor, None)
    L = np.log(P); out = np.empty(len(P), np.int8)
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        out[idx] = viterbi(L[idx])
    return out


def _selftest():
    rng = np.random.default_rng(0)
    true = np.repeat([0, 1, 2, 3, 2, 4, 2, 3, 2, 4, 0], [40, 6, 60, 40, 30, 25, 50, 20, 40, 30, 20])
    noisy = np.where(rng.random(len(true)) < 0.55, true, rng.integers(0, 5, len(true)))
    sm = smooth_hard(noisy, np.zeros(len(true), int))
    print(f"  noisy acc {np.mean(noisy == true):.2f} -> HMM acc {np.mean(sm == true):.2f}")
    assert np.mean(sm == true) > np.mean(noisy == true)


if __name__ == "__main__":
    _selftest()
