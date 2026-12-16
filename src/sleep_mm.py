"""sleep_mm.py - E2 of docs/bench3_plan.md: give the AASM rule the signals the AASM manual actually refers to.

The AASM criteria for Wake, REM and N1 are written in terms of eye movements (EOG: rapid eye movements, slow eye
movements, blinks) and chin EMG (tone; REM atonia = lowest tone of the night). Our sleep teacher so far saw one
EEG lead only. This module measures those manual-named cues from EOG-L, EOG-R and chin EMG and applies ONE rule
with switches for which channels are available, so the perceivability intervention is clean:
  same manual, same rule structure, same thresholds - only the visible inputs change.

Evidence is expressed as within-night percentiles (label-free; the manual itself defines tone relative to the
night) for EOG/EMG, and pool percentiles for the EEG cues (as in the bench1 classical teacher).
Thresholds below were fixed before any result and are not tuned on labels.
"""
from __future__ import annotations
import numpy as np

EEG_KEYS = ["delta", "theta", "alpha", "sigma", "beta", "spindle", "tone"]
MM_RAW = ["rem_amp", "rem_pow", "sem_pow", "lr_corr", "emg_rms"]
STAGES = ["W", "N1", "N2", "N3", "REM"]


def _bp(x, fs, lo, hi):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, [lo / (fs / 2), min(hi, 0.45 * fs) / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _bandpow(x, fs, lo, hi, nper):
    from scipy.signal import welch
    f, P = welch(x, fs, nperseg=nper, axis=-1)
    m = (f >= lo) & (f < hi)
    return np.log(P[..., m].mean(-1) + 1e-12)


def mm_raw_features(eog_l, eog_r, emg, fs=200):
    """Per-epoch EOG/EMG features. Inputs [n_epochs, n_samples] (per-night z-scored). Returns [n, 5]."""
    L, R, M = (np.asarray(a, np.float64) for a in (eog_l, eog_r, emg))
    d = L - R                                                   # conjugate eye movements: opposite polarity in
    db = _bp(d, fs, 0.5, 5.0)                                   # E1/E2 -> the difference amplifies them, the
    rem_amp = np.log(np.percentile(np.abs(db), 95, axis=1) + 1e-6)  # in-phase EEG contamination cancels
    rem_pow = _bandpow(d, fs, 0.5, 5.0, int(4 * fs))
    sem_pow = _bandpow(d, fs, 0.1, 0.5, int(10 * fs))
    Lb, Rb = _bp(L, fs, 0.5, 5.0), _bp(R, fs, 0.5, 5.0)
    num = ((Lb - Lb.mean(1, keepdims=True)) * (Rb - Rb.mean(1, keepdims=True))).sum(1)
    den = np.sqrt(((Lb - Lb.mean(1, keepdims=True)) ** 2).sum(1) * ((Rb - Rb.mean(1, keepdims=True)) ** 2).sum(1)) + 1e-9
    lr_corr = num / den
    emg_rms = np.log(np.sqrt((_bp(M, fs, 10.0, 90.0) ** 2).mean(1)) + 1e-6)
    return np.stack([rem_amp, rem_pow, sem_pow, lr_corr, emg_rms], 1).astype(np.float32)


def night_percentiles(F, groups):
    """Within-night rank percentiles in [0,1] (label-free; robust to electrode/gain differences between nights)."""
    out = np.zeros_like(F, dtype=np.float32)
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        r = np.argsort(np.argsort(F[i], axis=0), axis=0)
        out[i] = r / max(1, len(i) - 1)
    return out


def mm_evidence(raw_pct):
    """Manual-named cues from the within-night percentiles of MM_RAW."""
    p = dict(zip(MM_RAW, raw_pct.T))
    rem = (p["rem_amp"] + p["rem_pow"] + (1 - p["lr_corr"])) / 3     # rapid, conjugate (anti-phase) eye movements
    return {"rem": rem, "sem": p["sem_pow"], "emg": p["emg_rms"]}


def rule_mm(ev, use_eog, use_emg):
    """AASM decision with channel switches. ev values in [0,1]. Returns stage index.
    Without EMG the EEG-derived 'tone' proxy is used; without EOG the EEG-only REM criterion is used."""
    tone = ev["emg"] if use_emg else ev["tone"]
    d, a, th, be, sp = ev["delta"], ev["alpha"], ev["theta"], ev["beta"], ev["spindle"]
    rem_eog = ev["rem"] if use_eog else 0.0
    # Wake: high tone with eye movements or alpha (eyes open/closed wake); or posterior alpha with little delta
    if tone >= 0.75 and (not use_eog or rem_eog >= 0.5 or a >= 0.6):
        return 0
    if a >= 0.70 and d < 0.40:
        return 0
    if d >= 0.85:                                              # N3: slow waves dominate
        return 3
    if use_eog:                                                # REM: rapid eye movements + low tone, no spindles/K
        if rem_eog >= 0.60 and tone <= (0.35 if use_emg else 0.50) and d < 0.60 and sp < 0.60:
            return 4
    elif be < 0.30 and th > a and th >= 0.20:                  # EEG-only REM criterion (bench1 rule)
        return 4
    if d >= 0.60 or sp >= 0.70:                                # N2: K-complexes / spindles / rising delta
        return 2
    if use_eog and ev["sem"] >= 0.60:                          # N1: slow rolling eye movements
        return 1
    if use_eog and use_emg and rem_eog >= 0.45 and tone <= 0.30:
        return 4
    return 1


def rule_mm_matrix(EEG_pct, MMev, use_eog, use_emg):
    """Vector form: EEG_pct [n,7] pool percentiles (EEG_KEYS order); MMev dict of [n] arrays."""
    n = len(EEG_pct); out = np.empty(n, np.int8)
    for i in range(n):
        ev = dict(zip(EEG_KEYS, EEG_pct[i]))
        ev.update({k: float(v[i]) for k, v in MMev.items()})
        out[i] = rule_mm(ev, use_eog, use_emg)
    return out


def _selftest():
    rng = np.random.default_rng(0); n, fs = 40, 200; t = np.arange(6000) / fs
    L = 0.2 * rng.standard_normal((n, 6000)); R = 0.2 * rng.standard_normal((n, 6000)); M = rng.standard_normal((n, 6000))
    L[:10] += np.sign(np.sin(2 * np.pi * 0.7 * t)); R[:10] -= np.sign(np.sin(2 * np.pi * 0.7 * t))   # REMs (anti-phase)
    M[:10] *= 0.1                                                                                     # atonia
    F = mm_raw_features(L, R, M, fs); P = night_percentiles(F, np.zeros(n, int)); ev = mm_evidence(P)
    eeg = np.tile(np.array([[0.3, 0.5, 0.3, 0.3, 0.3, 0.2, 0.5]]), (n, 1))
    lab = rule_mm_matrix(eeg, ev, True, True)
    print("  REM-like epochs called REM:", int((lab[:10] == 4).sum()), "/ 10; others REM:", int((lab[10:] == 4).sum()))
    assert (lab[:10] == 4).sum() >= 8


if __name__ == "__main__":
    _selftest()
