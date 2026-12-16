"""
ecg_ptbxl.py - shared PTB-XL loading + ECG feature verbalization (used by ecg_teacher / ecg_student /
ecg_fm). PTB-XL 1.0.3 (PhysioNet, open). Single-label framing: the DOMINANT diagnostic superclass per
record (highest-likelihood among NORM/MI/STTC/CD/HYP). Official 10-fold patient-disjoint split:
folds 1-8 = train, 9 = val, 10 = test.

Needs: wfdb (read waveforms), neurokit2 (feature extraction for the verbalized LLM teacher).
"""
from __future__ import annotations
import os, ast
import numpy as np

SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
_SIDX = {s: i for i, s in enumerate(SUPER)}
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_meta(root):
    """Returns a DataFrame with ecg_id, filename_lr, strat_fold, and super_label (0..4) = dominant superclass."""
    import pandas as pd
    df = pd.read_csv(os.path.join(root, "ptbxl_database.csv"))
    scp = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    scp = scp[scp.diagnostic_class.notna()]
    code2super = scp.diagnostic_class.to_dict()

    def dominant(scp_str):
        d = ast.literal_eval(scp_str)
        agg = {}
        for code, likeli in d.items():
            s = code2super.get(code)
            if s is not None:
                agg[s] = max(agg.get(s, 0.0), float(likeli))
        if not agg:
            return -1
        return _SIDX[max(agg, key=agg.get)]

    df["super_label"] = df["scp_codes"].apply(dominant)
    df = df[df["super_label"] >= 0].reset_index(drop=True)
    return df


def read_waveform(root, filename_lr):
    """Returns (1000, 12) float32 at 100 Hz."""
    import wfdb
    sig, _ = wfdb.rdsamp(os.path.join(root, filename_lr))
    return sig.astype(np.float32)                       # (1000, 12)


def read_waveform_hr(root, filename_hr):
    """Returns (5000, 12) float32 at 500 Hz (PTB-XL records500), in mV."""
    import wfdb
    sig, _ = wfdb.rdsamp(os.path.join(root, filename_hr))
    return sig.astype(np.float32)


def has_hr(root, meta):
    """True if the 500 Hz records are present for this PTB-XL copy."""
    try:
        return os.path.exists(os.path.join(root, meta.filename_hr.iloc[0] + ".hea"))
    except Exception:
        return False


# ---------- numeric features (shared by the verbalized LLM teacher and the glass-box rule teacher) ----------
def ecg_numeric_features(sig, fs=100):
    """Numeric manual-named ECG features from a 12-lead record (NaN-safe). Same extraction the verbalized
    teacher uses, plus Sokolow-Lyon voltage for LVH. Returns a dict; needs neurokit2."""
    import neurokit2 as nk
    lead = {n: sig[:, i] for i, n in enumerate(LEADS)}
    feat = {k: np.nan for k in ["heart_rate", "qrs_ms", "qt_ms", "pr_ms",
                                "st_anterior", "st_inferior", "st_lateral", "sokolow_mv"]}
    try:
        sig_ii = lead["II"]
        _, info = nk.ecg_process(sig_ii, sampling_rate=fs)
        rpeaks = info["ECG_R_Peaks"]
        if len(rpeaks) > 2:
            feat["heart_rate"] = 60.0 * fs / np.median(np.diff(rpeaks))
        try:
            _, w = nk.ecg_delineate(sig_ii, rpeaks, sampling_rate=fs, method="dwt")
            def dur(a, b):
                A, B = np.array(w.get(a, []), float), np.array(w.get(b, []), float)
                A, B = A[~np.isnan(A)], B[~np.isnan(B)]
                return (np.nanmedian(B[:len(A)] - A[:len(B)]) / fs * 1000) if len(A) and len(B) else np.nan
            feat["qrs_ms"] = dur("ECG_R_Onsets", "ECG_R_Offsets")
            feat["qt_ms"] = dur("ECG_R_Onsets", "ECG_T_Offsets")
            feat["pr_ms"] = dur("ECG_P_Onsets", "ECG_R_Onsets")
        except Exception:
            pass
        off = int(0.08 * fs)
        def st(leadname):
            s = lead[leadname]; vals = [s[min(r + off, len(s) - 1)] for r in rpeaks]
            return float(np.nanmedian(vals)) if vals else np.nan
        feat["st_anterior"] = np.nanmean([st(l) for l in ["V2", "V3", "V4"]])
        feat["st_inferior"] = np.nanmean([st(l) for l in ["II", "III", "aVF"]])
        feat["st_lateral"] = np.nanmean([st(l) for l in ["I", "V5", "V6"]])
        # Sokolow-Lyon LVH index (mV): S in V1 + max(R in V5, V6)
        sV1 = float(np.nanmin(lead["V1"])); rV5 = float(np.nanmax(lead["V5"])); rV6 = float(np.nanmax(lead["V6"]))
        feat["sokolow_mv"] = abs(sV1) + max(rV5, rV6)
    except Exception:
        pass
    return feat


# ---------- feature verbalization for the LLM teacher ----------
def _cat(v, lo, hi, names=("low", "normal", "high")):
    return names[0] if v < lo else (names[2] if v > hi else names[1])


def verbalize_ecg(sig, fs=100):
    """Compact, robust clinical-feature verbalization from a 12-lead record. Falls back gracefully."""
    import neurokit2 as nk
    lead = {n: sig[:, i] for i, n in enumerate(LEADS)}
    feat = {}
    try:
        sig_ii = lead["II"]
        _, info = nk.ecg_process(sig_ii, sampling_rate=fs)
        rpeaks = info["ECG_R_Peaks"]
        hr = 60.0 * fs / np.median(np.diff(rpeaks)) if len(rpeaks) > 2 else np.nan
        feat["heart_rate"] = hr
        # delineate for intervals (best-effort)
        try:
            _, w = nk.ecg_delineate(sig_ii, rpeaks, sampling_rate=fs, method="dwt")
            def dur(a, b):
                A, B = np.array(w.get(a, []), float), np.array(w.get(b, []), float)
                A, B = A[~np.isnan(A)], B[~np.isnan(B)]
                return (np.nanmedian(B[:len(A)] - A[:len(B)]) / fs * 1000) if len(A) and len(B) else np.nan
            feat["qrs_ms"] = dur("ECG_R_Onsets", "ECG_R_Offsets")
            feat["qt_ms"] = dur("ECG_R_Onsets", "ECG_T_Offsets")
            feat["pr_ms"] = dur("ECG_P_Onsets", "ECG_R_Onsets")
        except Exception:
            feat["qrs_ms"] = feat["qt_ms"] = feat["pr_ms"] = np.nan
        # ST deviation: mean amplitude ~80ms after each R, per territory
        off = int(0.08 * fs)
        def st(leadname):
            s = lead[leadname]; vals = [s[min(r + off, len(s) - 1)] for r in rpeaks]
            return float(np.nanmedian(vals)) if vals else np.nan
        feat["st_anterior"] = np.nanmean([st(l) for l in ["V2", "V3", "V4"]])
        feat["st_inferior"] = np.nanmean([st(l) for l in ["II", "III", "aVF"]])
        feat["st_lateral"] = np.nanmean([st(l) for l in ["I", "V5", "V6"]])
    except Exception:
        for k in ["heart_rate", "qrs_ms", "qt_ms", "pr_ms", "st_anterior", "st_inferior", "st_lateral"]:
            feat.setdefault(k, np.nan)

    def f(x, d="unknown"):
        return d if x is None or (isinstance(x, float) and np.isnan(x)) else x
    hr = feat["heart_rate"]
    parts = [
        f"heart rate {('%.0f bpm' % hr) if not np.isnan(hr) else 'unknown'} "
        f"({_cat(hr,60,100,('bradycardia','normal','tachycardia')) if not np.isnan(hr) else 'unknown'})",
        f"PR interval {_cat(feat['pr_ms'],120,200,('short','normal','prolonged')) if not np.isnan(feat['pr_ms']) else 'unknown'}",
        f"QRS duration {_cat(feat['qrs_ms'],80,120,('narrow','normal','wide')) if not np.isnan(feat['qrs_ms']) else 'unknown'}",
        f"QT {_cat(feat['qt_ms'],350,450,('short','normal','prolonged')) if not np.isnan(feat['qt_ms']) else 'unknown'}",
        f"anterior (V2-V4) ST {_cat(feat['st_anterior'],-0.1,0.1,('depressed','isoelectric','elevated')) if not np.isnan(feat['st_anterior']) else 'unknown'}",
        f"inferior (II,III,aVF) ST {_cat(feat['st_inferior'],-0.1,0.1,('depressed','isoelectric','elevated')) if not np.isnan(feat['st_inferior']) else 'unknown'}",
        f"lateral (I,V5-V6) ST {_cat(feat['st_lateral'],-0.1,0.1,('depressed','isoelectric','elevated')) if not np.isnan(feat['st_lateral']) else 'unknown'}",
    ]
    return "; ".join(parts) + "."
