"""ecg_v2.py - ECG teacher v2: the manual's criteria measured COMPLETELY (docs/bench2_plan.md, B / H7 / H11).

v1 (signal_findings.ecg_findings_from_numeric) measured only HR, PR, QRS, QT, territory-averaged ST and a raw
Sokolow voltage, and hard-coded q_path = t_inv = 0 - so the rule could never call an old infarct (most PTB-XL
MI records are Q-wave infarcts) or T-wave STTC. v2 measures, on a 12-lead MEDIAN BEAT (500 Hz):
  per lead: R and S amplitude, Q-wave duration/depth (QS detection), ST level at J+40 ms, T amplitude
  global : QRS onset/offset (12-lead spatial velocity), PR (lead-II median beat), QT/QTc (Bazett), frontal axis, Sokolow-Lyon,
           Cornell voltage, terminal QRS polarity in V1/I (bundle-branch morphology), P amplitude in II
and applies criteria written in the manuals (4th Universal Definition of MI; AHA/ACCF/HRS ECG
standardization recommendations; Sokolow-Lyon / Cornell; sex-specific thresholds where the manual has them).
NOTHING here is fitted to labels: every threshold is a published clinical criterion, fixed before results.
Measurement (not decision) settings - QRS-boundary threshold, PR on the median beat, ST at the J point - were
sanity-checked for physiological plausibility on PTB-XL fold 9, which no experiment uses (docs/bench2_plan.md).

Decision priority (manual): complete LBBB -> CD (ST/T and Q criteria are not interpretable under LBBB);
MI (pathological Q or ST elevation in 2 contiguous leads) > STTC (ST depression / T inversion in 2 contiguous
leads, long QTc; ST-T changes confined to lateral leads WITH LVH voltage = secondary 'strain' -> HYP) >
CD (1AVB, BBB, IVCD, LAFB, WPW) > HYP (LVH, RVH, right atrial enlargement) > NORM.
Rare-code rules (H11) reuse the same findings.
"""
from __future__ import annotations
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LI = {l: i for i, l in enumerate(LEADS)}
GROUPS = {"inferior": ["II", "III", "aVF"], "lateral": ["I", "aVL", "V5", "V6"], "anterior": ["V1", "V2", "V3", "V4"]}
PER_LEAD = ["r_amp", "s_amp", "q_dur", "q_depth", "st", "t_amp"]
GLOBAL = ["hr", "pr", "qrs", "qt", "qtc", "axis", "sokolow", "cornell", "p_amp", "term_v1", "term_i"]
FEATURE_NAMES = GLOBAL + [f"{k}_{l}" for k in PER_LEAD for l in LEADS]
SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
RARE = {  # PTB-XL SCP code -> (rule name, perceivable from the manual's criteria?)
    "1AVB": ("first-degree AV block: PR > 200 ms", True),
    "WPW": ("pre-excitation: PR < 120 ms and QRS >= 110 ms", True),
    "CLBBB": ("complete LBBB: QRS >= 120 ms, V1 terminal negative, dominant R in I/V6, no septal q", True),
    "CRBBB": ("complete RBBB: QRS >= 120 ms, terminal R' in V1", True),
    "LAFB": ("left anterior fascicular block: axis <= -45 deg, QRS < 120 ms", True),
    "LVH": ("LVH voltage: Sokolow-Lyon >= 3.5 mV or Cornell > 2.8 (men) / 2.0 (women) mV", True),
    "LMI": ("lateral MI: pathological Q in >= 2 of I, aVL, V5, V6", False),
    "ILMI": ("inferolateral MI: pathological Q in >= 2 inferior AND >= 2 lateral leads", False),
}


def _bandpass(x, fs, lo=0.5, hi=40.0):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, [lo / (fs / 2), min(hi, 0.45 * fs) / (fs / 2)], btype="band", output="sos")
    return sosfiltfilt(sos, x, axis=-1, padtype="even", padlen=min(x.shape[-1] - 1, 3 * int(fs)))


def _rpeaks(x, fs):
    import neurokit2 as nk
    for l in ("II", "V5", "I", "V2"):
        try:
            r = np.asarray(nk.ecg_peaks(nk.ecg_clean(x[LI[l]], sampling_rate=fs), sampling_rate=fs)[1]["ECG_R_Peaks"])
            if len(r) >= 3:
                return r, l
        except Exception:
            continue
    return np.array([], int), None


def _pr_median_beat(ii, on, fs):
    """PR interval on the lead-II median beat: P peak = max in [QRS on - 300 ms, on - 20 ms]; P onset = last point
    before the peak at <= 20% of the rise from the pre-P minimum. Returns (PR ms, P amplitude mV); NaN if no P."""
    a, b = max(0, on - int(0.30 * fs)), on - int(0.02 * fs)
    if b - a < int(0.05 * fs):
        return np.nan, np.nan
    seg = ii[a:b]; pk = int(np.argmax(seg)); pa = float(seg[pk])        # ii is baseline-corrected (PR segment = 0)
    if pa < 0.03 or pk == 0:
        return np.nan, pa
    pre = seg[:pk + 1]; m = pre.min(); idx = np.where(pre <= m + 0.2 * (seg[pk] - m))[0]
    po = a + (idx[-1] if len(idx) else 0)
    return (on - po) / fs * 1000, pa


def _stay_below(v, start, stop, step, thr, w):
    """first i walking from start to stop (exclusive, by step) with v below thr for w consecutive samples."""
    for i in range(start, stop, step):
        seg = v[i - w + 1:i + 1] if step < 0 else v[i:i + w]
        if len(seg) == w and np.all(seg < thr):
            return i
    return None


def ecg_v2_features(sig, fs=500):
    """sig: (T, 12) in mV. Returns dict with FEATURE_NAMES (NaN where not measurable)."""
    f = {k: np.nan for k in FEATURE_NAMES}
    sig = np.asarray(sig, np.float64)
    if sig.ndim != 2 or sig.shape[1] != 12 or not np.isfinite(sig).all():
        sig = np.nan_to_num(sig) if sig.ndim == 2 and sig.shape[1] == 12 else None
        if sig is None:
            return f
    x = _bandpass(sig.T, fs)                                          # [12, T]
    r, _ = _rpeaks(x, fs)
    if len(r) < 3:
        return f
    rr = np.median(np.diff(r)) / fs
    f["hr"] = 60.0 / rr
    pre, post = int(0.30 * fs), int(0.55 * fs)
    rb = r[(r - pre >= 0) & (r + post < x.shape[1])]
    if len(rb) < 2:
        return f
    B = np.median(np.stack([x[:, k - pre:k + post] for k in rb]), 0)  # median beat [12, pre+post], R at index pre
    v = np.abs(np.diff(B, axis=1)).sum(0)
    k = max(1, int(0.010 * fs)); v = np.convolve(v, np.ones(k) / k, mode="same")
    lo, hi = np.percentile(v, 10), v[pre - int(0.1 * fs):pre + int(0.1 * fs)].max()
    thr, w = lo + 0.05 * (hi - lo), max(2, int(0.016 * fs))      # global QRS from all 12 leads (normal ~90 ms)
    on = _stay_below(v, pre, max(w, pre - int(0.14 * fs)), -1, thr, w)
    off = _stay_below(v, pre, min(len(v) - w, pre + int(0.20 * fs)), 1, thr, w)
    if on is None or off is None:
        return f
    qrs = (off - on) / fs * 1000
    if not 50 <= qrs <= 240:
        return f
    f["qrs"] = qrs
    b0, b1 = max(0, on - int(0.04 * fs)), max(1, on - int(0.01 * fs))
    Bl = B - np.median(B[:, b0:b1], axis=1, keepdims=True)           # baseline = PR segment
    n = B.shape[1]
    for li, l in enumerate(LEADS):
        seg = Bl[li, on:off + 1]
        f[f"r_amp_{l}"] = float(max(seg.max(), 0.0)); f[f"s_amp_{l}"] = float(min(seg.min(), 0.0))
        sig_idx = np.where(np.abs(seg) > 0.05)[0]
        qd, qdep = 0.0, 0.0
        if len(sig_idx) and seg[sig_idx[0]] < 0:                      # first significant deflection negative = Q
            up = np.where(seg[sig_idx[0]:] >= 0)[0]
            q_end = sig_idx[0] + (up[0] if len(up) else len(seg) - sig_idx[0])
            qd = q_end / fs * 1000; qdep = float(-seg[:q_end].min())
        f[f"q_dur_{l}"], f[f"q_depth_{l}"] = qd, qdep
        a, b = min(n - 1, off), min(n, off + max(1, int(0.010 * fs)))   # ST at the J point (4th UDMI)
        f[f"st_{l}"] = float(Bl[li, a:b].mean()) if b > a else np.nan
        ta, tb = min(n - 1, off + int(0.08 * fs)), min(n, off + int(0.40 * fs))
        if tb > ta:
            tw = Bl[li, ta:tb]; f[f"t_amp_{l}"] = float(tw[np.argmax(np.abs(tw))])
    # QT from the lead with the largest T wave: T end = |T| falls below 10% of its peak after the peak
    tl = int(np.nanargmax([abs(f[f"t_amp_{l}"]) if np.isfinite(f[f"t_amp_{l}"]) else -1 for l in LEADS]))
    ta, tb = min(n - 1, off + int(0.08 * fs)), min(n, off + int(0.40 * fs))
    tw = Bl[tl, ta:tb]
    if len(tw) > 2 and np.abs(tw).max() > 0.05:
        pk = int(np.argmax(np.abs(tw))); below = np.where(np.abs(tw[pk:]) < 0.1 * np.abs(tw[pk]))[0]
        if len(below):
            f["qt"] = (ta + pk + below[0] - on) / fs * 1000
            f["qtc"] = f["qt"] / np.sqrt(rr)
    f["pr"], f["p_amp"] = _pr_median_beat(Bl[LI["II"]], on, fs)
    net = lambda l: f[f"r_amp_{l}"] + f[f"s_amp_{l}"]
    f["axis"] = float(np.degrees(np.arctan2(net("aVF"), net("I"))))
    f["sokolow"] = abs(f["s_amp_V1"]) + max(f["r_amp_V5"], f["r_amp_V6"])
    f["cornell"] = f["r_amp_aVL"] + abs(f["s_amp_V3"])
    tt = max(1, int(0.04 * fs))
    f["term_v1"] = float(Bl[LI["V1"], max(on, off - tt):off + 1].mean())
    f["term_i"] = float(Bl[LI["I"], max(on, off - tt):off + 1].mean())
    return f


# ----------------------------------------------------------------- findings (manual criteria) + rules
def _ok(x):
    return x is not None and np.isfinite(x)


def _contig(flags):
    """'two contiguous leads' = >= 2 flagged leads inside one anatomical group."""
    return {g: sum(bool(flags.get(l, False)) for l in ls) >= 2 for g, ls in GROUPS.items()}


def findings_v2(f, sex=None, age=None):
    """Manual-named boolean findings from v2 features. sex: 0 male / 1 female (PTB-XL), None = male thresholds."""
    female = (sex == 1)
    g = lambda k: f.get(k, np.nan)
    qrs, pr, axis, qtc = g("qrs"), g("pr"), g("axis"), g("qtc")
    F = {}
    F["qrs_ge120"] = _ok(qrs) and qrs >= 120
    F["rbbb"] = F["qrs_ge120"] and _ok(g("term_v1")) and g("term_v1") > 0.05
    F["lbbb"] = (F["qrs_ge120"] and not F["rbbb"] and _ok(g("term_v1")) and g("term_v1") < 0
                 and g("r_amp_I") > abs(g("s_amp_I")) and g("r_amp_V6") > abs(g("s_amp_V6"))
                 and max(g("q_depth_I"), g("q_depth_V5"), g("q_depth_V6")) < 0.05)
    F["ivcd"] = _ok(qrs) and qrs >= 110 and not (F["rbbb"] or F["lbbb"])
    F["avb1"] = _ok(pr) and pr > 200
    F["wpw"] = _ok(pr) and pr < 120 and _ok(qrs) and qrs >= 110
    F["lafb"] = _ok(axis) and axis <= -45 and _ok(qrs) and qrs < 120
    # pathological Q (4th UDMI): >= 30 ms and >= 0.1 mV deep, or QS; V2-V3: >= 20 ms or QS. aVR and V1 excluded.
    q = {}
    for l in LEADS:
        if l in ("aVR", "V1"):
            continue
        qd, qdep, r = g(f"q_dur_{l}"), g(f"q_depth_{l}"), g(f"r_amp_{l}")
        qs = _ok(qd) and _ok(qrs) and qd >= 0.9 * qrs and r < 0.1
        q[l] = bool(qs or (_ok(qd) and (qd >= 20 if l in ("V2", "V3") else (qd >= 30 and qdep >= 0.1))))
    F["q_groups"] = _contig(q)
    F["q_path"] = any(F["q_groups"].values())
    # ST elevation (4th UDMI): >= 0.1 mV; V2-V3: >= 0.2 mV men >= 40 y, >= 0.25 mV men < 40 y, >= 0.15 mV women
    v23 = 0.15 if female else (0.25 if (age is not None and np.isfinite(age) and age < 40) else 0.2)
    ste = {l: _ok(g(f"st_{l}")) and g(f"st_{l}") >= (v23 if l in ("V2", "V3") else 0.1) for l in LEADS if l != "aVR"}
    std = {l: _ok(g(f"st_{l}")) and g(f"st_{l}") <= -0.05 for l in LEADS if l != "aVR"}
    # T inversion >= 0.1 mV in leads with prominent R (R > |S|); III, aVR, V1 excluded; V1-V3 secondary under RBBB
    tinv = {}
    for l in LEADS:
        if l in ("III", "aVR", "V1") or (F["rbbb"] and l in ("V2", "V3")):
            continue
        tinv[l] = _ok(g(f"t_amp_{l}")) and g(f"t_amp_{l}") <= -0.1 and g(f"r_amp_{l}") > abs(g(f"s_amp_{l}"))
    F["ste_groups"], F["std_groups"], F["tinv_groups"] = _contig(ste), _contig(std), _contig(tinv)
    F["st_elev"] = any(F["ste_groups"].values())
    F["st_dep"] = any(F["std_groups"].values())
    F["t_inv"] = any(F["tinv_groups"].values())
    F["long_qtc"] = _ok(qtc) and qtc > (460 if female else 450)
    F["lvh"] = ((_ok(g("sokolow")) and g("sokolow") >= 3.5) or
                (_ok(g("cornell")) and g("cornell") > (2.0 if female else 2.8)))
    F["rvh"] = (not F["qrs_ge120"]) and g("r_amp_V1") >= 0.7 and g("r_amp_V1") > abs(g("s_amp_V1"))
    F["rae"] = _ok(g("p_amp")) and g("p_amp") > 0.25
    stt_groups = {k for k in GROUPS if F["std_groups"][k] or F["tinv_groups"][k]}
    F["strain_only"] = F["lvh"] and stt_groups == {"lateral"}    # secondary ST-T of LVH, not primary STTC
    return F


def ecg_rule_v2(F):
    """(super_index, fired criteria). Priority as in the manual; see module docstring."""
    if F["lbbb"]:
        return SUPER.index("CD"), ["complete LBBB (ST-T/Q criteria not interpretable) -> CD"]
    if F["q_path"] or F["st_elev"]:
        why = [f"pathological Q in 2 contiguous {g} leads" for g, v in F["q_groups"].items() if v]
        why += [f"ST elevation in 2 contiguous {g} leads" for g, v in F["ste_groups"].items() if v]
        return SUPER.index("MI"), why + ["-> MI"]
    if (F["st_dep"] or F["t_inv"] or F["long_qtc"]) and not F["strain_only"]:
        return SUPER.index("STTC"), ["ST depression / T inversion in 2 contiguous leads, or long QTc -> STTC"]
    if F["rbbb"] or F["ivcd"] or F["avb1"] or F["wpw"] or F["lafb"]:
        return SUPER.index("CD"), ["RBBB / IVCD / 1st-degree AVB / WPW / LAFB -> CD"]
    if F["lvh"] or F["rvh"] or F["rae"]:
        return SUPER.index("HYP"), ["LVH/RVH voltage or right atrial enlargement" +
                                    (" (lateral ST-T = strain)" if F["strain_only"] else "") + " -> HYP"]
    return SUPER.index("NORM"), ["no criterion met -> NORM"]


def rare_rules(F):
    """Binary zero-label manual calls for the rare-code probe (H11)."""
    return {"1AVB": F["avb1"], "WPW": F["wpw"], "CLBBB": F["lbbb"], "CRBBB": F["rbbb"], "LAFB": F["lafb"],
            "LVH": F["lvh"], "LMI": F["q_groups"]["lateral"],
            "ILMI": F["q_groups"]["inferior"] and F["q_groups"]["lateral"]}


def feature_vector(f):
    return np.array([f.get(k, np.nan) for k in FEATURE_NAMES], np.float32)


def from_vector(vec):
    return dict(zip(FEATURE_NAMES, [float(v) for v in vec]))


# ----------------------------------------------------------------- self-test on synthetic ECGs
def _synthetic(kind="normal", fs=500, hr=70, seed=0):
    """Simple 12-lead synthetic: Gaussian P/QRS/T templates with lead gains; 'kind' perturbs the morphology."""
    rng = np.random.default_rng(seed); T = 10 * fs; t = np.arange(T) / fs
    rr = 60 / hr; beats = np.arange(0.4, 10 - 0.6, rr)
    gain_r = dict(I=1.0, II=1.2, III=0.4, aVR=-1.0, aVL=0.5, aVF=0.8, V1=-0.6, V2=0.3, V3=0.8, V4=1.3, V5=1.4, V6=1.1)
    sig = np.zeros((T, 12))
    qrs_w = 0.012 if kind != "wide" else 0.03
    pr = 0.16 if kind != "avb1" else 0.26
    for li, l in enumerate(LEADS):
        gr = gain_r[l]
        for b in beats:
            s = 0.12 * np.exp(-((t - (b - pr)) / 0.02) ** 2)                       # P
            s += gr * np.exp(-((t - b) / qrs_w) ** 2)                               # R
            if kind == "qwave" and l in ("II", "III", "aVF"):
                s += -0.5 * np.exp(-((t - (b - 0.03)) / 0.012) ** 2)                # deep, wide initial Q
            tg = 0.25 * np.sign(gr) if l != "aVR" else -0.2
            if kind == "tinv" and l in ("V4", "V5", "V6", "I"):
                tg = -0.3
            s += tg * np.exp(-((t - (b + 0.28)) / 0.05) ** 2)                       # T
            sig[:, li] += s
    return sig + 0.01 * rng.standard_normal(sig.shape)


def _selftest():
    for kind, want in [("normal", "NORM"), ("avb1", "CD"), ("wide", "CD"), ("qwave", "MI"), ("tinv", "STTC")]:
        f = ecg_v2_features(_synthetic(kind))
        F = findings_v2(f); c, why = ecg_rule_v2(F)
        print(f"  {kind:7s} hr {f['hr']:.0f} pr {f['pr']:.0f} qrs {f['qrs']:.0f} qtc {f['qtc']:.0f} axis {f['axis']:.0f}"
              f" -> {SUPER[c]:4s} (want {want}) | {why[0]}")


if __name__ == "__main__":
    _selftest()


# ================================================================= bench3 additions (docs/bench3_plan.md)
# ---- (1) rhythm criteria (E5). Operational thresholds fixed a priori from the manual's qualitative criteria:
#   AF   = "irregularly irregular RR, no discernible P waves": successive-RR irregularity > 0.10 of the median RR
#          AND beat-to-beat P-wave template consistency < 0.5 (sinus P waves are near-identical beat to beat)
#   sinus bradycardia / tachycardia = sinus rhythm (not AF) with HR < 60 / > 100 bpm
#   PVC  = >= 1 premature beat (RR < 0.85 x median) whose QRS template correlation with the median beat < 0.85
RHYTHM_NAMES = ["r_hr", "r_irreg", "r_p_consist", "r_pvc_frac", "r_n_beats"]
RHYTHM_RARE = {"AFIB": "atrial fibrillation", "SBRAD": "sinus bradycardia", "STACH": "sinus tachycardia",
               "PVC": "premature ventricular complexes"}


def ecg_rhythm_features(sig, fs=500):
    out = {k: np.nan for k in RHYTHM_NAMES}
    sig = np.nan_to_num(np.asarray(sig, np.float64))
    if sig.ndim != 2 or sig.shape[1] != 12:
        return out
    x = _bandpass(sig.T, fs)
    r, _ = _rpeaks(x, fs)
    if len(r) < 4:
        return out
    rr = np.diff(r) / fs; med = np.median(rr)
    out["r_hr"] = 60.0 / med; out["r_n_beats"] = float(len(r))
    out["r_irreg"] = float(np.median(np.abs(np.diff(rr))) / med)
    # P-wave consistency on lead II: windows [R-300 ms, R-80 ms] (clipped to after the previous beat's T)
    a0, a1 = int(0.30 * fs), int(0.08 * fs)
    W = []
    for k in range(1, len(r)):
        s0 = max(r[k] - a0, r[k - 1] + int(0.45 * (r[k] - r[k - 1])))
        seg = x[LI["II"], s0:r[k] - a1]
        if len(seg) >= int(0.08 * fs):
            W.append(np.interp(np.linspace(0, len(seg) - 1, 60), np.arange(len(seg)), seg - np.median(seg)))
    if len(W) >= 3:
        W = np.array(W); tmpl = np.median(W, 0)
        cs = [np.corrcoef(w, tmpl)[0, 1] if w.std() > 1e-6 and tmpl.std() > 1e-6 else 0.0 for w in W]
        out["r_p_consist"] = float(np.nanmedian(cs))
    # QRS morphology of each beat vs the median beat (all 12 leads concatenated)
    q0, q1 = int(0.06 * fs), int(0.10 * fs)
    ok = [k for k in range(len(r)) if r[k] - q0 >= 0 and r[k] + q1 < x.shape[1]]
    if len(ok) >= 3:
        B = np.array([x[:, r[k] - q0:r[k] + q1].ravel() for k in ok]); T = np.median(B, 0)
        corr = np.array([np.corrcoef(b, T)[0, 1] for b in B])
        prem = np.array([k > 0 and (r[k] - r[k - 1]) / fs < 0.85 * med for k in ok])
        out["r_pvc_frac"] = float(np.mean(prem & (corr < 0.85)))
    return out


def rhythm_rules(R):
    ok = lambda v: v is not None and np.isfinite(v)
    af = ok(R["r_irreg"]) and R["r_irreg"] > 0.10 and ok(R["r_p_consist"]) and R["r_p_consist"] < 0.5
    sinus = not af and ok(R["r_p_consist"]) and R["r_p_consist"] >= 0.5
    return {"AFIB": bool(af), "SBRAD": bool(sinus and ok(R["r_hr"]) and R["r_hr"] < 60),
            "STACH": bool(sinus and ok(R["r_hr"]) and R["r_hr"] > 100),
            "PVC": bool(ok(R["r_pvc_frac"]) and R["r_pvc_frac"] > 0)}


# ---- (2) manual-completeness dose-response (E3): switch criterion groups on/off; same rule, same priority.
CRITERION_GROUPS = [            # cumulative order = v1's scope first, then the criteria v1 lacked
    ("intervals + ST (v1 scope)", ["avb1", "wpw", "ivcd", "st_elev", "st_dep"]),
    ("+ bundle-branch morphology", ["lbbb", "rbbb"]),
    ("+ frontal axis (LAFB)", ["lafb"]),
    ("+ pathological Q waves", ["q_path"]),
    ("+ T-wave inversion", ["t_inv"]),
    ("+ QTc", ["long_qtc"]),
    ("+ voltage / chamber criteria", ["lvh", "rvh", "rae"]),
    ("+ LVH strain rule", ["strain_only"]),
    ("+ sex/age-specific thresholds", ["__sex__"]),
]


def rule_with_groups(f, enabled_keys, sex=None, age=None):
    """Super-class call using only the enabled finding keys (others forced False). Without bundle-branch
    morphology a wide QRS still counts as a conduction delay (v1's generic 'QRS > 120 ms' criterion)."""
    use_sex = "__sex__" in enabled_keys
    F = findings_v2(f, sex if use_sex else None, age if use_sex else None)
    G = dict(F)
    for k in ["avb1", "wpw", "ivcd", "st_elev", "st_dep", "lbbb", "rbbb", "lafb", "q_path", "t_inv", "long_qtc",
              "lvh", "rvh", "rae", "strain_only"]:
        if k not in enabled_keys:
            G[k] = False
    if "lbbb" not in enabled_keys and "ivcd" in enabled_keys:
        G["ivcd"] = F["ivcd"] or F["rbbb"] or F["lbbb"]
    if not G["q_path"]:
        G["q_groups"] = {g: False for g in GROUPS}
    if not G["st_elev"]:
        G["ste_groups"] = {g: False for g in GROUPS}
    return ecg_rule_v2(G)[0]
