"""mimic_ecg.py - MIMIC-IV-ECG loader + report->superclass mapper for a TRUE cross-hospital external
cohort (Beth Israel Deaconess, Boston) for the ECG task. PTB-XL (Germany) is the internal/training cohort;
MIMIC is the held-out hospital. No human labels are used for training; MIMIC's report-derived superclass
scores TEST only.

Design choices (documented in docs/mimic_external_design.md):
  * Waveforms: MIMIC-IV-ECG is 12-lead, 10 s, 500 Hz -> resampled to 100 Hz (1000 samples) and reordered to
    the canonical PTB-XL lead order, so the PTB-XL-trained student/teacher ingest MIMIC unchanged.
  * Gold labels (eval-only): MIMIC ships cardiologist/GE-MUSE report statements, NOT SCP superclasses. We map
    the report text to the 5 PTB-XL superclasses with a transparent keyword rule. STRICT mode (default) keeps
    only records whose report maps UNAMBIGUOUSLY to a single superclass, giving a clean external gold set and
    avoiding an arbitrary dominant-label priority. This is a reference-standard approximation, stated as a
    limitation, never used for training.

DUA: MIMIC-IV-ECG is credentialed PhysioNet data. Raw waveforms are processed on the server ONLY and are
never uploaded to any third-party API. The LLM teacher consumes verbalized numeric features, not the signal.
"""
from __future__ import annotations
import os, glob, argparse
import numpy as np
import pandas as pd

try:
    from ecg_ptbxl import SUPER                       # ["NORM","MI","STTC","CD","HYP"]
except Exception:
    SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
_SIDX = {s: i for i, s in enumerate(SUPER)}

# canonical 12-lead order the PTB-XL student/teacher were trained on
CANON_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# ---------------------------------------------------------------- report -> superclass -------------------
# Keyword sets per superclass. Matched against the lowercased, concatenated report_* text. Deliberately
# conservative; ambiguous/rhythm-only reports (e.g. isolated atrial fibrillation) map to no superclass and
# are dropped in strict mode rather than forced into a class.
_KW = {
    "MI":   ["infarct", "myocardial infarction", "st elevation", "st-elevation", "stemi", "injury current",
             "q wave", "qs complex", "coronary"],
    "CD":   ["bundle branch block", "bundle-branch", "lbbb", "rbbb", "av block", "a-v block",
             "atrioventricular block", "conduction", "wide qrs", "wpw", "wolff", "fascicular block",
             "intraventricular conduction delay", "ivcd", "prolonged pr"],
    "HYP":  ["hypertrophy", "lvh", "rvh", "ventricular hypertrophy", "atrial enlargement",
             "atrial abnormality", "high voltage", "voltage criteria"],
    "STTC": ["st depression", "st-t", "st & t", "t wave abnormal", "t-wave abnormal", "t wave inversion",
             "t-wave inversion", "ischemi", "nonspecific st", "non-specific st", "repolarization",
             "st segment"],
}
_NORM_KW = ["normal ecg", "normal sinus", "within normal limits", "normal tracing", "otherwise normal ecg"]


def report_to_super(text: str, strict: bool = True) -> int:
    """Map one concatenated report string to a superclass index 0..4, or -1 (drop).
    strict=True: keep only reports with exactly ONE abnormal superclass firing (or clean NORM)."""
    t = (text or "").lower()
    if not t.strip():
        return -1
    fired = [s for s in ("MI", "CD", "HYP", "STTC") if any(k in t for k in _KW[s])]
    is_norm = any(k in t for k in _NORM_KW)
    if strict:
        if len(fired) == 1:
            return _SIDX[fired[0]]
        if len(fired) == 0 and is_norm:
            return _SIDX["NORM"]
        return -1                                        # 0 abnormal & not clearly normal, or >=2 abnormal
    # non-strict: clinical-severity priority for multi-finding reports
    for s in ("MI", "CD", "HYP", "STTC"):
        if s in fired:
            return _SIDX[s]
    return _SIDX["NORM"] if is_norm else -1


def _concat_reports(row) -> str:
    cols = [c for c in row.index if c.startswith("report_")]
    parts = [str(row[c]) for c in cols if pd.notna(row[c]) and str(row[c]).strip() and str(row[c]) != "nan"]
    return " . ".join(parts)


def load_mimic_meta(root: str, n: int = 0, seed: int = 0, strict: bool = True) -> pd.DataFrame:
    """Return DataFrame(study_id, path, super_label) for MIMIC-IV-ECG records with a usable gold label.
    root = the mimic-iv-ecg version dir (contains record_list.csv, machine_measurements.csv, files/)."""
    rl = pd.read_csv(os.path.join(root, "record_list.csv"))        # subject_id, study_id, file_name, path
    mm = pd.read_csv(os.path.join(root, "machine_measurements.csv"))
    rep_cols = [c for c in mm.columns if c.startswith("report_")]
    if not rep_cols:
        raise SystemExit("machine_measurements.csv has no report_* columns; cannot derive gold labels.")
    mm["report_text"] = mm.apply(_concat_reports, axis=1)
    mm["super_label"] = mm["report_text"].apply(lambda s: report_to_super(s, strict=strict))
    mm = mm[mm.super_label >= 0][["study_id", "super_label", "report_text"]]
    df = rl.merge(mm, on="study_id", how="inner")
    df = df.drop_duplicates("study_id").reset_index(drop=True)
    if n and len(df) > n:
        # class-stratified subsample so rare superclasses survive
        df = (df.groupby("super_label", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max(1, n // len(SUPER)) * 3), random_state=seed))
                .sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True))
    return df


# ---------------------------------------------------------------- waveform loading ----------------------
def _reorder_leads(sig: np.ndarray, sig_name) -> np.ndarray:
    """Reorder (T,12) MIMIC signal columns to CANON_LEADS. Robust to case / 'aVR' vs 'AVR'."""
    up = [str(s).upper().strip() for s in sig_name]
    idx = []
    for lead in CANON_LEADS:
        idx.append(up.index(lead) if lead in up else None)
    if any(i is None for i in idx):                     # fall back: assume already canonical order
        return sig[:, :12]
    return sig[:, idx]


def read_waveform_mimic(root: str, path: str, target_len: int = 1000) -> np.ndarray:
    """Return (target_len, 12) float32 at 100 Hz in CANON lead order from one MIMIC record."""
    import wfdb
    from scipy.signal import resample_poly
    sig, fields = wfdb.rdsamp(os.path.join(root, path))             # (5000,12) @500 Hz typically
    sig = np.nan_to_num(sig.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    sig = _reorder_leads(sig, fields.get("sig_name", CANON_LEADS))
    fs = int(fields.get("fs", 500))
    if fs != 100:
        from math import gcd
        g = gcd(fs, 100)
        sig = resample_poly(sig, up=100 // g, down=fs // g, axis=0)
    if sig.shape[0] >= target_len:
        sig = sig[:target_len]
    else:
        sig = np.pad(sig, ((0, target_len - sig.shape[0]), (0, 0)))
    return sig.astype(np.float32)                                   # (1000,12)


def preload_mimic(root: str, df: pd.DataFrame, target_len: int = 1000):
    """(N,12,1000) per-lead z-normalized (matching ecg_student.preload) + a kept-index array.
    Records whose WFDB files are missing/corrupt are skipped; the caller subsets its labels by `keep`
    so signals and gold stay aligned (the download can be a couple of files short of the selected set)."""
    Xs, keep, bad = [], [], 0
    for i, path in enumerate(df.path.tolist()):
        try:
            sig = read_waveform_mimic(root, path, target_len)      # (1000,12)
        except Exception:
            bad += 1
            continue
        sig = (sig - sig.mean(0)) / (sig.std(0) + 1e-6)
        Xs.append(sig.T.astype(np.float32)); keep.append(i)
        if i % 500 == 0:
            print(f"  [mimic] preloaded {i}/{len(df)}", flush=True)
    if bad:
        print(f"  [mimic] skipped {bad} unreadable record(s)", flush=True)
    return np.asarray(Xs, np.float32), np.asarray(keep, int)


# ---------------------------------------------------------------- self-test -----------------------------
def _selftest():
    cases = [
        ("Normal ECG. Normal sinus rhythm.", "NORM"),
        ("Anteroseptal myocardial infarction, age undetermined", "MI"),
        ("Left bundle branch block", "CD"),
        ("Left ventricular hypertrophy with repolarization abnormality", -1),   # HYP + STTC -> ambiguous, drop
        ("Nonspecific ST and T wave abnormality", "STTC"),
        ("Atrial fibrillation with controlled ventricular response", -1),       # rhythm only -> drop
        ("", -1),
    ]
    ok = True
    for text, want in cases:
        got = report_to_super(text, strict=True)
        wi = _SIDX[want] if isinstance(want, str) else want
        flag = "ok" if got == wi else "FAIL"
        if got != wi:
            ok = False
        print(f"  [{flag}] want={want!s:6} got={got:2d}  :: {text[:50]}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="", help="mimic-iv-ecg version dir (record_list.csv, machine_measurements.csv, files/)")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--strict", type=int, default=1)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--emit_paths", default="", help="write .hea/.dat relative paths of the selected records "
                    "to this file for a light wget-only-what-we-use download")
    ap.add_argument("--base_url", default="https://physionet.org/files/mimic-iv-ecg/1.0/",
                    help="prefix for emit_paths URLs (set empty to emit bare relative paths)")
    a = ap.parse_args()
    if a.selftest or (not a.root):
        _selftest()
    else:
        df = load_mimic_meta(a.root, n=a.n, seed=0, strict=bool(a.strict))
        print(f"[mimic] {len(df)} records with gold label; distribution:")
        print(df.super_label.map({i: s for s, i in _SIDX.items()}).value_counts().to_string())
        if a.emit_paths:
            with open(a.emit_paths, "w") as fh:
                for p in df.path.tolist():
                    for ext in (".hea", ".dat"):
                        fh.write(f"{a.base_url}{p}{ext}\n")
            print(f"[mimic] wrote {len(df)*2} download URLs -> {a.emit_paths}  "
                  f"(wget -i {a.emit_paths} -x -nH --cut-dirs=3 to fetch only the sampled records)")
