"""
extract_spectrograms.py - LOCAL step: turn raw EDF into per-recording spectrogram tensors
for the R2 stack. Runs on your laptop (needs mne, numpy, scipy). Nothing is uploaded here.

Two modes:
  --probe   : read ONE recording per dataset, print the full channel list, the EEG/EOG/EMG
              channels it WOULD pick, and the label file it found (with a head preview).
              Use this FIRST and paste the output back so we lock the channel/label mapping.
  (default) : full extraction -> results/spec_<dataset>/<subject>.npz
              each npz: spec (n_epochs, 3, F, T) float16, y (n_epochs,) int8 (labels, eval-only),
              subject (str). Per-recording z-normalized per channel/freq (the Phase-1 lesson).

Usage:
  python src/deep/extract_spectrograms.py --root "D:\\data\\Sleep" --datasets mesa ccshs stages --probe
  python src/deep/extract_spectrograms.py --root "D:\\data\\Sleep" --datasets mesa --out results
"""
from __future__ import annotations
import os, glob, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
EPOCH_SEC = 30
TARGET_SFREQ = 100          # resample all channels to 100 Hz before STFT
SPEC_F = 64                 # frequency bins kept (0..~40 Hz band is where sleep info lives)
SPEC_FMAX = 40.0
PATCH = 8                   # crop (F,T) to multiples of this so the ViT patch-embed is exact

# ---------------------------------------------------------------------------
# Per-dataset channel spec. A value is either a channel name (already referenced)
# or a (active, reference) tuple meaning active-minus-reference. Lists = try in order.
# These are PROPOSED; --probe prints the real channel names so we confirm/fix them.
# ---------------------------------------------------------------------------
CHANNEL_SPEC = {
    "mesa":  {"eeg": ["EEG3", "EEG1", "EEG2"], "eog": ["EOG-L", "EOG-R"], "emg": ["EMG"]},
    "ccshs": {"eeg": [("C4", "A1"), ("C3", "A2")], "eog": [("LOC", "A2"), ("ROC", "A1")],
              "emg": ["EMG", "EMG1", "EMG2", "EMG3", "CHIN", "Chin"]},
    "stages":{"eeg": ["C4M1", "C3M2"], "eog": ["E1M2", "E2M2"],
              "emg": ["chin", "Chin", "cchin_l", "EMG", "CHIN1-CHIN2"]},
    "fdcsr": {"eeg": ["C4 A1", "C3 A2"], "eog": ["LOC A2", "ROC A1"], "emg": ["EMG sm", "EMG"]},
}
# Label source: 'profusion' = <id>-profusion.xml ; 'csv' = a per-recording scoring csv (format TBD).
LABEL_SOURCE = {"mesa": "profusion", "ccshs": "profusion", "stages": "csv", "fdcsr": "csv"}
STAGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}  # profusion codes -> W,N1,N2,N3,REM


def _find(raw_names, cand):
    """Resolve a channel spec against actual EDF channel names (case/space-insensitive)."""
    norm = {n.lower().replace(" ", "").replace("-", ""): n for n in raw_names}
    def one(c):
        key = c.lower().replace(" ", "").replace("-", "")
        return norm.get(key)
    for c in (cand if isinstance(cand, list) else [cand]):
        if isinstance(c, tuple):
            a, b = one(c[0]), one(c[1])
            if a and b:
                return ("bipolar", a, b)
        else:
            n = one(c)
            if n:
                return ("mono", n)
    return None


def list_recordings(root, dataset):
    d = os.path.join(root, dataset)
    return sorted(glob.glob(os.path.join(d, "**", "*.edf"), recursive=True) +
                  glob.glob(os.path.join(d, "**", "*.rec"), recursive=True))


def find_label_file(edf_path, dataset):
    stem = os.path.splitext(os.path.basename(edf_path))[0]
    d = os.path.dirname(edf_path); up = os.path.dirname(d)
    pats = []
    if LABEL_SOURCE[dataset] == "profusion":
        pats = [f"{stem}-profusion.xml", f"{stem}.xml"]
    else:
        pats = [f"{stem}.csv", f"{stem}*.csv", "scoredsleep.csv"]
    for base in (d, up, os.path.join(up, "labels"), os.path.join(up, "annotations")):
        for p in pats:
            hit = glob.glob(os.path.join(base, "**", p), recursive=True)
            if hit:
                return hit[0]
    return None


def probe(root, dataset):
    import mne
    recs = list_recordings(root, dataset)
    print(f"\n=== {dataset} ===  ({len(recs)} recordings)")
    if not recs:
        print("  no EDF found"); return
    edf = recs[0]
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    print(f"  example: {os.path.basename(edf)}")
    print(f"  sfreq={raw.info['sfreq']:.0f}  n_channels={len(raw.ch_names)}")
    print(f"  ALL channels: {raw.ch_names}")
    spec = CHANNEL_SPEC.get(dataset, {})
    for mod in ("eeg", "eog", "emg"):
        pick = _find(raw.ch_names, spec.get(mod, []))
        print(f"    {mod.upper():4s} -> {pick}")
    lab = find_label_file(edf, dataset)
    print(f"  label file: {lab}")
    if lab and lab.endswith(".csv"):
        try:
            with open(lab, encoding="utf-8", errors="ignore") as f:
                head = [next(f).rstrip() for _ in range(6)]
            print("  label head:"); [print("     ", h) for h in head]
        except Exception as e:
            print("  (could not read label head:", e, ")")


def get_channel(raw, pick):
    data = raw.get_data(picks=[pick[1]] if pick[0] == "mono" else [pick[1], pick[2]])
    return data[0] if pick[0] == "mono" else data[0] - data[1]


def spectrogram(sig, sfreq):
    from scipy.signal import stft
    from scipy.ndimage import zoom
    f, t, Z = stft(sig, fs=sfreq, nperseg=int(0.5 * sfreq), noverlap=int(0.25 * sfreq))
    S = np.log1p(np.abs(Z))
    S = S[f <= SPEC_FMAX]
    if S.shape[0] != SPEC_F:                      # resize freq axis to SPEC_F
        S = zoom(S, (SPEC_F / S.shape[0], 1.0), order=1)
    return S.astype(np.float32)


def parse_profusion(path):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    stages = None
    for child in root:
        if child.tag.lower().endswith("sleepstages"):
            stages = [int(s.text) for s in child]
    return np.array([STAGE_MAP.get(s, -1) for s in (stages or [])], dtype=np.int8)


def extract_recording(edf, dataset, out_dir):
    import mne
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    spec = CHANNEL_SPEC[dataset]
    picks = {m: _find(raw.ch_names, spec[m]) for m in ("eeg", "eog", "emg")}
    if any(v is None for v in picks.values()):
        print(f"  skip {os.path.basename(edf)}: missing {[m for m,v in picks.items() if v is None]}")
        return
    raw.resample(TARGET_SFREQ)
    chans = [get_channel(raw, picks[m]) for m in ("eeg", "eog", "emg")]
    n_per = EPOCH_SEC * TARGET_SFREQ
    n_ep = min(len(c) for c in chans) // n_per
    S = np.zeros((n_ep, 3, SPEC_F, 0), dtype=np.float32); frames = None
    cube = []
    for e in range(n_ep):
        chan_specs = []
        for c in chans:
            seg = c[e * n_per:(e + 1) * n_per]
            chan_specs.append(spectrogram(seg, TARGET_SFREQ))
        cube.append(np.stack(chan_specs))         # (3, F, T)
    X = np.stack(cube).astype(np.float32)         # (n_ep, 3, F, T)
    Fc = (X.shape[2] // PATCH) * PATCH; Tc = (X.shape[3] // PATCH) * PATCH
    X = X[:, :, :Fc, :Tc]                         # crop (F,T) to multiples of PATCH
    # per-recording z-norm per (channel, freq) — the Phase-1 representation lesson
    mu = X.mean((0, 3), keepdims=True); sd = X.std((0, 3), keepdims=True) + 1e-6
    X = ((X - mu) / sd).astype(np.float16)
    lab = find_label_file(edf, dataset)
    y = parse_profusion(lab) if (lab and LABEL_SOURCE[dataset] == "profusion") else np.full(n_ep, -1, np.int8)
    y = y[:len(X)] if len(y) >= len(X) else np.pad(y, (0, len(X) - len(y)), constant_values=-1)
    subj = os.path.splitext(os.path.basename(edf))[0]
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, subj + ".npz"), spec=X, y=y[:len(X)], subject=subj)
    print(f"  {subj}: {X.shape}  labeled={int((y[:len(X)]>=0).sum())}/{len(X)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\data\Sleep")
    ap.add_argument("--datasets", nargs="+", default=["mesa"])
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="max recordings per dataset (0=all)")
    ap.add_argument("--subjects_from", default="",
                    help="dir of <subject>.npz (e.g. results/raweeg_mesa): extract ONLY these subjects, so the "
                         "spectrogram student and the raw-EEG teacher cover the identical subject set")
    ap.add_argument("--skip_existing", action="store_true", help="resume: skip subjects already extracted")
    args = ap.parse_args()
    for ds in args.datasets:
        if args.probe:
            probe(args.root, ds)
        else:
            recs = list_recordings(args.root, ds)
            if args.subjects_from:
                keep = {os.path.splitext(f)[0] for f in os.listdir(args.subjects_from) if f.endswith(".npz")}
                recs = [r for r in recs if os.path.splitext(os.path.basename(r))[0] in keep]
                print(f"[{ds}] restricted to {len(recs)}/{len(keep)} subjects from {args.subjects_from}")
            if args.limit:
                recs = recs[:args.limit]
            out = os.path.join(args.out, f"spec_{ds}")
            if args.skip_existing and os.path.isdir(out):
                done = {os.path.splitext(f)[0] for f in os.listdir(out) if f.endswith(".npz")}
                recs = [r for r in recs if os.path.splitext(os.path.basename(r))[0] not in done]
            print(f"[{ds}] extracting {len(recs)} recordings -> {out}")
            for edf in recs:
                try:
                    extract_recording(edf, ds, out)
                except Exception as e:
                    print(f"  ERROR {os.path.basename(edf)}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
