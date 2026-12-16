"""
extract_raw_eeg.py - LOCAL step: turn raw MESA EDF into per-recording RAW EEG epoch tensors at
200 Hz, for the signal-FM (BIOT / EEG-transformer) baseline on the sleep task.

Why a new extractor: our R2 pipeline stores SPECTROGRAMS (STFT @ 100 Hz). A biosignal foundation
model (BIOT, LaBraM, ...) instead consumes the RAW waveform resampled to 200 Hz. This script reuses
the SAME channel + label mapping we already validated in extract_spectrograms.py, but writes the raw
30 s epochs (C4-M1 EEG) at 200 Hz so BIOT can be fine-tuned as a strong, sleep-native baseline.

Governance: runs LOCALLY on your laptop (needs mne, numpy). Nothing is uploaded here; only the
derived raw-epoch npz are later copied to Snellius/SURF (the approved compute), never to any API.

Subject naming matches extract_spectrograms.py (edf basename), so the finetune can reuse the SAME
canonical subject-disjoint split and evaluate BIOT on the SAME test subjects as ours/baseline.

Each output npz (results/raweeg_mesa/<subject>.npz):
  sig     (n_epochs, C, 6000) float16   # C=1 EEG (C4-M1) by default; 30 s @ 200 Hz = 6000 samples
  y       (n_epochs,)         int8      # W,N1,N2,N3,REM (0..4); -1 = unscored (eval/label-budget only)
  subject (str), sfreq=200, channels (list[str])

Usage (laptop):
  # 1) confirm the channel pick on ONE recording (prints EDF channel names + resolved EEG pick):
  python src/deep/extract_raw_eeg.py --root "D:\\data\\Sleep" --probe
  # 2) extract (start with a few hundred recordings; --limit 0 = all):
  python src/deep/extract_raw_eeg.py --root "D:\\data\\Sleep" --out results --limit 300
"""
from __future__ import annotations
import os, glob, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
EPOCH_SEC = 30
TARGET_SFREQ = 200          # BIOT / EEG-FM native rate (was 100 Hz for the spectrogram stack)
N_PER = EPOCH_SEC * TARGET_SFREQ   # 6000 samples / epoch

# Same MESA mapping as extract_spectrograms.py (EEG3 = C4-M1 is the standard sleep-staging lead).
# We keep EOG/EMG optional (--modalities) but default to EEG-only to match EEG-pretrained BIOT.
CHANNEL_SPEC = {
    "mesa":  {"eeg": ["EEG3", "EEG1", "EEG2"], "eog": ["EOG-L", "EOG-R"], "eog2": ["EOG-R"], "emg": ["EMG"]},
    "ccshs": {"eeg": [("C4", "A1"), ("C3", "A2")], "eog": [("LOC", "A2"), ("ROC", "A1")], "eog2": [("ROC", "A1")],
              "emg": ["EMG", "EMG1", "EMG2", "EMG3", "CHIN", "Chin"]},
    "stages":{"eeg": ["C4M1", "C3M2"], "eog": ["E1M2", "E2M2"],
              "emg": ["chin", "Chin", "cchin_l", "EMG", "CHIN1-CHIN2"]},
    "fdcsr": {"eeg": ["C4 A1", "C3 A2"], "eog": ["LOC A2", "ROC A1"], "emg": ["EMG sm", "EMG"]},
}
LABEL_SOURCE = {"mesa": "profusion", "ccshs": "profusion", "stages": "csv", "fdcsr": "csv"}
STAGE_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}  # profusion codes -> W,N1,N2,N3,REM


def _find(raw_names, cand):
    norm = {n.lower().replace(" ", "").replace("-", ""): n for n in raw_names}
    def one(c):
        return norm.get(c.lower().replace(" ", "").replace("-", ""))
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


def get_channel(raw, pick):
    data = raw.get_data(picks=[pick[1]] if pick[0] == "mono" else [pick[1], pick[2]])
    return data[0] if pick[0] == "mono" else data[0] - data[1]


def parse_profusion(path):
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    stages = None
    for child in root:
        if child.tag.lower().endswith("sleepstages"):
            stages = [int(s.text) for s in child]
    return np.array([STAGE_MAP.get(s, -1) for s in (stages or [])], dtype=np.int8)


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
        print(f"    {mod.upper():4s} -> {_find(raw.ch_names, spec.get(mod, []))}")
    print(f"  label file: {find_label_file(edf, dataset)}")


def extract_recording(edf, dataset, out_dir, modalities):
    import mne
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    spec = CHANNEL_SPEC[dataset]
    picks = {m: _find(raw.ch_names, spec[m]) for m in modalities}
    if any(v is None for v in picks.values()):
        print(f"  skip {os.path.basename(edf)}: missing {[m for m,v in picks.items() if v is None]}")
        return
    need = sorted({c for v in picks.values() for c in v[1:]})
    raw.pick(need)                                          # load + resample only the channels we store
    raw.load_data()
    raw.resample(TARGET_SFREQ)                              # -> 200 Hz
    chans = [get_channel(raw, picks[m]) for m in modalities]  # list of 1-D arrays
    n_ep = min(len(c) for c in chans) // N_PER
    if n_ep < 1:
        print(f"  skip {os.path.basename(edf)}: too short"); return
    cube = np.stack([np.stack([c[e*N_PER:(e+1)*N_PER] for c in chans])   # (C, 6000)
                     for e in range(n_ep)]).astype(np.float32)           # (n_ep, C, 6000)
    # per-recording, per-channel z-norm (the Phase-1 representation lesson; robust across nights)
    mu = cube.mean((0, 2), keepdims=True); sd = cube.std((0, 2), keepdims=True) + 1e-6
    cube = ((cube - mu) / sd).astype(np.float16)
    lab = find_label_file(edf, dataset)
    y = parse_profusion(lab) if (lab and LABEL_SOURCE[dataset] == "profusion") else np.full(n_ep, -1, np.int8)
    y = y[:n_ep] if len(y) >= n_ep else np.pad(y, (0, n_ep - len(y)), constant_values=-1)
    subj = os.path.splitext(os.path.basename(edf))[0]
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, subj + ".npz"),
                        sig=cube, y=y.astype(np.int8), subject=subj,
                        sfreq=TARGET_SFREQ, channels=np.array(modalities))
    print(f"  {subj}: sig{cube.shape}  labeled={int((y>=0).sum())}/{n_ep}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\data\Sleep")
    ap.add_argument("--datasets", nargs="+", default=["mesa"])
    ap.add_argument("--modalities", nargs="+", default=["eeg"],
                    help="channels to store; default EEG-only (matches EEG-pretrained BIOT). "
                         "e.g. --modalities eeg eog emg")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="max recordings per dataset (0=all)")
    ap.add_argument("--subjects_from", default="", help="only recordings whose <subject>.npz exists in this folder "
                    "(e.g. results/raweeg_mesa -> the same 270 nights as the EEG-only extraction)")
    ap.add_argument("--out_name", default="", help="output folder name under --out (default raweeg_<dataset>)")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()
    for ds in args.datasets:
        if args.probe:
            probe(args.root, ds); continue
        recs = list_recordings(args.root, ds)
        if args.subjects_from:
            keep = {os.path.splitext(f)[0] for f in os.listdir(args.subjects_from) if f.endswith(".npz")}
            recs = [r for r in recs if os.path.splitext(os.path.basename(r))[0] in keep]
        if args.limit:
            recs = recs[:args.limit]
        out = os.path.join(args.out, args.out_name or f"raweeg_{ds}")
        if args.skip_existing:
            recs = [r for r in recs if not os.path.exists(os.path.join(out, os.path.splitext(os.path.basename(r))[0] + ".npz"))]
        print(f"[{ds}] extracting {len(recs)} recordings @ {TARGET_SFREQ} Hz -> {out}")
        for edf in recs:
            try:
                extract_recording(edf, ds, out, args.modalities)
            except Exception as e:
                print(f"  ERROR {os.path.basename(edf)}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
