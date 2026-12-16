"""physioomni_perceiver.py - L1 perception layer (signals) for the unified glass-box framework.

A thin, frozen wrapper around the open PhysioOmni encoder (Weibang/PhysioOmni; Jiang et al.,
arXiv:2504.19596). PhysioOmni is a signal-NATIVE transformer with NO text tower: it perceives the raw
waveform and returns an embedding, it CANNOT read a manual. The manual's named findings / decision live in
signal_findings.py (L1.5) and manual_rules.py (L2). See docs/framework_physioomni_unified.md.

Everything below is matched to PhysioOmni's OWN pretraining pipeline (repo prepare_dataset/*.py +
dataset.py + the released checkpoint), because a frozen encoder only works on inputs from its training
distribution:
  * units: signals are taken in MICROVOLTS (mne get_data(units='uV')) and then divided by 100.
  * EEG : 200 Hz, 0.1-75 Hz, 200-sample (1 s) patches,  EEG_encoder (n_embd=200, conv->200, no linear)
  * ECG : 500 Hz, 0.5-60 Hz + 50 Hz notch, 100-sample (0.2 s) patches, ECG_encoder (n_embd=100, conv->104
          then Linear 104->100). PhysioOmni has ONE generic 'ECG' channel; for 12-lead PTB-XL we embed each
          lead separately with that channel id and concatenate (12 x 100 = 1200-d), or use lead II only.
  * montage: input_chans = standard_1020.index(name) (MESA C4-M1 == 'C4-A1' -> 125; 'ECG' -> 102).
Source-unit conversion (x -> microvolts): PTB-XL is in mV -> x1000. Our MESA raw-EEG npz is per-recording
z-scored (units lost) -> APPROXIMATE microvolts by x EEG_ZSCORE_UV (typical sleep C4-M1 std ~30 uV); the
within-night relative amplitude (W vs N3) is preserved, the absolute level is an assumption (documented).

Leakage (docs 6): PhysioOmni pretrain = TUH/CAP/Sleep-EDF/DEAP/GX -> neither MESA nor PTB-XL. Clean.

CPU structure check (no weights/data):  python src/deep/physioomni_perceiver.py --selftest
"""
from __future__ import annotations
import os, glob, argparse
from fractions import Fraction
import numpy as np

HF_ID = "Weibang/PhysioOmni"
EEG_ZSCORE_UV = 30.0          # assumed microvolt std for z-scored MESA EEG (see docstring)

STANDARD_1020 = [
    'FP1', 'FPZ', 'FP2',
    'AF9', 'AF7', 'AF5', 'AF3', 'AF1', 'AFZ', 'AF2', 'AF4', 'AF6', 'AF8', 'AF10',
    'F9', 'F7', 'F5', 'F3', 'F1', 'FZ', 'F2', 'F4', 'F6', 'F8', 'F10',
    'FT9', 'FT7', 'FC5', 'FC3', 'FC1', 'FCZ', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10',
    'T9', 'T7', 'C5', 'C3', 'C1', 'CZ', 'C2', 'C4', 'C6', 'T8', 'T10',
    'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPZ', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10',
    'P9', 'P7', 'P5', 'P3', 'P1', 'PZ', 'P2', 'P4', 'P6', 'P8', 'P10',
    'PO9', 'PO7', 'PO5', 'PO3', 'PO1', 'POZ', 'PO2', 'PO4', 'PO6', 'PO8', 'PO10',
    'O1', 'OZ', 'O2', 'O9', 'CB1', 'CB2',
    'IZ', 'O10', 'T3', 'T5', 'T4', 'T6', 'M1', 'M2', 'A1', 'A2',
    'T1', 'T2', 'I1', 'I2', 'HEO', 'VEO', 'ECG', 'EMG', 'EMG2', 'EMG3', 'EMG4', 'EMG5', 'EMG6',
    'EMG7', 'EMG8', 'EMG9', 'EMG10', 'EMG11', 'EMG12',
    'F3-C3', 'F4-C4', 'F7-T3', 'F8-T4', 'FP1-F3', 'P3-O1', 'P4-O2', 'T3-T5', 'T4-T6',
    'C3-P3', 'C4-A1', 'C4-P4', 'F2-F4', 'FPZ-CZ', 'PZ-OZ', 'FP2-F4', 'F1-F3',
]
ECG_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def get_chans(ch_names):
    return [STANDARD_1020.index(n) for n in ch_names]


# per-modality spec = pretraining preprocessing (fs, band, notch, patch) + encoder config (checkpoint).
MOD = {
    "eeg_sleep": dict(fs=200, patch=200, band=(0.1, 75.0), notch=None, ch="C4-A1",
                      to_uv=EEG_ZSCORE_UV, enc="EEG_encoder", n_embd=200, emb_after_conv=200),
    "ecg":       dict(fs=500, patch=100, band=(0.5, 60.0), notch=50.0, ch="ECG",
                      to_uv=1000.0, enc="ECG_encoder", n_embd=100, emb_after_conv=104),
}


# ----------------------------------------------------------------- preprocessing (numpy/scipy only)
def _resample(x, fs_in, fs_out):
    """x [..., T] -> polyphase resample (anti-aliased)."""
    if fs_in == fs_out:
        return x
    from scipy.signal import resample_poly
    fr = Fraction(fs_out, fs_in).limit_denominator(1000)
    return resample_poly(x, fr.numerator, fr.denominator, axis=-1)


def _filter(x, fs, band, notch):
    from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt
    lo, hi = band
    hi = min(hi, 0.45 * fs)
    # order-2 zero-phase bandpass with long even-symmetric padding: short records (10 s ECG) otherwise get
    # edge transients from the 0.1-0.5 Hz high-pass (verified: gain 1.00 across the record, not 1.16).
    pad = min(x.shape[-1] - 1, int(5 * fs))
    sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, x, axis=-1, padtype="even", padlen=pad)
    if notch and notch < 0.5 * fs:
        b, a = iirnotch(notch, Q=30.0, fs=fs)
        y = filtfilt(b, a, y, axis=-1, padtype="even", padlen=pad)
    return y


def preprocess(sig, fs_in, modality):
    """Raw signal [C,T] in SOURCE units -> PhysioOmni input units (uV/100) at the modality's rate+band."""
    spec = MOD[modality]
    x = np.asarray(sig, np.float64)
    if x.ndim == 1:
        x = x[None, :]
    x = _resample(x, fs_in, spec["fs"])
    x = _filter(x, spec["fs"], spec["band"], spec["notch"])
    return (x * spec["to_uv"] / 100.0).astype(np.float32)


def to_patches(x, patch_len):
    """One channel [T] -> patches [n_patch, patch_len] and time indices."""
    nt = x.shape[-1] // patch_len
    if nt == 0:
        raise ValueError(f"signal too short: {x.shape[-1]} samples < one {patch_len}-sample patch")
    return x[: nt * patch_len].reshape(nt, patch_len), np.arange(nt, dtype=np.int64)


class PhysioOmniEncoder:
    """Frozen, MODALITY-SPECIFIC PhysioOmni L1 perceiver.

    leads (ECG only): tuple of lead names to embed separately and concatenate, e.g. ("II",) or ECG_LEADS.
    Output dim = len(leads) * n_embd for ECG, n_embd for sleep EEG.
    """

    def __init__(self, modality: str, ckpt_dir: str = "", device: str = "cpu", dry_run: bool = False,
                 leads=("II",), n_layer: int = 12, n_head: int = 10, out_chans: int = 8):
        assert modality in MOD, f"unknown modality {modality}"
        self.modality, self.device, self.dry = modality, device, dry_run
        spec = MOD[modality]
        self.n_embd = spec["n_embd"]
        self.leads = tuple(leads) if modality == "ecg" else ("EEG",)
        self.out_dim = self.n_embd * len(self.leads)
        self.ch_idx = get_chans([spec["ch"]])[0]
        if dry_run:
            return
        import torch
        from model import NeuralTransformer                          # PhysioOmni repo on PYTHONPATH
        from model.neural_transformer import NTConfig
        cfg = NTConfig(num_classes=0, in_chans=1, out_chans=out_chans, patch_size=spec["patch"],
                       emb_after_conv_size=spec["emb_after_conv"], n_embd=spec["n_embd"],
                       n_layer=n_layer, n_head=n_head, use_mean_pooling=False)
        self.torch = torch
        self.model = NeuralTransformer(cfg)
        if ckpt_dir == "random":                     # local CPU tests only: real architecture, no weights
            print(f"[physioomni:{spec['enc']}] RANDOM INIT (ckpt_dir='random', tests only)", flush=True)
            self.model.eval().to(device)
            return
        full = self._load_state(ckpt_dir)
        pre = spec["enc"] + "."
        enc = {k[len(pre):]: v for k, v in full.items() if k.startswith(pre)}
        if not enc:
            raise KeyError(f"no tensors with prefix '{pre}' in checkpoint (keys like {list(full)[:3]})")
        miss, unexp = self.model.load_state_dict(enc, strict=False)
        print(f"[physioomni:{spec['enc']}] loaded {len(enc)} tensors (n_embd={spec['n_embd']}, "
              f"patch={spec['patch']}@{spec['fs']}Hz, leads={len(self.leads)}) | missing={len(miss)} "
              f"unexpected={len(unexp)}", flush=True)
        self.model.eval().to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _load_state(self, ckpt_dir):
        from huggingface_hub import snapshot_download
        d = ckpt_dir or snapshot_download(HF_ID)
        st = glob.glob(os.path.join(d, "*.safetensors"))
        if st:
            from safetensors.torch import load_file
            return load_file(st[0])
        pt = glob.glob(os.path.join(d, "*.pt")) + glob.glob(os.path.join(d, "*.pth")) + \
            glob.glob(os.path.join(d, "*.bin"))
        pt = [p for p in pt if "vq" not in os.path.basename(p).lower()]     # never the VQ tokenizer
        pt.sort(key=lambda p: (0 if "physioomni" in os.path.basename(p).lower() else 1, p))
        if not pt:
            raise FileNotFoundError(f"no encoder checkpoint (excluding VQ) under {d}")
        try:                           # PyTorch 2.6+ defaults weights_only=True; ckpt holds a numpy scalar
            sd = self.torch.load(pt[0], map_location="cpu", weights_only=False)
        except TypeError:
            sd = self.torch.load(pt[0], map_location="cpu")
        return sd.get("model", sd.get("state_dict", sd))

    # ----------------------------------------------------------------- sequences
    def _sequences(self, sig, fs_in):
        """One record -> list of (patches [n,patch], times [n]) sequences, one per lead."""
        spec = MOD[self.modality]
        x = np.asarray(sig, np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if self.modality == "ecg":
            if x.shape[0] >= 12:
                rows = [ECG_LEADS.index(l) for l in self.leads]
                x = x[rows]
            else:                                    # single-lead input: use it for every requested lead
                x = np.repeat(x[:1], len(self.leads), 0)
        else:
            x = x[:1]                                # sleep: the single EEG channel
        xp = preprocess(x, fs_in, self.modality)    # [L, T'] in uV/100
        return [to_patches(xp[i], spec["patch"]) for i in range(xp.shape[0])]

    def embed_many(self, sigs, fs_in, bs=1024, progress=False):
        """List of raw records -> [N, out_dim]. Batched on the device; sequences grouped by length."""
        seqs, owner = [], []
        for i, s in enumerate(sigs):
            for p, t in self._sequences(s, fs_in):
                seqs.append((p, t)); owner.append(i)
        L = len(self.leads)
        out = np.zeros((len(sigs), L, self.n_embd), np.float32)
        lead_pos = np.zeros(len(seqs), int)
        cnt = {}
        for k, o in enumerate(owner):
            lead_pos[k] = cnt.get(o, 0); cnt[o] = lead_pos[k] + 1
        by_len = {}
        for k, (p, _) in enumerate(seqs):
            by_len.setdefault(p.shape[0], []).append(k)
        done = 0
        for n, ks in by_len.items():
            for j in range(0, len(ks), bs):
                kb = ks[j:j + bs]
                X = np.stack([seqs[k][0] for k in kb])                    # [B, n, patch]
                T = np.stack([seqs[k][1] for k in kb])                    # [B, n]
                C = np.full(T.shape, self.ch_idx, np.int64)
                Z = self._forward(X, C, T)                                # [B, n_embd]
                for z, k in zip(Z, kb):
                    out[owner[k], lead_pos[k]] = z
                done += len(kb)
                if progress and (done // bs) % 20 == 0:
                    print(f"    embedded {done}/{len(seqs)} sequences", flush=True)
        return out.reshape(len(sigs), L * self.n_embd)

    def _forward(self, X, C, T):
        if self.dry:
            r = np.random.default_rng(1)
            W = r.standard_normal((X.shape[-1], self.n_embd)).astype(np.float32) / np.sqrt(X.shape[-1])
            return (X @ W).mean(1) + 0.01 * T.mean(1, keepdims=True)
        t = self.torch
        with t.no_grad():
            z = self.model.forward_features(t.from_numpy(X).to(self.device),
                                            input_chans=t.from_numpy(C).to(self.device),
                                            input_times=t.from_numpy(T).to(self.device))
        return z.float().cpu().numpy()

    # convenience wrappers used by signal_findings.py
    def embed(self, sig, fs_in):
        return self.embed_many([sig], fs_in)[0]

    def embed_batch(self, sigs, fs_in):
        return self.embed_many(sigs, fs_in)


def _selftest():
    print("[selftest] PhysioOmni perceiver (dry_run; no weights/data) ---")
    print(f"  montage: 'C4-A1'={get_chans(['C4-A1'])[0]}  'ECG'={get_chans(['ECG'])[0]}")
    # preprocessing units: 1 mV ECG sine -> 1000 uV -> /100 = 10
    t = np.arange(1000) / 100.0
    x = preprocess(np.sin(2 * np.pi * 5 * t)[None], 100, "ecg")
    print(f"  ECG 1 mV 5 Hz sine @100Hz -> {x.shape} @500Hz, peak~{np.abs(x[0, 500:-500]).max():.1f} (expect ~10)")
    assert x.shape == (1, 5000) and 8 < np.abs(x[0, 500:-500]).max() < 11
    eeg = PhysioOmniEncoder("eeg_sleep", dry_run=True)
    Z = eeg.embed_many([np.random.default_rng(i).standard_normal((1, 6000)).astype(np.float32) for i in range(3)], 200)
    print(f"  EEG 3 epochs (30s@200Hz) -> {Z.shape}  (expect (3,200))")
    e1 = PhysioOmniEncoder("ecg", dry_run=True)
    e12 = PhysioOmniEncoder("ecg", dry_run=True, leads=ECG_LEADS)
    recs = [np.random.default_rng(i).standard_normal((12, 1000)).astype(np.float32) for i in range(4)]
    print(f"  ECG lead II: {e1.embed_many(recs, 100).shape} (expect (4,100)) | 12-lead: "
          f"{e12.embed_many(recs, 100).shape} (expect (4,1200))")
    assert Z.shape == (3, 200) and e12.embed_many(recs, 100).shape == (4, 1200)
    print("  [ok] pretraining-matched preprocessing + batched per-lead embedding wired.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        _selftest()
    else:
        print("import this module, or run --selftest.")
