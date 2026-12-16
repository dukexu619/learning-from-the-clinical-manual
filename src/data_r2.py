"""
data_r2.py - datasets over the extracted spectrogram .npz files (from extract_spectrograms.py).
Subject-disjoint splits; label-free where required.

IMPORTANT (perf): spectrograms are pre-loaded into RAM once at construction, so there is NO disk
I/O during training. This avoids shared-scratch stalls that otherwise deadlock multi-GPU NCCL
collectives. MESA train set ~12-13 GB in float16 — fine on a 737 GB H100 node (workers share it
copy-on-write via fork).

Each recording npz: spec (n_epochs, 3, F, T) float16, y (n_epochs,) int8, subject (str).
"""
from __future__ import annotations
import os, glob
import numpy as np
try:                                   # torch only needed for the Dataset classes; keep the
    import torch                       # pure-numpy helpers (list/split) importable without it
    from torch.utils.data import Dataset
except Exception:
    torch = None
    Dataset = object


def list_recordings(spec_dir, datasets):
    paths = []
    for ds in datasets:
        paths += sorted(glob.glob(os.path.join(spec_dir, f"spec_{ds}", "*.npz")))
    return paths


def split_subjects(paths, frac_train=0.5, seed=20240619):
    """Split by recording (subject) id — disjoint train vs eval."""
    items = sorted({os.path.splitext(os.path.basename(p))[0]: p for p in paths}.items())
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(items))
    k = int(len(items) * frac_train)
    return [items[i][1] for i in idx[:k]], [items[i][1] for i in idx[k:]]


# One canonical dev/test partition used by EVERY component (MAE, generator, annotator)
# so no test subject is ever seen — even unlabeled — by any trained module.
def dev_test_split(spec_dir, datasets, seed=20240619, frac_dev=0.5):
    paths = list_recordings(spec_dir, datasets)
    return split_subjects(paths, frac_train=frac_dev, seed=seed)


class EpochSpectrograms(Dataset):
    """All 30s epochs pre-loaded into one in-RAM array (for MAE / discriminator pool)."""
    def __init__(self, paths, labeled_only=False):
        Xs, ys = [], []
        for p in paths:
            d = np.load(p)
            spec, y = d["spec"], d["y"].astype(np.int64)
            if labeled_only:
                m = y >= 0; spec, y = spec[m], y[m]
            Xs.append(spec); ys.append(y)
        self.X = np.concatenate(Xs) if Xs else np.empty((0, 3, 64, 120), np.float16)   # (N,3,F,T) f16
        self.y = np.concatenate(ys) if ys else np.empty((0,), np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i].astype(np.float32)), int(self.y[i])


class SequenceSpectrograms(Dataset):
    """Contiguous L-epoch windows within a recording (for the sequence annotator).
    Recordings are pre-loaded into RAM; windows just index into them."""
    def __init__(self, paths, seq_len=20, stride=None):
        self.seq_len = seq_len
        stride = stride or seq_len
        self.recs = []              # list of (spec f16, y int64)
        self.windows = []           # (rec_idx, start)
        for p in paths:
            d = np.load(p)
            spec, y = d["spec"], d["y"].astype(np.int64)
            ri = len(self.recs); self.recs.append((spec, y))
            for s in range(0, len(y) - seq_len, stride):
                self.windows.append((ri, s))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        ri, s = self.windows[i]; spec, y = self.recs[ri]; L = self.seq_len
        return torch.from_numpy(spec[s:s + L].astype(np.float32)), torch.from_numpy(y[s:s + L])
