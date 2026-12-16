"""bench_fake_data.py - tiny FAKE PTB-XL (real WFDB files + CSVs) and FAKE MESA raw-EEG npz, so the whole
benchmark chain (prep -> run -> collect) can be exercised end to end on a laptop CPU before submitting.
Never used for results. Usage: python bench_fake_data.py /tmp/fake  -> /tmp/fake/ptbxl, /tmp/fake/mesa"""
import os, sys
import numpy as np
import pandas as pd

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODE = {0: "NORM", 1: "IMI", 2: "NDT", 3: "CLBBB", 4: "LVH"}


def ecg_signal(fs, cls, rng, sec=10):
    t = np.arange(sec * fs) / fs
    beats = np.zeros_like(t)
    for c in np.arange(0.3, sec, 60 / 70):                      # ~70 bpm R peaks
        beats += np.exp(-((t - c) / (0.012 if cls != 3 else 0.03)) ** 2) * (1.0 if cls != 4 else 2.2)
    sig = np.stack([beats * (0.6 + 0.08 * i) for i in range(12)], 1)
    if cls in (1, 2):
        sig[:, 7:10] += (0.2 if cls == 1 else -0.2)                # crude ST shift in V2-V4
    return (sig + 0.03 * rng.standard_normal(sig.shape)).astype(np.float64)


def make_ptbxl(root, n=90, seed=0):
    import wfdb
    rng = np.random.default_rng(seed); rows = []
    for i in range(1, n + 1):
        cls = int(rng.choice(5, p=[.45, .2, .15, .12, .08]))
        sub = f"{(i // 1000) * 1000:05d}"
        lr, hr = f"records100/{sub}/{i:05d}_lr", f"records500/{sub}/{i:05d}_hr"
        for fn, fs in ((lr, 100), (hr, 500)):
            d = os.path.join(root, os.path.dirname(fn)); os.makedirs(d, exist_ok=True)
            wfdb.wrsamp(os.path.basename(fn), fs=fs, units=["mV"] * 12, sig_name=LEADS,
                        p_signal=ecg_signal(fs, cls, rng), fmt=["16"] * 12, adc_gain=[1000.0] * 12,
                        baseline=[0] * 12, write_dir=d)
        fold = 10 if i % 4 == 0 else int(rng.integers(1, 10))
        rows.append(dict(ecg_id=i, patient_id=1000 + i // 2, scp_codes=str({CODE[cls]: 100.0}),
                         strat_fold=fold, filename_lr=lr, filename_hr=hr))
    pd.DataFrame(rows).to_csv(os.path.join(root, "ptbxl_database.csv"), index=False)
    pd.DataFrame({"diagnostic_class": ["NORM", "MI", "STTC", "CD", "HYP"]},
                 index=["NORM", "IMI", "NDT", "CLBBB", "LVH"]).to_csv(os.path.join(root, "scp_statements.csv"))


def make_mesa(root, n_subj=8, seed=1):
    os.makedirs(root, exist_ok=True); rng = np.random.default_rng(seed)
    t = np.arange(6000) / 200
    for s in range(n_subj):
        n = 60; y = rng.choice(5, n, p=[.3, .07, .4, .13, .1]).astype(np.int8); y[:2] = -1
        freq = {0: 10, 1: 6, 2: 13, 3: 1.5, 4: 5}
        sig = np.stack([np.sin(2 * np.pi * freq[max(int(c), 0)] * t) + 0.3 * rng.standard_normal(6000) for c in y])
        sig = (sig - sig.mean()) / sig.std()
        np.savez_compressed(os.path.join(root, f"mesa-sleep-{s:04d}.npz"), sig=sig[:, None, :].astype(np.float16),
                            y=y, subject=f"mesa-sleep-{s:04d}", sfreq=200, channels=np.array(["EEG"]))


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake"
    make_ptbxl(os.path.join(base, "ptbxl")); make_mesa(os.path.join(base, "mesa"))
    print("fake data ->", base)
