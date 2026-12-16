"""bench3_fake_data.py - FAKE inputs for a laptop end-to-end test of the bench3 chain (never used for results).
Adds to bench2_fake_data: fake Chapman/Ningbo WFDB records with SNOMED comments, fake Messidor-2 / IDRiD parquet,
fake ISIC-2019 zip + CSVs, and a 4-channel (EEG/EOG-L/EOG-R/EMG) version of the fake MESA nights.
  python bench3_fake_data.py /tmp/fake3"""
import os, sys, io, glob, zipfile
import numpy as np
import pandas as pd
from PIL import Image
from bench2_fake_data import add_ptbxl_extras, make_aptos, make_ham
from bench_fake_data import make_ptbxl, make_mesa, ecg_signal


def make_chapman(root, n=60, seed=7):
    import wfdb
    rng = np.random.default_rng(seed); d = os.path.join(root, "WFDBRecords", "01", "010"); os.makedirs(d, exist_ok=True)
    codes = [426783006, 426177001, 427084000, 164889003, 270492004, 59118001, 164873001, 164934002, 164865005, 17338001]
    for i in range(n):
        cls = int(rng.integers(0, 5)); dx = {426783006} | set(rng.choice(codes, int(rng.integers(0, 3))).tolist())
        wfdb.wrsamp(f"JS{i:05d}", fs=500, units=["mV"] * 12, sig_name=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
                    p_signal=ecg_signal(500, cls, rng), fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=d,
                    comments=[f"Age: {int(rng.integers(20, 90))}", f"Sex: {'Female' if rng.random() < .5 else 'Male'}",
                              "Dx: " + ",".join(map(str, sorted(dx)))])


def _png(rng, h=96, w=128):
    b = io.BytesIO(); Image.fromarray((rng.random((h, w, 3)) * 255).astype(np.uint8)).save(b, format="PNG"); return b.getvalue()


def make_fundus_parquet(root, n_train, n_test, seed):
    rng = np.random.default_rng(seed); os.makedirs(root, exist_ok=True)
    for split, n in (("train", n_train), ("test", n_test)):
        if n:
            pd.DataFrame({"image": [{"bytes": _png(rng), "path": None} for _ in range(n)],
                          "label": rng.integers(0, 5, n)}).to_parquet(os.path.join(root, f"{split}-00000-of-00001.parquet"))


def make_isic(root, n=70, seed=9):
    rng = np.random.default_rng(seed); os.makedirs(root, exist_ok=True)
    cols = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
    ids = [f"ISIC_{i:07d}" for i in range(n)]
    with zipfile.ZipFile(os.path.join(root, "ISIC_2019_Training_Input.zip"), "w") as z:
        for i in ids:
            b = io.BytesIO(); Image.fromarray((rng.random((90, 120, 3)) * 255).astype(np.uint8)).save(b, format="JPEG")
            z.writestr(f"ISIC_2019_Training_Input/{i}.jpg", b.getvalue())
    Y = np.zeros((n, 9)); Y[np.arange(n), rng.choice(9, n, p=[.15, .4, .1, .06, .1, .05, .06, .05, .03])] = 1
    pd.DataFrame(Y, columns=cols).assign(image=ids)[["image"] + cols].to_csv(os.path.join(root, "ISIC_2019_Training_GroundTruth.csv"), index=False)
    les = [("HAM_%07d" % i) if i < 10 else (("BCN_%07d" % (i // 2)) if i % 3 else "") for i in range(n)]
    pd.DataFrame({"image": ids, "age_approx": rng.integers(20, 85, n), "anatom_site_general": "back", "lesion_id": les,
                  "sex": rng.choice(["male", "female"], n)}).to_csv(os.path.join(root, "ISIC_2019_Training_Metadata.csv"), index=False)


def make_mesa_mm(src, dst, seed=11):
    rng = np.random.default_rng(seed); os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "*.npz"))):
        d = np.load(p); eeg = d["sig"][:, 0].astype(np.float32); y = d["y"]
        n = len(y); eog = rng.standard_normal((n, 6000)); eog2 = rng.standard_normal((n, 6000)); emg = rng.standard_normal((n, 6000))
        rem = y == 4; t = np.arange(6000) / 200
        eog[rem] += 2 * np.sign(np.sin(2 * np.pi * 0.7 * t)); eog2[rem] -= 2 * np.sign(np.sin(2 * np.pi * 0.7 * t)); emg[rem] *= 0.2
        emg[y == 0] *= 3
        sig = np.stack([eeg, eog, eog2, emg], 1).astype(np.float16)
        np.savez_compressed(os.path.join(dst, os.path.basename(p)), sig=sig, y=y, subject=str(d["subject"]), sfreq=200,
                            channels=np.array(["eeg", "eog", "eog2", "emg"]))


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake3"
    make_ptbxl(os.path.join(base, "ptbxl")); add_ptbxl_extras(os.path.join(base, "ptbxl"))
    make_mesa(os.path.join(base, "mesa")); make_mesa_mm(os.path.join(base, "mesa"), os.path.join(base, "mesa_mm"))
    make_aptos(base); make_ham(base)
    make_chapman(os.path.join(base, "chapman", "ecg-arrhythmia-1.0.0"))
    make_fundus_parquet(os.path.join(base, "messidor"), 40, 0, 12); make_fundus_parquet(os.path.join(base, "idrid"), 30, 12, 13)
    make_isic(os.path.join(base, "isic"))
    print("fake bench3 data ->", base)
