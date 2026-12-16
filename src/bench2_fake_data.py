"""bench2_fake_data.py - FAKE inputs for a laptop end-to-end test of the bench2 chain (never used for results).
Builds on bench_fake_data (PTB-XL + MESA) and adds: sex/age + rare SCP codes in the PTB-XL CSV, a fake APTOS folder
(train_images/*.png) with a headline-teacher CSV, a fake HAM10000 folder (metadata + jpgs) with a teacher CSV.
  python bench2_fake_data.py /tmp/fake2"""
import os, sys, ast
import numpy as np
import pandas as pd
from PIL import Image
from bench_fake_data import make_ptbxl, make_mesa


def add_ptbxl_extras(root, seed=3):
    rng = np.random.default_rng(seed)
    p = os.path.join(root, "ptbxl_database.csv"); df = pd.read_csv(p)
    df["sex"] = rng.integers(0, 2, len(df)); df["age"] = rng.integers(25, 85, len(df))
    extra = ["1AVB", "WPW", "CLBBB", "CRBBB", "LAFB", "LVH", "LMI", "ILMI"]
    codes = []
    for s in df["scp_codes"]:
        d = ast.literal_eval(s)
        for c in extra:
            if rng.random() < 0.25:
                d[c] = 50.0
        codes.append(str(d))
    df["scp_codes"] = codes; df.to_csv(p, index=False)


def make_images(root, n, kind, rng):
    os.makedirs(root, exist_ok=True)
    for i in range(n):
        a = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        Image.fromarray(a).save(os.path.join(root, f"{kind}_{i:05d}." + ("png" if kind == "dr" else "jpg")))


def make_aptos(base, n=80, seed=4):
    rng = np.random.default_rng(seed); d = os.path.join(base, "aptos", "train_images")
    make_images(d, n, "dr", rng)
    y = rng.integers(0, 5, n); ps = np.where(rng.random(n) < 0.6, y, rng.integers(0, 5, n))
    pd.DataFrame({"id_code": [f"dr_{i:05d}" for i in range(n)], "pseudo": ps, "real": y}).to_csv(
        os.path.join(base, "dr_pseudo.csv"), index=False)


def make_ham(base, n=90, seed=5):
    rng = np.random.default_rng(seed); d = os.path.join(base, "ham", "HAM10000_images_part_1")
    make_images(d, n, "skin", rng)
    cls = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    y = rng.choice(7, n, p=[.08, .1, .12, .1, .12, .38, .1])
    pd.DataFrame({"image_id": [f"skin_{i:05d}" for i in range(n)], "lesion_id": [f"HAM_{i // 2:05d}" for i in range(n)],
                  "dx": [cls[c] for c in y]}).to_csv(os.path.join(base, "ham", "HAM10000_metadata.csv"), index=False)
    ps = np.where(rng.random(n) < 0.4, y, rng.integers(0, 7, n))
    pd.DataFrame({"image_id": [f"skin_{i:05d}" for i in range(n)], "pseudo": ps, "real": y}).to_csv(
        os.path.join(base, "skin_pseudo.csv"), index=False)


if __name__ == "__main__":
    base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake2"
    make_ptbxl(os.path.join(base, "ptbxl")); add_ptbxl_extras(os.path.join(base, "ptbxl"))
    make_mesa(os.path.join(base, "mesa")); make_aptos(base); make_ham(base)
    print("fake bench2 data ->", base)
