"""bench3_prep.py - caches + label-free teachers for bench3 (docs/bench3_plan.md). Runs after bench_prep/bench2_prep
in the same $BENCH_DIR/<tag>. Each task is independent; a failing task is recorded in status3.json and skipped.

  ecg3     PTB-XL rhythm features + rhythm gold (AFIB/SBRAD/STACH/PVC), aligned to ecg_meta     -> ecg3_meta.npz
  chapman  Chapman-Shaoxing + Ningbo (45k, China): v2 + rhythm features, rule calls, CNN input, frozen PhysioOmni
           features, SNOMED gold (eval only), 50/50 adapt-pool / test split                     -> chapman_*.npz/npy
  mimic    MIMIC-IV-ECG (USA), only if the earlier ~8k records are still on disk                 -> mimic_*.npz/npy
  messidor / idrid   external fundus cohorts (France / India), ICDR 0-4                         -> <t>_meta.npz, <t>_img.npy
  isic     ISIC-2019 without HAM10000 (BCN + MSK sources), 7 HAM classes (SCC/UNK dropped)       -> isic_meta.npz, isic_img.npy
  sleepmm  MESA EEG + EOG-L + EOG-R + chin EMG (same nights/epochs as bench1), AASM multichannel rule ladder
                                                                                                -> sleepmm_x.npy, sleep3_meta.npz
  ecgimg   PTB-XL test records rendered as standard 12-lead ECG paper images (for the VLM-reads-the-ECG probe)
  demo     HAM10000 sex/age aligned to skin_meta (fairness analysis)                             -> skin3_demo.npz
No label is used to build any teacher; gold labels are stored for evaluation only.
"""
from __future__ import annotations
import os, io, sys, ast, glob, json, time, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
from bench_common import bench_dir, write_json, all_metrics

RES = 512
SEED = 20240619
CH = {  # Chapman SNOMED codes (ConditionNames_SNOMED-CT.csv)
    "SR": 426783006, "SB": 426177001, "ST": 427084000, "SA": 427393009, "AFIB": 164889003, "AF": 164890007,
    "1AVB": 270492004, "RBBB": 59118001, "LVH": 164873001, "WPW": 74390002, "VPE": 195060002, "VPB": 17338001,
    "VB": 11157007}
CH_SUPER = {"MI": {164865005, 164917005},
            "STTC": {429622005, 164930006, 428750005, 164931005, 164934002, 59931005, 111975006},
            "CD": {270492004, 195042002, 54016002, 28189009, 27885002, 233917008, 698252002, 164909002, 59118001,
                   74390002, 195060002, 164947007},
            "HYP": {164873001, 89792004, 446358003}}
CH_SINUS = {426783006, 426177001, 427084000, 427393009}
CH_RHYTHM_OTHER = {164889003, 164890007, 426761007, 713422000, 233896004, 233897008, 195101003, 17338001,
                   11157007, 284470004, 251173003, 426995002, 251164006, 75532003, 13640000, 251180001}
EXT_CODES = {  # name -> (Chapman code set, PTB-XL scp code, rule name)
    "1AVB": ({270492004}, "1AVB", "1AVB"), "RBBB": ({59118001}, "CRBBB", "CRBBB"),
    "LVH": ({164873001}, "LVH", "LVH"), "WPW": ({74390002, 195060002}, "WPW", "WPW"),
    "AFIB": ({164889003}, "AFIB", "AFIB"), "SBRAD": ({426177001}, "SBRAD", "SBRAD"),
    "STACH": ({427084000}, "STACH", "STACH"), "PVC": ({17338001, 11157007}, "PVC", "PVC")}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------- ECG workers
def _ecg_feat_one(args):
    """(sig 500 Hz (T,12) mV, sex, age) -> v2 vec, v2 class, findings dict (subset), rare+rhythm calls, cnn, po."""
    sig, sex, age, want_inputs = args
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    import ecg_v2 as E
    sig = np.nan_to_num(np.asarray(sig, np.float32))
    f = E.ecg_v2_features(sig, 500); R = E.ecg_rhythm_features(sig, 500)
    F = E.findings_v2(f, sex, age); c = E.ecg_rule_v2(F)[0]
    rr = E.rare_rules(F); rr.update(E.rhythm_rules(R))
    sup = {"MI": F["q_path"] or F["st_elev"], "STTC": F["st_dep"] or F["t_inv"] or F["long_qtc"],
           "CD": F["lbbb"] or F["rbbb"] or F["ivcd"] or F["avb1"] or F["wpw"] or F["lafb"],
           "HYP": F["lvh"] or F["rvh"] or F["rae"]}
    cnn = po = None
    if want_inputs:
        from scipy.signal import resample_poly
        from physioomni_perceiver import preprocess, to_patches
        lr = resample_poly(sig, 1, 5, axis=0)[:1000]
        lr = np.pad(lr, ((0, 1000 - len(lr)), (0, 0)))
        cnn = ((lr - lr.mean(0)) / (lr.std(0) + 1e-6)).T.astype(np.float16)
        xp = preprocess(sig.T[:, :5000], 500, "ecg")
        po = np.stack([to_patches(xp[i], 100)[0] for i in range(12)]).astype(np.float16)
    return (E.feature_vector(f), np.array([R[k] for k in E.RHYTHM_NAMES], np.float32), int(c),
            {k: bool(v) for k, v in rr.items()}, sup, cnn, po)


def _read_chapman(args):
    root, rec = args
    import wfdb
    try:
        sig, fld = wfdb.rdsamp(os.path.join(root, rec))
        if sig.shape != (5000, 12) or not np.isfinite(sig).all() or (np.abs(sig).max(0) < 1e-3).any():
            return None
        dx, age, sex = set(), np.nan, None
        for c in fld.get("comments", []):
            if c.startswith("Dx:"):
                dx = {int(x) for x in c[3:].replace(" ", "").split(",") if x.strip().isdigit()}
            elif c.startswith("Age:"):
                try: age = float(c[4:].strip())
                except ValueError: pass
            elif c.startswith("Sex:"):
                sex = 1 if "female" in c.lower() else (0 if "male" in c.lower() else None)
        return rec, sig.astype(np.float32), dx, age, sex
    except Exception:
        return None


def _ecg_cache(out, prefix, sigs_iter, n, sexes, ages, workers, device, ckpt):
    """Run the per-record ECG workers, write <prefix>_cnn.npy, <prefix>_feat_po.npy, return arrays."""
    from concurrent.futures import ProcessPoolExecutor
    import ecg_v2 as E
    Xc = np.lib.format.open_memmap(os.path.join(out, f"{prefix}_cnn.npy"), "w+", np.float16, (n, 12, 1000))
    Xp = np.lib.format.open_memmap(os.path.join(out, f"{prefix}_po.npy"), "w+", np.float16, (n, 12, 50, 100))
    V2, RH, CLS, RR, SUP = [], [], [], [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        jobs = ((s, sx, ag, True) for s, sx, ag in zip(sigs_iter, sexes, ages))
        for i, (v, r, c, rr, sup, cnn, po) in enumerate(ex.map(_ecg_feat_one, jobs, chunksize=16)):
            V2.append(v); RH.append(r); CLS.append(c); RR.append(rr); SUP.append(sup); Xc[i] = cnn; Xp[i] = po
            if i % 5000 == 0:
                log(f"  {prefix} {i}/{n} ({time.time() - t0:.0f}s)")
    Xc.flush(); Xp.flush(); del Xc, Xp
    from bench_prep import frozen_features
    F = frozen_features("ecg", np.load(os.path.join(out, f"{prefix}_po.npy"), mmap_mode="r"), device, ckpt)
    np.save(os.path.join(out, f"{prefix}_feat_po.npy"), F)
    os.remove(os.path.join(out, f"{prefix}_po.npy"))                  # big; only the frozen features are kept
    rare_names = list(RR[0].keys())
    return dict(numeric_v2=np.stack(V2), rhythm=np.stack(RH), pseudo_v2=np.array(CLS, np.int8),
                rule_names=np.array(rare_names), rule=np.array([[r[k] for k in rare_names] for r in RR], bool),
                rule_super=np.array([[s[k] for k in ("MI", "STTC", "CD", "HYP")] for s in SUP], bool))


def prep_ecg3(out, ptbxl, workers):
    from ecg_ptbxl import load_meta, read_waveform_hr
    import ecg_v2 as E
    M = dict(np.load(os.path.join(out, "ecg_meta.npz"), allow_pickle=True))
    meta = load_meta(ptbxl).set_index("ecg_id").loc[M["ecg_id"]].reset_index()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        RH = list(ex.map(_rhythm_ptbxl, [(ptbxl, f) for f in meta.filename_hr], chunksize=32))
    RH = np.stack(RH)
    calls = np.array([[E.rhythm_rules(dict(zip(E.RHYTHM_NAMES, r)))[k] for k in E.RHYTHM_RARE] for r in RH], bool)
    gold = np.array([[k in ast.literal_eval(s) for k in E.RHYTHM_RARE] for s in meta.scp_codes], bool)   # presence (PTB-XL rhythm statements have likelihood 0)
    np.savez(os.path.join(out, "ecg3_meta.npz"), rhythm=RH, rhythm_codes=np.array(list(E.RHYTHM_RARE)),
             rhythm_rule=calls, rhythm_y=gold)
    te = M["split"] == 1
    return {c: dict(n_pos_test=int(gold[te, j].sum()),
                    sens=float((calls[te, j] & gold[te, j]).sum() / max(1, gold[te, j].sum())),
                    spec=float((~calls[te, j] & ~gold[te, j]).sum() / max(1, (~gold[te, j]).sum())))
            for j, c in enumerate(E.RHYTHM_RARE)}


def _rhythm_ptbxl(args):
    root, fn = args
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    import ecg_v2 as E
    from ecg_ptbxl import read_waveform_hr
    try:
        R = E.ecg_rhythm_features(read_waveform_hr(root, fn), 500)
    except Exception:
        R = {k: np.nan for k in E.RHYTHM_NAMES}
    return np.array([R[k] for k in E.RHYTHM_NAMES], np.float32)


def prep_chapman(out, root, workers, device, ckpt, smoke):
    if not root or not os.path.isdir(os.path.join(root, "WFDBRecords")):
        return f"missing: Chapman/Ningbo not found at '{root}'", None
    recs = sorted(os.path.relpath(p, root)[:-4] for p in glob.glob(os.path.join(root, "WFDBRecords", "*", "*", "*.hea")))
    if smoke:
        recs = recs[:80]
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); items = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_read_chapman, [(root, r) for r in recs], chunksize=32):
            if r is not None:
                items.append(r)
    log(f"[chapman] {len(items)}/{len(recs)} readable records ({time.time() - t0:.0f}s)")
    ids = np.array([r[0] for r in items]); dx = [r[2] for r in items]
    ages = np.array([r[3] for r in items], float); sexes = [r[4] for r in items]
    C = _ecg_cache(out, "chapman", (r[1] for r in items), len(items), sexes, ages, workers, device, ckpt)
    del items
    split = np.ones(len(ids), np.int8); split[np.random.default_rng(SEED).permutation(len(ids))[:len(ids) // 2]] = 0
    sinus = np.array([(d & (CH_SINUS | CH_RHYTHM_OTHER)) <= CH_SINUS and bool(d & CH_SINUS) for d in dx])
    abn = np.array([bool(d & set().union(*CH_SUPER.values())) for d in dx])
    sup_y = np.array([[bool(d & CH_SUPER[k]) for k in ("MI", "STTC", "CD", "HYP")] for d in dx])
    code_y = np.array([[bool(d & EXT_CODES[k][0]) for k in EXT_CODES] for d in dx])
    np.savez(os.path.join(out, "chapman_meta.npz"), ids=ids, split=split, sinus=sinus, abnormal=abn, super_y=sup_y,
             code_names=np.array(list(EXT_CODES)), code_y=code_y, sex=np.array([np.nan if s is None else s for s in sexes], float),
             age=ages, groups=np.arange(len(ids)), **C)
    te = (split == 1) & sinus
    pred_abn = C["pseudo_v2"][te] != 0
    rep = {"n": int(len(ids)), "n_sinus_test": int(te.sum()), "abnormal_rate_sinus_test": float(abn[te].mean()),
           "rule_v2_normal_vs_abnormal": dict(sens=float((pred_abn & abn[te]).sum() / max(1, abn[te].sum())),
                                              spec=float((~pred_abn & ~abn[te]).sum() / max(1, (~abn[te]).sum())))}
    return "ok", rep


def prep_mimic(out, root, workers, device, ckpt, smoke):
    if not root or not os.path.exists(os.path.join(root, "record_list.csv")):
        return f"missing: MIMIC-IV-ECG not found at '{root}' (optional; earlier MIMIC results stay in the paper)", None
    from mimic_ecg import load_mimic_meta, _reorder_leads
    df = load_mimic_meta(root, n=8000, seed=0, strict=True)            # the same 8k selection as the earlier run
    have = np.array([os.path.exists(os.path.join(root, p + ".hea")) for p in df.path])
    if have.mean() < 0.9:
        return f"missing: only {have.mean():.0%} of the 8k selected MIMIC records are on disk", None
    df = df[have].reset_index(drop=True)
    if smoke:
        df = df.head(60)
    import wfdb
    sigs, keep = [], []
    for i, p in enumerate(df.path):
        try:
            s, fld = wfdb.rdsamp(os.path.join(root, p))
            s = _reorder_leads(np.nan_to_num(s.astype(np.float32)), fld.get("sig_name"))
            if s.shape[0] >= 5000:
                sigs.append(s[:5000]); keep.append(i)
        except Exception:
            pass
    df = df.iloc[keep].reset_index(drop=True)
    C = _ecg_cache(out, "mimic", iter(sigs), len(sigs), [None] * len(sigs), [np.nan] * len(sigs), workers, device, ckpt)
    split = np.ones(len(df), np.int8); split[np.random.default_rng(SEED).permutation(len(df))[:len(df) // 2]] = 0
    np.savez(os.path.join(out, "mimic_meta.npz"), ids=df.study_id.to_numpy(), y=df.super_label.to_numpy(np.int8),
             split=split, groups=np.arange(len(df)), **C)
    rep = {"n": int(len(df)), "rule_v2_test": all_metrics(df.super_label.to_numpy()[split == 1], C["pseudo_v2"][split == 1])}
    return "ok", rep


# ----------------------------------------------------------------- images
def _save_img(args):
    """bytes|path -> (512x512 uint8 array) and a <=1024 px JPEG/PNG copy for the VLM teacher."""
    src, dst = args
    from PIL import Image
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src).convert("RGB")
    big = im.copy(); big.thumbnail((1024, 1024)); big.save(dst, quality=95)
    return np.asarray(im.resize((RES, RES), Image.BICUBIC), np.uint8)


def _image_cache(out, task, ids, sources, workers):
    from concurrent.futures import ProcessPoolExecutor
    d = os.path.join(out, f"img_{task}"); os.makedirs(d, exist_ok=True)
    X = np.lib.format.open_memmap(os.path.join(out, f"{task}_img.npy"), "w+", np.uint8, (len(ids), RES, RES, 3))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, a in enumerate(ex.map(_save_img, [(s, os.path.join(d, f"{i_}.jpg")) for s, i_ in zip(sources, ids)], chunksize=8)):
            X[i] = a
    X.flush(); del X


def _hf_images(repo, hf_cache):
    import pandas as pd
    root = os.environ.get("FUNDUS_PARQUET_" + repo.split("/")[-1].replace("-", "_").upper())   # local tests only
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo, repo_type="dataset", allow_patterns=["data/*", "*.parquet"], cache_dir=hf_cache)
    parts = []
    for p in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
        d = pd.read_parquet(p); d["split_name"] = "test" if "test" in os.path.basename(p) else "train"; parts.append(d)
    return pd.concat(parts, ignore_index=True)


def prep_fundus(out, task, hf_cache, workers, smoke):
    repo = {"messidor": "sngsfydy/Messidor2", "idrid": "amin-nejad/idrid-disease-grading"}[task]
    d = _hf_images(repo, hf_cache)
    if smoke:
        d = d.groupby("split_name", group_keys=False).head(30).reset_index(drop=True)
    ids = np.array([f"{task}_{i:05d}" for i in range(len(d))])
    y = d["label"].to_numpy(np.int64)
    if task == "idrid":
        split = (d["split_name"] == "test").to_numpy().astype(np.int8)    # official IDRiD split
    else:
        split = np.ones(len(d), np.int8); split[np.random.default_rng(SEED).permutation(len(d))[:len(d) // 2]] = 0
    srcs = [im["bytes"] if isinstance(im, dict) else im for im in d["image"]]
    _image_cache(out, task, ids, srcs, workers)
    np.savez(os.path.join(out, f"{task}_meta.npz"), ids=ids, y=y, split=split, groups=np.arange(len(d)))
    return "ok", {"n": int(len(d)), "pool": int((split == 0).sum()), "test": int(split.sum()),
                  "grade_dist": np.bincount(y, minlength=5).tolist()}


def prep_isic(out, isic_dir, hf_cache, workers, smoke):
    import pandas as pd, zipfile
    z = os.path.join(isic_dir or "", "ISIC_2019_Training_Input.zip")
    if not os.path.exists(z):
        return f"missing: {z}", None
    gt = pd.read_csv(os.path.join(isic_dir, "ISIC_2019_Training_GroundTruth.csv"))
    md = pd.read_csv(os.path.join(isic_dir, "ISIC_2019_Training_Metadata.csv"))
    df = gt.merge(md, on="image", how="left")
    ham_ids = set()
    try:                                                                # belt and braces: drop any HAM10000 image id
        from bench2_prep import _ham_sources
        ham_ids = set(_ham_sources(hf_cache)[1].keys())
    except Exception:
        pass
    lid = df["lesion_id"].fillna("").astype(str)
    df = df[~lid.str.startswith("HAM_") & ~df["image"].isin(ham_ids)].copy()
    cmap = {"AK": 0, "BCC": 1, "BKL": 2, "DF": 3, "MEL": 4, "NV": 5, "VASC": 6}
    df["y"] = df[list(cmap)].to_numpy().argmax(1); df["keep"] = df[list(cmap)].to_numpy().max(1) > 0.5
    df = df[df["keep"]].reset_index(drop=True)                          # SCC / UNK dropped (not in the HAM codebook)
    df["y"] = [cmap[list(cmap)[k]] for k in df["y"]]
    df["grp"] = np.where(df["lesion_id"].fillna("").astype(str) != "", df["lesion_id"].astype(str), df["image"])
    les = df["grp"].unique(); np.random.default_rng(SEED).shuffle(les)
    pool_les = set(les[:len(les) // 2])
    split = np.where(df["grp"].isin(pool_les), 0, 1).astype(np.int8)
    if smoke:
        keep = np.sort(np.concatenate([np.where(split == 0)[0][:30], np.where(split == 1)[0][:30]]))
        df, split = df.iloc[keep].reset_index(drop=True), split[keep]
    with zipfile.ZipFile(z) as zf:
        names = {os.path.splitext(os.path.basename(n))[0]: n for n in zf.namelist() if n.endswith(".jpg")}
        srcs = [zf.read(names[i]) for i in df["image"]]
    ids = df["image"].to_numpy().astype(str)
    _image_cache(out, "isic", ids, srcs, workers)
    np.savez(os.path.join(out, "isic_meta.npz"), ids=ids, y=df["y"].to_numpy(np.int64), split=split,
             groups=pd.factorize(df["grp"])[0], sex=df["sex"].map({"male": 0, "female": 1}).to_numpy(float),
             age=df["age_approx"].to_numpy(float))
    return "ok", {"n": int(len(df)), "pool": int((split == 0).sum()), "test": int(split.sum()),
                  "class_dist": np.bincount(df["y"], minlength=7).tolist()}


# ----------------------------------------------------------------- sleep multichannel
def _sleepmm_one(path):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    from signal_findings import sleep_raw_features
    from sleep_mm import mm_raw_features, EEG_KEYS
    d = np.load(path); ch = [str(c) for c in d["channels"]]
    y = d["y"].astype(np.int64); keep = y >= 0
    sig = d["sig"][keep]                                                # [n, C, 6000] f16
    idx = [ch.index(c) for c in ("eeg", "eog", "eog2", "emg")]
    sig = sig[:, idx]
    eeg = sig[:, 0].astype(np.float32)
    FE = np.array([[sleep_raw_features(e, 200)[k] for k in EEG_KEYS] for e in eeg], np.float32)
    MM = mm_raw_features(sig[:, 1], sig[:, 2], sig[:, 3], 200)
    return sig.astype(np.float16), FE, MM, y[keep]


def prep_sleepmm(out, mm_dir, workers, smoke):
    if not mm_dir or not glob.glob(os.path.join(mm_dir, "*.npz")):
        return f"missing: multichannel MESA npz not found at '{mm_dir}' (run the local extraction first)", None
    from signal_findings import FindingDetector
    from sleep_mm import night_percentiles, mm_evidence, rule_mm_matrix, EEG_KEYS
    from sleep_hmm import smooth_hard
    M = dict(np.load(os.path.join(out, "sleep_meta.npz"), allow_pickle=True))
    names = [str(n) for n in M["subj_names"]]
    if smoke:
        names = names[:5]
    paths = [os.path.join(mm_dir, n + ".npz") for n in names]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        return f"missing: {len(missing)} of {len(paths)} nights not in {mm_dir} (e.g. {os.path.basename(missing[0])})", None
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_sleepmm_one, paths)):
            parts.append(r)
            if i % 40 == 0:
                log(f"  sleepmm nights {i}/{len(paths)} ({time.time() - t0:.0f}s)")
    y = np.concatenate([p[3] for p in parts]).astype(np.int8)
    ref = M["y"][np.isin(M["subj"], np.arange(len(names)))]
    if len(y) != len(ref) or (y != ref).mean() > 0.001:
        return f"error: epoch alignment with sleep_meta failed (mm {len(y)} vs bench1 {len(ref)} epochs)", None
    np.save(os.path.join(out, "sleepmm_x.npy"), np.concatenate([p[0] for p in parts]))
    FE = np.concatenate([p[1] for p in parts]); MM = np.concatenate([p[2] for p in parts]); del parts
    subj = M["subj"][:len(y)]; split = M["split"][:len(y)]
    det = FindingDetector("sleep", "classical")
    det.fit_raw([dict(zip(EEG_KEYS, r)) for r in FE[split == 0]])     # pool-only calibration (as bench1)
    PC = det.calibrate_matrix(FE, EEG_KEYS)
    ev = mm_evidence(night_percentiles(MM, subj))
    res = {}
    for name, eog, emg in (("eeg", False, False), ("eog", True, False), ("eogemg", True, True)):
        p = rule_mm_matrix(PC, ev, eog, emg)
        res[f"pseudo_mm_{name}"] = p; res[f"pseudo_mm_{name}_hmm"] = smooth_hard(p, subj, 0.6)
    np.savez(os.path.join(out, "sleep3_meta.npz"), mm_raw=MM, eeg_pct=PC, **res)
    rep = {}
    for k, p in res.items():
        rep[k] = {part: all_metrics(y[split == s], p[split == s]) for part, s in (("pool", 0), ("test", 1))}
    return "ok", rep


# ----------------------------------------------------------------- ECG paper images
LAYOUT = [["I", "aVR", "V1", "V4"], ["II", "aVL", "V2", "V5"], ["III", "aVF", "V3", "V6"]]


def _render_one(args):
    root, fn, dst = args
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ecg_ptbxl import read_waveform_hr, LEADS
    from ecg_v2 import _bandpass
    sig = _bandpass(np.nan_to_num(read_waveform_hr(root, fn)).T.astype(np.float64), 500, 0.5, 40.0).T   # like a cart printout
    fs = 500; L = {l: sig[:, i] for i, l in enumerate(LEADS)}
    W, H = 25 * 10, 10 * 4 * 3.0                                       # mm: 10 s x (3 rows + rhythm), 25 mm/s
    fig = plt.figure(figsize=(W / 25.4, (H + 10) / 25.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H + 10); ax.axis("off")
    for x in np.arange(0, W + 0.1, 1): ax.axvline(x, color="#f4c2c2", lw=0.2 if x % 5 else 0.6, zorder=0)
    for yv in np.arange(0, H + 10.1, 1): ax.axhline(yv, color="#f4c2c2", lw=0.2 if yv % 5 else 0.6, zorder=0)
    seg = int(2.5 * fs)
    for r, row in enumerate(LAYOUT):
        base = H + 10 - 15 - r * 30
        for c, lead in enumerate(row):
            s = L[lead][c * seg:(c + 1) * seg]
            ax.plot(c * 62.5 + np.arange(len(s)) / fs * 25, base + s * 10, color="k", lw=0.5)
            ax.text(c * 62.5 + 1, base + 7, lead, fontsize=6)
    s = L["II"]; ax.plot(np.arange(len(s)) / fs * 25, 12 + s * 10, color="k", lw=0.5); ax.text(1, 19, "II", fontsize=6)
    fig.savefig(dst); plt.close(fig)
    return dst


def prep_ecgimg(out, ptbxl, workers, smoke):
    from ecg_ptbxl import load_meta
    M = dict(np.load(os.path.join(out, "ecg_meta.npz"), allow_pickle=True))
    te = np.where(M["split"] == 1)[0]
    if smoke:
        te = te[:12]
    meta = load_meta(ptbxl).set_index("ecg_id").loc[M["ecg_id"][te]].reset_index()
    d = os.path.join(out, "img_ecgimg"); os.makedirs(d, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_render_one, [(ptbxl, f, os.path.join(d, f"{i}.png")) for f, i in zip(meta.filename_hr, M["ecg_id"][te])],
                    chunksize=8))
    np.savez(os.path.join(out, "ecgimg_meta.npz"), ids=M["ecg_id"][te].astype(str), y=M["y"][te].astype(np.int64),
             split=np.ones(len(te), np.int8), groups=M["patient"][te])
    return "ok", {"n": int(len(te))}


def prep_demo(out, hf_cache):
    import pandas as pd
    from huggingface_hub import snapshot_download
    S = dict(np.load(os.path.join(out, "skin_meta.npz"), allow_pickle=True))
    origin = str(S.get("origin", "hf"))
    fold = os.environ.get("HAM", "")
    if origin == "folder" and fold and os.path.exists(os.path.join(fold, "HAM10000_metadata.csv")):
        d = pd.read_csv(os.path.join(fold, "HAM10000_metadata.csv"))
        for c in ("age", "sex"):
            if c not in d:
                d[c] = np.nan
    else:
        root = snapshot_download("marmal88/skin_cancer", repo_type="dataset", allow_patterns=["data/*", "*.parquet"], cache_dir=hf_cache)
        d = pd.concat([pd.read_parquet(p, columns=["image_id", "age", "sex"])
                       for p in glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)])
    d = d.drop_duplicates("image_id")
    m = d.set_index("image_id")
    ids = [str(i) for i in S["ids"]]
    sex = np.array([{"male": 0, "female": 1}.get(m.sex.get(i), np.nan) for i in ids], float)
    age = np.array([m.age.get(i, np.nan) for i in ids], float)
    np.savez(os.path.join(out, "skin3_demo.npz"), sex=sex, age=age)
    return "ok", {"sex_known": float(np.isfinite(sex).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full", choices=["full", "smoke"])
    ap.add_argument("--tasks", default="ecg3,chapman,mimic,messidor,idrid,isic,sleepmm,ecgimg,demo")
    ap.add_argument("--ptbxl", default=os.environ.get("PTBXL", os.path.expanduser("~/data/ptbxl")))
    ap.add_argument("--chapman", default=os.environ.get("CHAPMAN", ""))
    ap.add_argument("--mimic", default=os.environ.get("MIMIC", f"/scratch-shared/{os.environ.get('USER', '')}/mimic-iv-ecg"))
    ap.add_argument("--isic", default=os.environ.get("ISIC_DIR", ""))
    ap.add_argument("--mesa_mm", default=os.environ.get("MESA_MM", os.path.expanduser("~/handbook/results/raweeg_mesa_mm")))
    ap.add_argument("--hf_cache", default=os.environ.get("HF_BIG") or None)
    ap.add_argument("--ckpt", default=os.environ.get("PO_CKPT", ""))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = a.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    out = os.path.join(bench_dir(), a.tag)
    sp, tp = os.path.join(out, "status3.json"), os.path.join(out, "teachers3.json")
    status = json.load(open(sp)) if os.path.exists(sp) else {}
    rep = json.load(open(tp)) if os.path.exists(tp) else {}
    smoke = a.tag == "smoke"
    log(f"[prep3] tag={a.tag} out={out} device={device} workers={workers}")
    for task in a.tasks.split(","):
        if not a.force and status.get(task) == "ok":
            log(f"[prep3] {task}: already prepared -> skip"); continue
        t0 = time.time()
        try:
            if task == "ecg3":
                rep[task] = prep_ecg3(out, a.ptbxl, workers); status[task] = "ok"
            elif task == "chapman":
                status[task], r = prep_chapman(out, a.chapman, workers, device, a.ckpt, smoke)
            elif task == "mimic":
                status[task], r = prep_mimic(out, a.mimic, workers, device, a.ckpt, smoke)
            elif task in ("messidor", "idrid"):
                status[task], r = prep_fundus(out, task, a.hf_cache, workers, smoke)
            elif task == "isic":
                status[task], r = prep_isic(out, a.isic, a.hf_cache, workers, smoke)
            elif task == "sleepmm":
                status[task], r = prep_sleepmm(out, a.mesa_mm, workers, smoke)
            elif task == "ecgimg":
                status[task], r = prep_ecgimg(out, a.ptbxl, workers, smoke)
            elif task == "demo":
                status[task], r = prep_demo(out, a.hf_cache)
            if task != "ecg3" and r:
                rep[task] = r
        except Exception as e:
            import traceback; traceback.print_exc()
            status[task] = f"error: {type(e).__name__}: {e}"
        finally:
            log(f"[prep3] {task}: {status.get(task)} ({time.time() - t0:.0f}s)")
            write_json(sp, status); write_json(tp, rep)
    log("[prep3] status: " + json.dumps(status))


if __name__ == "__main__":
    main()
