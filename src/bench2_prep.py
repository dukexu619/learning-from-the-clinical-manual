"""bench2_prep.py - caches and label-free teachers for bench2 (docs/bench2_plan.md). Runs AFTER bench_prep.py
(which it reuses: ecg_meta / sleep_meta in the same $BENCH_DIR/<tag>).

Writes to $BENCH_DIR/<tag>/:
  ecg2_meta.npz   aligned to ecg_meta: pseudo_v2 (ECG teacher v2), numeric_v2 [N,83], rare_y / rare_rule [N,8],
                  sex, age          + ecg_feats_verbal.csv (verbalized features for the new text teacher)
  sleep2_meta.npz pseudo_hmm_rule_a{50,60,70}, pseudo_hmm_proto_a60, pseudo_hmm_proto_soft  (AASM-transition Viterbi)
  dr_meta.npz  + dr_img.npy   [N,512,512,3] uint8, paper-identical image split, pseudo_vlm72b (headline teacher)
  skin_meta.npz+ skin_img.npy [N,512,512,3] uint8, paper-identical lesion split, pseudo_vlm72b
  skin_feat_cnx.npy           frozen ImageNet ConvNeXt-T features (few-shot rare-class baselines)
  teachers2.json, status2.json
No label is used to build any teacher; labels are only stored for evaluation.
"""
from __future__ import annotations
import os, sys, ast, glob, json, time, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
from bench_common import bench_dir, write_json, all_metrics, NUM_CLASSES

RES = 512
SEED_SPLIT = 20240619
SKIN_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def teacher_report(y, split, k, **pseudos):
    rep = {}
    for name, p in pseudos.items():
        rep[name] = {part: all_metrics(y[(split == s) & (p >= 0)], p[(split == s) & (p >= 0)], k)
                     for part, s in (("pool", 0), ("test", 1))}
        rep[name]["coverage_test"] = float((p[split == 1] >= 0).mean())
    return rep


# ----------------------------------------------------------------- ECG v2 + rare codes + verbalized features
def _ecg2_one(args):
    root, fn, fs, sex, age = args
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    from ecg_ptbxl import read_waveform_hr, read_waveform
    from ecg_v2 import ecg_v2_features, findings_v2, ecg_rule_v2, rare_rules, feature_vector, RARE
    try:
        sig = read_waveform_hr(root, fn) if fs == 500 else read_waveform(root, fn)
        f = ecg_v2_features(sig, fs)
    except Exception:
        from ecg_v2 import FEATURE_NAMES
        f = {k: np.nan for k in FEATURE_NAMES}
    F = findings_v2(f, sex, age)
    c, _ = ecg_rule_v2(F)
    rr = rare_rules(F)
    return feature_vector(f), int(c), np.array([bool(rr[k]) for k in RARE], bool)


def _verbal_one(args):
    root, fn = args
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    from ecg_ptbxl import read_waveform, verbalize_ecg
    try:
        return verbalize_ecg(read_waveform(root, fn))
    except Exception:
        return "unavailable"


def prep_ecg2(out, root, workers, smoke):
    import pandas as pd
    from ecg_ptbxl import load_meta, has_hr
    from ecg_v2 import RARE
    M = dict(np.load(os.path.join(out, "ecg_meta.npz"), allow_pickle=True))
    meta = load_meta(root).set_index("ecg_id").loc[M["ecg_id"]].reset_index()
    use_hr = has_hr(root, meta); fs = 500 if use_hr else 100
    sex = meta["sex"].to_numpy() if "sex" in meta else np.full(len(meta), np.nan)
    age = meta["age"].to_numpy(float) if "age" in meta else np.full(len(meta), np.nan)
    fns = meta["filename_hr"] if use_hr else meta["filename_lr"]
    jobs = [(root, fn, fs, (None if not np.isfinite(s) else int(s)), a) for fn, s, a in zip(fns, sex.astype(float), age)]
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); NUM, P2, RR = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (v, c, r) in enumerate(ex.map(_ecg2_one, jobs, chunksize=max(1, len(jobs) // (workers * 16)))):
            NUM.append(v); P2.append(c); RR.append(r)
            if i % 4000 == 0:
                log(f"  ecg v2 {i}/{len(jobs)} ({time.time() - t0:.0f}s)")
    NUM, P2, RR = np.stack(NUM), np.array(P2, np.int8), np.stack(RR)
    # gold rare-code labels (evaluation only): code present in scp_codes with likelihood > 0
    codes = list(RARE)
    gold = np.array([[c in ast.literal_eval(s) for c in codes] for s in meta["scp_codes"]], bool)   # presence (rhythm/form statements carry likelihood 0)
    np.savez(os.path.join(out, "ecg2_meta.npz"), ecg_id=M["ecg_id"], pseudo_v2=P2, numeric_v2=NUM,
             rare_codes=np.array(codes), rare_y=gold, rare_rule=RR, sex=sex.astype(float), age=age)
    log(f"[ecg2] v2 features for {len(jobs)} records @ {fs} Hz in {time.time() - t0:.0f}s; "
        f"unmeasurable: {int(np.isnan(NUM[:, 2]).sum())}")
    # verbalized features (same verbalize_ecg as the paper's LLM teacher) for the new text teacher
    vpath = os.path.join(out, "ecg_feats_verbal.csv")
    if not os.path.exists(vpath) or smoke:
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            ev = list(ex.map(_verbal_one, [(root, f) for f in meta["filename_lr"]],
                             chunksize=max(1, len(meta) // (workers * 16))))
        pd.DataFrame({"ecg_id": M["ecg_id"], "ev": ev}).to_csv(vpath, index=False)
        log(f"[ecg2] verbalized {len(ev)} records in {time.time() - t1:.0f}s -> {vpath}")
    y, split = M["y"].astype(np.int64), M["split"]
    rep = teacher_report(y, split, 5, classical_v1=M["pseudo_classical"].astype(np.int64), rule_v2=P2.astype(np.int64))
    te = split == 1
    rep["rare_rules_test"] = {}
    for j, c in enumerate(codes):
        g, p = gold[te, j], RR[te, j]
        tp, fn_, fp, tn = (g & p).sum(), (g & ~p).sum(), (~g & p).sum(), (~g & ~p).sum()
        rep["rare_rules_test"][c] = dict(n_pos=int(g.sum()), sens=float(tp / max(1, tp + fn_)),
                                         spec=float(tn / max(1, tn + fp)))
    return rep


# ----------------------------------------------------------------- sleep: AASM transition (Viterbi) teachers
def prep_sleep2(out):
    from sleep_hmm import smooth_hard, smooth_soft
    from bench_common import SLEEP_BASE_RATE
    M = dict(np.load(os.path.join(out, "sleep_meta.npz"), allow_pickle=True))
    g, y, split = M["subj"], M["y"].astype(np.int64), M["split"]
    pc = M["pseudo_classical"].astype(np.int64); pp = M["pseudo_proto"].astype(np.int64)
    res = {f"pseudo_hmm_rule_a{int(a * 100)}": smooth_hard(pc, g, a) for a in (0.5, 0.6, 0.7)}
    res["pseudo_hmm_proto_a60"] = smooth_hard(pp, g, 0.6)
    br = np.array(SLEEP_BASE_RATE, float); br = br / br.sum()
    res["pseudo_hmm_proto_soft"] = smooth_soft(M["proto_scores"], g, prior=br)
    np.savez(os.path.join(out, "sleep2_meta.npz"), **res)
    return teacher_report(y, split, 5, classical=pc, proto=pp,
                          **{k.replace("pseudo_", ""): v.astype(np.int64) for k, v in res.items()})


# ----------------------------------------------------------------- images
def _img_one(path_or_bytes):
    from PIL import Image
    import io
    im = Image.open(io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes)
    return np.asarray(im.convert("RGB").resize((RES, RES), Image.BICUBIC), np.uint8)


def _write_images(path, sources, workers):
    from concurrent.futures import ProcessPoolExecutor
    X = np.lib.format.open_memmap(path, "w+", np.uint8, (len(sources), RES, RES, 3))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, a in enumerate(ex.map(_img_one, sources, chunksize=8)):
            X[i] = a
    X.flush(); del X


def prep_dr(out, pseudo_csv, hf_cache, workers, smoke):
    import pandas as pd
    if not os.path.exists(pseudo_csv):
        return f"missing headline DR teacher csv: {pseudo_csv}", None
    root = os.environ.get("APTOS_DIR")                               # override (local tests); else the HF mirror
    if not root:
        from huggingface_hub import snapshot_download
        root = snapshot_download("RohanAi/Aptos-blindness-detection", repo_type="dataset",
                                 allow_patterns=["train_images/*"], cache_dir=hf_cache)
    df = pd.read_csv(pseudo_csv)
    df = df[df["pseudo"] >= 0].reset_index(drop=True)                 # identical to dr_student.py
    perm = np.random.default_rng(SEED_SPLIT).permutation(len(df)); ndev = int(len(df) * 0.6)
    split = np.ones(len(df), np.int8); split[perm[:ndev]] = 0
    if smoke:
        keep = np.sort(np.concatenate([np.where(split == 0)[0][:40], np.where(split == 1)[0][:24]]))
        df, split = df.iloc[keep].reset_index(drop=True), split[keep]
    paths = [os.path.join(root, "train_images", f"{i}.png") for i in df["id_code"]]
    t0 = time.time(); _write_images(os.path.join(out, "dr_img.npy"), paths, workers)
    y, ps = df["real"].to_numpy(np.int64), df["pseudo"].to_numpy(np.int64)
    np.savez(os.path.join(out, "dr_meta.npz"), ids=df["id_code"].to_numpy().astype(str), y=y, split=split,
             groups=np.arange(len(df)), pseudo_vlm72b=ps)
    log(f"[dr] {len(df)} images (pool {int((split == 0).sum())}, test {int(split.sum())}) cached in {time.time() - t0:.0f}s")
    return "ok", teacher_report(y, split, 5, vlm72b=ps)


def _ham_sources(hf_cache):
    """image_id -> (path | jpeg bytes), image_id -> lesion_id. Original folder first, else the HF mirror."""
    import pandas as pd
    for r in [os.environ.get("HAM", ""), f"/scratch-shared/{os.environ.get('USER', '')}/ham10000",
              os.path.expanduser("~/data/ham10000")]:
        if r and os.path.exists(os.path.join(r, "HAM10000_metadata.csv")):
            meta = pd.read_csv(os.path.join(r, "HAM10000_metadata.csv"))
            files = {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(r, "**", "*.jpg"), recursive=True)}
            if len(files) >= 0.95 * len(meta):
                log(f"[skin] HAM10000 from folder {r}")
                return files, dict(zip(meta.image_id, meta.lesion_id)), "folder"
    from huggingface_hub import snapshot_download
    root = snapshot_download("marmal88/skin_cancer", repo_type="dataset", allow_patterns=["data/*", "*.parquet"],
                             cache_dir=hf_cache)
    src, les = {}, {}
    for p in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
        d = pd.read_parquet(p, columns=["image", "image_id", "lesion_id"])
        for im, iid, lid in zip(d["image"], d["image_id"], d["lesion_id"]):
            if iid not in src:
                src[iid] = im["bytes"] if isinstance(im, dict) else im
                les[iid] = lid
    log(f"[skin] HAM10000 from HF mirror marmal88/skin_cancer ({len(src)} unique images)")
    return src, les, "hf"


def prep_skin(out, pseudo_csv, hf_cache, workers, smoke, device):
    import pandas as pd
    if not os.path.exists(pseudo_csv):
        return f"missing headline skin teacher csv: {pseudo_csv}", None
    src, lesion_of, origin = _ham_sources(hf_cache)
    df = pd.read_csv(pseudo_csv); df = df[df["pseudo"] >= 0].reset_index(drop=True)
    n0 = len(df); df = df[df["image_id"].isin(src)].reset_index(drop=True)
    if len(df) < n0:
        log(f"[skin] WARNING {n0 - len(df)} teacher images not found in the {origin} source -> split may differ from the paper")
    df["lesion"] = df["image_id"].map(lesion_of)
    rng = np.random.default_rng(SEED_SPLIT)                          # identical to skin_student.py
    lesions = df["lesion"].unique(); rng.shuffle(lesions)
    dev_les = set(lesions[:int(len(lesions) * 0.6)])
    split = np.where(df["lesion"].isin(dev_les).to_numpy(), 0, 1).astype(np.int8)
    if smoke:
        keep = np.sort(np.concatenate([np.where(split == 0)[0][:48], np.where(split == 1)[0][:24]]))
        df, split = df.iloc[keep].reset_index(drop=True), split[keep]
    t0 = time.time(); _write_images(os.path.join(out, "skin_img.npy"), [src[i] for i in df["image_id"]], workers)
    del src
    y, ps = df["real"].to_numpy(np.int64), df["pseudo"].to_numpy(np.int64)
    groups = pd.factorize(df["lesion"])[0]
    np.savez(os.path.join(out, "skin_meta.npz"), ids=df["image_id"].to_numpy().astype(str), y=y, split=split,
             groups=groups, pseudo_vlm72b=ps, origin=origin)
    log(f"[skin] {len(df)} images (pool {int((split == 0).sum())}, test {int(split.sum())}) cached in {time.time() - t0:.0f}s")
    F = frozen_cnx(np.load(os.path.join(out, "skin_img.npy"), mmap_mode="r"), device)
    np.save(os.path.join(out, "skin_feat_cnx.npy"), F)
    return "ok", teacher_report(y, split, 7, vlm72b=ps)


def frozen_cnx(X, device, bs=0):
    """Frozen ImageNet ConvNeXt-T pooled features (768-d) at 512 px - generic transfer, no task labels."""
    import torch
    bs = bs or int(os.environ.get("BENCH_PRED_BS", 0)) or 64
    from bench_common import build_model, to_input
    m = build_model("skin", "cnx_512", device=device)
    m.classifier[2] = torch.nn.Identity(); m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                out.append(m(to_input("skin", "cnx_512", X[i:i + bs], device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full", choices=["full", "smoke"])
    ap.add_argument("--tasks", default="ecg2,sleep2,dr,skin")
    ap.add_argument("--ptbxl", default=os.environ.get("PTBXL", os.path.expanduser("~/data/ptbxl")))
    ap.add_argument("--dr_pseudo", default=os.environ.get("DR_PSEUDO", os.path.expanduser("~/handbook/src/deep/runs/dr/vlm72b_pseudo.csv")))
    ap.add_argument("--skin_pseudo", default=os.environ.get("SKIN_PSEUDO", os.path.expanduser("~/handbook/src/deep/runs/skin/vlm72b_pseudo.csv")))
    ap.add_argument("--hf_cache", default=os.environ.get("HF_BIG") or None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    out = os.path.join(bench_dir(), args.tag)
    st1 = json.load(open(os.path.join(out, "status.json"))) if os.path.exists(os.path.join(out, "status.json")) else {}
    sp, tp = os.path.join(out, "status2.json"), os.path.join(out, "teachers2.json")
    status = json.load(open(sp)) if os.path.exists(sp) else {}
    rep = json.load(open(tp)) if os.path.exists(tp) else {}
    need = {"ecg2": ["ecg2_meta.npz"], "sleep2": ["sleep2_meta.npz"], "dr": ["dr_meta.npz", "dr_img.npy"],
            "skin": ["skin_meta.npz", "skin_img.npy", "skin_feat_cnx.npy"]}
    log(f"[prep2] tag={args.tag} out={out} device={device} workers={workers}")
    for task in args.tasks.split(","):
        if not args.force and status.get(task) == "ok" and all(os.path.exists(os.path.join(out, f)) for f in need[task]):
            log(f"[prep2] {task}: already prepared -> skip"); continue
        t0 = time.time()
        try:
            if task == "ecg2":
                if st1.get("ecg") != "ok":
                    status[task] = "bench1 ecg cache missing"; continue
                rep["ecg"] = prep_ecg2(out, args.ptbxl, workers, args.tag == "smoke"); status[task] = "ok"
            elif task == "sleep2":
                if st1.get("sleep") != "ok":
                    status[task] = "bench1 sleep cache missing"; continue
                rep["sleep"] = prep_sleep2(out); status[task] = "ok"
            elif task == "dr":
                status[task], r = prep_dr(out, args.dr_pseudo, args.hf_cache, workers, args.tag == "smoke")
                if r: rep["dr"] = r
            elif task == "skin":
                status[task], r = prep_skin(out, args.skin_pseudo, args.hf_cache, workers, args.tag == "smoke", device)
                if r: rep["skin"] = r
        except Exception as e:                                         # one task failing must not stop the others
            import traceback; traceback.print_exc()
            status[task] = f"error: {type(e).__name__}: {e}"
        finally:
            log(f"[prep2] {task}: {status.get(task)} ({time.time() - t0:.0f}s)")
            write_json(sp, status); write_json(tp, rep)
    for t, r in rep.items():
        for name, v in r.items():
            if isinstance(v, dict) and "test" in v:
                log(f"  teacher {t}/{name}: test " + " ".join(f"{k} {x:.3f}" for k, x in v["test"].items()))
    if not any(v == "ok" for v in status.values()):
        sys.exit("[prep2] nothing prepared -> stop the chain")


if __name__ == "__main__":
    main()
