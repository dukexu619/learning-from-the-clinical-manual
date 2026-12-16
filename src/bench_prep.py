"""bench_prep.py - build every cache the benchmark needs, ONCE (docs/bench_plan.md).

Per task it writes to $BENCH_DIR/<tag>/:
  ECG   ecg_meta.npz (ecg_id, patient, fold, split[0=pool folds1-8 | 1=test fold10], y, pseudo_classical,
        pseudo_proto, proto_scores), ecg_cnn.npy [N,12,1000] f16 (100 Hz, per-lead z), ecg_po.npy
        [N,12,50,100] f16 (PhysioOmni input: 500 Hz, 0.5-60 Hz+notch, uV/100), ecg_feat_po.npy [N,1200]
        (frozen PhysioOmni CLS per lead), ecg_teachers.json
  SLEEP sleep_meta.npz (subj, subj_names, split[0=dev | 1=test, canonical seed 20240619], y, pseudo_*),
        sleep_x.npy [E,6000] f16 (stored z-scored EEG), sleep_po.npy [E,30,200] f16 (PhysioOmni input),
        sleep_feat_po.npy [E,200], sleep_teachers.json
  status.json  {"ecg": "ok"|reason, "sleep": "ok"|reason}
Teachers are fitted on the POOL ONLY (classical percentile calibration, proto k-means); test is scored only.

Modes: --tag full (everything) | --tag smoke (tiny subset, same code path) ; env PTBXL, MESA, BENCH_DIR,
HF_HOME, PYTHONPATH(~/PhysioOmni). --ckpt random = architecture-only (local CPU tests).
"""
from __future__ import annotations
import os, sys, glob, json, time, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
from bench_common import bench_dir, write_json, all_metrics, ECG_BASE_RATE, SLEEP_BASE_RATE, K

CLS_KEYS = ["heart_rate", "qrs_ms", "qt_ms", "pr_ms", "st_anterior", "st_inferior", "st_lateral", "sokolow_mv"]
SLEEP_KEYS = ["delta", "theta", "alpha", "sigma", "beta", "spindle", "tone"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------- workers (top level -> picklable)
def _ecg_one(args):
    root, fn_lr, fn_hr, use_hr = args
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    from ecg_ptbxl import read_waveform, read_waveform_hr, ecg_numeric_features
    from physioomni_perceiver import preprocess, to_patches
    lr = read_waveform(root, fn_lr)                                    # (1000,12) mV @100 Hz
    cnn = ((lr - lr.mean(0)) / (lr.std(0) + 1e-6)).T.astype(np.float16)
    src, fs = ((read_waveform_hr(root, fn_hr).T, 500) if use_hr else (lr.T, 100))
    xp = preprocess(src, fs, "ecg")                                    # [12, 5000] uV/100 @500 Hz
    po = np.stack([to_patches(xp[i], 100)[0] for i in range(12)]).astype(np.float16)   # [12,50,100]
    try:
        f = ecg_numeric_features(lr, fs=100); num = [float(f.get(k, np.nan)) for k in CLS_KEYS]
    except Exception:
        num = [np.nan] * len(CLS_KEYS)
    return cnn, po, num


def _sleep_one(path):
    warnings.filterwarnings("ignore"); np.seterr(all="ignore")
    from physioomni_perceiver import preprocess
    from signal_findings import sleep_raw_features
    d = np.load(path)
    y = d["y"].astype(np.int64); keep = y >= 0
    sig = d["sig"].astype(np.float32)
    sig = (sig[:, 0, :] if sig.ndim == 3 else sig)[keep]               # [n, 6000] z-scored EEG @200 Hz
    y = y[keep]
    po = preprocess(sig, 200, "eeg_sleep").reshape(len(sig), 30, 200).astype(np.float16)
    feats = np.array([[sleep_raw_features(e, 200)[k] for k in SLEEP_KEYS] for e in sig], np.float32)
    return os.path.splitext(os.path.basename(path))[0], sig.astype(np.float16), po, feats, y


def frozen_features(task, X_po, device, ckpt):
    """Frozen PhysioOmni CLS per lead/sequence -> [N, L*n_embd]. X_po: ECG [N,12,50,100] | sleep [N,30,200]."""
    import torch
    from physioomni_perceiver import PhysioOmniEncoder, ECG_LEADS
    enc = PhysioOmniEncoder("ecg" if task == "ecg" else "eeg_sleep", ckpt_dir=ckpt, device=device,
                            leads=ECG_LEADS if task == "ecg" else ("EEG",))
    m = enc.model.eval()
    X = X_po if X_po.ndim == 4 else X_po[:, None]
    N, L, n, P = X.shape
    out = np.zeros((N, L * enc.n_embd), np.float32)
    bs = max(1, 4096 // L)
    with torch.no_grad():
        for i in range(0, N, bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).float().to(device).reshape(-1, n, P)
            T = torch.arange(n, device=device).expand(xb.shape[0], n)
            C = torch.full((xb.shape[0], n), enc.ch_idx, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                z = m.forward_features(xb, input_chans=C, input_times=T)
            out[i:i + bs] = z.float().reshape(-1, L * enc.n_embd).cpu().numpy()
    return out


def proto_teacher(task, F, pool):
    from signal_findings import FindingDetector
    br = np.array(ECG_BASE_RATE if task == "ecg" else SLEEP_BASE_RATE, float); br = br / br.sum()
    det = FindingDetector(task, "proto", encoder=None, n_classes=K, base_rate=br)
    det.fit_proto(F[pool])                                             # label-free, POOL ONLY
    S = det.proto_scores(F)
    return S.argmax(1).astype(np.int8), S.astype(np.float32)


def teacher_report(y, split, **pseudos):
    rep = {}
    for name, p in pseudos.items():
        rep[name] = {part: all_metrics(y[split == s], p[split == s]) for part, s in (("pool", 0), ("test", 1))}
    return rep


# ----------------------------------------------------------------- ECG
def prep_ecg(out, root, smoke, workers, device, ckpt):
    from ecg_ptbxl import load_meta, has_hr
    from signal_findings import ecg_findings_from_numeric
    from manual_rules import ecg_rule
    meta = load_meta(root)
    meta = meta[meta.strat_fold.isin(list(range(1, 9)) + [10])].reset_index(drop=True)
    use_hr = has_hr(root, meta)
    cols = ["filename_lr"] + (["filename_hr"] if use_hr else [])
    ok = np.ones(len(meta), bool)
    for c in cols:
        ok &= np.array([os.path.exists(os.path.join(root, f + ".hea")) for f in meta[c]])
    if (~ok).any():
        log(f"[ecg] dropping {(~ok).sum()} records with missing files")
    meta = meta[ok].reset_index(drop=True)
    if smoke:
        import pandas as pd
        meta = pd.concat([meta[meta.strat_fold <= 8].head(48), meta[meta.strat_fold == 10].head(24)]
                         ).reset_index(drop=True)
    split = (meta.strat_fold == 10).to_numpy().astype(np.int8)
    y = meta.super_label.to_numpy().astype(np.int8)
    log(f"[ecg] {len(meta)} records (pool {int((split == 0).sum())}, test {int(split.sum())}); "
        f"PhysioOmni input from {'records500' if use_hr else 'records100 (upsampled)'}")

    from concurrent.futures import ProcessPoolExecutor
    jobs = [(root, a, b, use_hr) for a, b in zip(meta.filename_lr, meta.filename_hr if use_hr else meta.filename_lr)]
    N = len(jobs)
    Xc = np.lib.format.open_memmap(os.path.join(out, "ecg_cnn.npy"), "w+", np.float16, (N, 12, 1000))
    Xp = np.lib.format.open_memmap(os.path.join(out, "ecg_po.npy"), "w+", np.float16, (N, 12, 50, 100))
    NUM = np.zeros((N, len(CLS_KEYS)), np.float32)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (c, p, num) in enumerate(ex.map(_ecg_one, jobs, chunksize=max(1, N // (workers * 16)))):
            Xc[i], Xp[i], NUM[i] = c, p, num
            if i % 4000 == 0:
                log(f"  ecg records {i}/{N} ({time.time() - t0:.0f}s)")
    Xc.flush(); Xp.flush()
    log(f"[ecg] inputs done in {time.time() - t0:.0f}s; NaN-feature records: {int(np.isnan(NUM).all(1).sum())}")

    F = frozen_features("ecg", np.load(os.path.join(out, "ecg_po.npy"), mmap_mode="r"), device, ckpt)
    np.save(os.path.join(out, "ecg_feat_po.npy"), F)
    pseudo_cls = np.array([ecg_rule(ecg_findings_from_numeric(dict(zip(CLS_KEYS, r))))[0] for r in NUM], np.int8)
    pseudo_proto, S = proto_teacher("ecg", F, split == 0)
    np.savez(os.path.join(out, "ecg_meta.npz"), ecg_id=meta.ecg_id.to_numpy(), patient=meta.patient_id.to_numpy(),
             fold=meta.strat_fold.to_numpy(), split=split, y=y, pseudo_classical=pseudo_cls,
             pseudo_proto=pseudo_proto, proto_scores=S, numeric=NUM)
    rep = teacher_report(y, split, classical=pseudo_cls, proto=pseudo_proto)
    write_json(os.path.join(out, "ecg_teachers.json"), rep)
    log(f"[ecg] teachers (test macro-F1): classical {rep['classical']['test']['macro_f1']:.3f} | "
        f"proto {rep['proto']['test']['macro_f1']:.3f}")
    return "ok"


# ----------------------------------------------------------------- SLEEP
def canonical_split(data_dir, seed=20240619, frac_dev=0.5):
    """Identical to sleep_biot.canonical_split / data_r2.split_subjects (paper's test subjects)."""
    paths = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    items = sorted({os.path.splitext(os.path.basename(p))[0]: p for p in paths}.items())
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(items))
    k = int(len(items) * frac_dev)
    return [items[i][1] for i in idx[:k]], [items[i][1] for i in idx[k:]]


def prep_sleep(out, mesa, smoke, workers, device, ckpt):
    if not mesa or not os.path.isdir(mesa) or not glob.glob(os.path.join(mesa, "*.npz")):
        return f"missing: no *.npz under MESA='{mesa}'"
    from signal_findings import FindingDetector
    from manual_rules import sleep_aasm_rule
    dev_p, test_p = canonical_split(mesa)
    if smoke:
        dev_p, test_p = dev_p[:3], test_p[:2]
    paths = dev_p + test_p
    log(f"[sleep] {len(paths)} subjects (dev {len(dev_p)}, test {len(test_p)})")
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); parts = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_sleep_one, paths)):
            parts.append(r)
            if i % 40 == 0:
                log(f"  sleep subjects {i}/{len(paths)} ({time.time() - t0:.0f}s)")
    names = [p[0] for p in parts]
    subj = np.concatenate([np.full(len(p[4]), i, np.int32) for i, p in enumerate(parts)])
    split = np.concatenate([np.full(len(p[4]), 0 if i < len(dev_p) else 1, np.int8) for i, p in enumerate(parts)])
    y = np.concatenate([p[4] for p in parts]).astype(np.int8)
    np.save(os.path.join(out, "sleep_x.npy"), np.concatenate([p[1] for p in parts]))
    np.save(os.path.join(out, "sleep_po.npy"), np.concatenate([p[2] for p in parts]))
    FE = np.concatenate([p[3] for p in parts]); del parts
    log(f"[sleep] {len(y)} epochs (dev {int((split == 0).sum())}, test {int(split.sum())}) in {time.time() - t0:.0f}s")

    t1 = time.time()
    det = FindingDetector("sleep", "classical")
    det.fit_raw([dict(zip(SLEEP_KEYS, r)) for r in FE[split == 0]])   # percentile calibration: DEV POOL ONLY
    PC = det.calibrate_matrix(FE, SLEEP_KEYS)                          # vectorized (all epochs)
    pseudo_cls = np.array([sleep_aasm_rule(dict(zip(SLEEP_KEYS, r)))[0] for r in PC], np.int8)
    log(f"[sleep] classical teacher on {len(FE)} epochs in {time.time() - t1:.0f}s")
    F = frozen_features("sleep", np.load(os.path.join(out, "sleep_po.npy"), mmap_mode="r"), device, ckpt)
    np.save(os.path.join(out, "sleep_feat_po.npy"), F)
    pseudo_proto, S = proto_teacher("sleep", F, split == 0)
    np.savez(os.path.join(out, "sleep_meta.npz"), subj=subj, subj_names=np.array(names), split=split, y=y,
             pseudo_classical=pseudo_cls, pseudo_proto=pseudo_proto, proto_scores=S)
    rep = teacher_report(y, split, classical=pseudo_cls, proto=pseudo_proto)
    write_json(os.path.join(out, "sleep_teachers.json"), rep)
    log(f"[sleep] teachers (test kappa): classical {rep['classical']['test']['kappa']:.3f} | "
        f"proto {rep['proto']['test']['kappa']:.3f}")
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full", choices=["full", "smoke"])
    ap.add_argument("--tasks", default="ecg,sleep")
    ap.add_argument("--ptbxl", default=os.environ.get("PTBXL", os.path.expanduser("~/data/ptbxl")))
    ap.add_argument("--mesa", default=os.environ.get("MESA", os.path.expanduser("~/handbook/results/raweeg_mesa")))
    ap.add_argument("--ckpt", default=os.environ.get("PO_CKPT", ""))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="rebuild tasks already marked ok")
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    out = os.path.join(bench_dir(), args.tag); os.makedirs(out, exist_ok=True)
    log(f"[prep] tag={args.tag} out={out} device={device} workers={workers} ptbxl={args.ptbxl} mesa={args.mesa}")
    status_path = os.path.join(out, "status.json")
    status = json.load(open(status_path)) if os.path.exists(status_path) else {}
    need = {"ecg": ["ecg_meta.npz", "ecg_cnn.npy", "ecg_po.npy", "ecg_feat_po.npy"],
            "sleep": ["sleep_meta.npz", "sleep_x.npy", "sleep_po.npy", "sleep_feat_po.npy"]}
    for task in args.tasks.split(","):
        t0 = time.time()
        if (not args.force and status.get(task) == "ok"
                and all(os.path.exists(os.path.join(out, f)) for f in need[task])):
            log(f"[prep] {task}: already prepared in {out} -> skip (use --force to rebuild)")
            continue
        if task == "ecg":
            status["ecg"] = prep_ecg(out, args.ptbxl, args.tag == "smoke", workers, device, args.ckpt)
        else:
            status["sleep"] = prep_sleep(out, args.mesa, args.tag == "smoke", workers, device, args.ckpt)
        log(f"[prep] {task}: {status[task]} ({time.time() - t0:.0f}s)")
        write_json(status_path, status)
    if status.get("ecg") != "ok":
        sys.exit("[prep] ECG prep failed -> stop the chain")


if __name__ == "__main__":
    main()
