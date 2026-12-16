"""bench3_ext.py - E1 of docs/bench3_plan.md: external validation + zero-label site adaptation.

For each modality, 5 seeds, identical protocol to bench2 (bench_common.fit: fixed budget, EMA, no selection):
  sup       supervised on the SOURCE gold labels (all), applied unchanged at the target site
  zl        zero-label student on the SOURCE teacher labels, applied unchanged at the target site
  adapt     zl, then fine-tuned on the TARGET site's unlabeled pool with the manual teacher's labels there
            (lr x0.3, stage-2 budget)  -> "re-distil at the new hospital, still zero labels"
  local_zl  zero-label student trained from scratch on the target pool's teacher labels only
Targets / teachers:
  ecg  source PTB-XL (rule v2) -> Chapman-Shaoxing/Ningbo, MIMIC-IV-ECG (rule v2 run at the target, no refit)
  dr   source APTOS (Qwen3-VL teacher)  -> Messidor-2, IDRiD (Qwen3-VL teacher at the target)
  skin source HAM10000 (Qwen3-VL)       -> ISIC-2019 BCN+MSK (Qwen3-VL at the target)
Writes $BENCH_RESULTS2/<tag>/ext/<modality>__<target>__<route>__s<seed>.npy (test-set probabilities; also the
source test set as target 'source') and ext/<modality>.jsonl. Resumable (existing files are skipped).
"""
from __future__ import annotations
import os, json, time, copy, argparse
import numpy as np
from bench_common import bench_dir, n_steps, build_model, fit, predict_proba, STAGE2_LR_MULT, all_metrics, NUM_CLASSES


def results2_dir():
    return os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def status(d):
    st = {}
    for f in ("status.json", "status2.json", "status3.json"):
        if os.path.exists(os.path.join(d, f)):
            st.update(json.load(open(os.path.join(d, f))))
    return st


def vlm_pseudo(tag, task, ids):
    import pandas as pd
    p = os.path.join(results2_dir(), tag, "vlm2", f"{task}_qwen3vl.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p); idc = [c for c in ("id_code", "image_id", "id") if c in d.columns][0]
    m = dict(zip(d[idc].astype(str), d["pseudo"].astype(int)))
    return np.array([m.get(str(i), -1) for i in ids], np.int64)


def load_sets(tag, modality):
    """-> source dict(X, y, split, pseudo) and {target: dict(X, y, split, pseudo)} (y may be None for ECG targets
    with multi-label gold - evaluation then happens in the collector from the meta files)."""
    d = os.path.join(bench_dir(), tag); st = status(d)
    if modality == "ecg":
        M = dict(np.load(os.path.join(d, "ecg_meta.npz"), allow_pickle=True))
        src = dict(X=np.load(os.path.join(d, "ecg_cnn.npy")), y=M["y"].astype(np.int64), split=M["split"],
                   pseudo=np.load(os.path.join(d, "ecg2_meta.npz"))["pseudo_v2"].astype(np.int64))
        tg = {}
        for t in ("chapman", "mimic"):
            if st.get(t) == "ok":
                T = dict(np.load(os.path.join(d, f"{t}_meta.npz"), allow_pickle=True))
                tg[t] = dict(X=np.load(os.path.join(d, f"{t}_cnn.npy")), split=T["split"],
                             pseudo=T["pseudo_v2"].astype(np.int64))
        return "ecg", "cnn", src, tg
    task, targets = {"dr": ("dr", ("messidor", "idrid")), "skin": ("skin", ("isic",))}[modality]
    M = dict(np.load(os.path.join(d, f"{task}_meta.npz"), allow_pickle=True))
    ps = vlm_pseudo(tag, task, M["ids"])
    if ps is None:
        raise SystemExit(f"[ext] source teacher {task}_qwen3vl.csv missing")
    src = dict(X=np.load(os.path.join(d, f"{task}_img.npy")), y=M["y"].astype(np.int64), split=M["split"], pseudo=ps)
    tg = {}
    for t in targets:
        if st.get(t) != "ok":
            log(f"[ext] target {t}: {st.get(t)} -> skip"); continue
        T = dict(np.load(os.path.join(d, f"{t}_meta.npz"), allow_pickle=True))
        tp = vlm_pseudo(tag, t, T["ids"])
        if tp is None:
            log(f"[ext] target {t}: teacher csv missing -> adapt/local_zl skipped")
        tg[t] = dict(X=np.load(os.path.join(d, f"{t}_img.npy")), y=T["y"].astype(np.int64), split=T["split"], pseudo=tp)
    return task, "cnx_512", src, tg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full"); ap.add_argument("--modality", required=True, choices=["ecg", "dr", "skin"])
    ap.add_argument("--seeds", default="0,1,2,3,4"); ap.add_argument("--steps_override", type=int, default=0)
    a = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task, arm, src, tg = load_sets(a.tag, a.modality)
    out = os.path.join(results2_dir(), a.tag, "ext"); os.makedirs(out, exist_ok=True)
    jl = os.path.join(out, f"{a.modality}.jsonl")
    S = (lambda n, s2=False: a.steps_override) if a.steps_override else (lambda n, s2=False: n_steps(n, task, s2))
    K = NUM_CLASSES[task]
    sp, st_ = np.where(src["split"] == 0)[0], np.where(src["split"] == 1)[0]
    log(f"[ext] {a.modality}: source pool {len(sp)} test {len(st_)}; targets " +
        ", ".join(f"{t} pool {int((v['split'] == 0).sum())} test {int((v['split'] == 1).sum())}" for t, v in tg.items()))

    def path(target, route, seed):
        return os.path.join(out, f"{a.modality}__{target}__{route}__s{seed}.npy")

    def save(target, route, seed, proba, n_train, steps, t0, y=None):
        np.save(path(target, route, seed), proba.astype(np.float16))
        rec = dict(modality=a.modality, target=target, route=route, seed=seed, n_train=int(n_train), steps=int(steps),
                   time_s=round(time.time() - t0, 1))
        if y is not None:
            rec.update(all_metrics(y, proba.argmax(1), K))
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  {a.modality} {target} {route} s{seed}: " + (f"qwk {rec['qwk']:.3f} macro-F1 {rec['macro_f1']:.3f}" if y is not None else "saved"))

    def new(seed):
        torch.manual_seed(seed); np.random.seed(seed)
        return build_model(task, arm, device=device)

    def X_of(D, idx):
        return D["X"][idx]

    for seed in [int(s) for s in a.seeds.split(",")]:
        trained = {}
        for route, labels in (("sup", src["y"]), ("zl", src["pseudo"])):
            need = [path("source", route, seed)] + [path(t, route, seed) for t in tg]
            if all(os.path.exists(p) for p in need) and route == "sup":
                continue
            t0 = time.time(); idx = sp[labels[sp] >= 0]
            m = fit(new(seed), arm, task, X_of(src, idx), labels[idx], S(len(idx)), seed, device)
            trained[route] = m
            if not os.path.exists(path("source", route, seed)):
                save("source", route, seed, predict_proba(m, arm, task, X_of(src, st_), device), len(idx), S(len(idx)), t0,
                     src["y"][st_])
            for t, D in tg.items():
                if not os.path.exists(path(t, route, seed)):
                    te = np.where(D["split"] == 1)[0]
                    save(t, route, seed, predict_proba(m, arm, task, X_of(D, te), device), len(idx), S(len(idx)), t0,
                         D.get("y")[te] if D.get("y") is not None else None)
        for t, D in tg.items():
            if D.get("pseudo") is None:
                continue
            tp, te = np.where(D["split"] == 0)[0], np.where(D["split"] == 1)[0]
            tp = tp[D["pseudo"][tp] >= 0]
            ytest = D.get("y")[te] if D.get("y") is not None else None
            if not os.path.exists(path(t, "adapt", seed)):
                t0 = time.time()
                m = fit(copy.deepcopy(trained["zl"]), arm, task, X_of(D, tp), D["pseudo"][tp], S(len(tp), True), seed + 1000,
                        device, lr_mult=STAGE2_LR_MULT)
                save(t, "adapt", seed, predict_proba(m, arm, task, X_of(D, te), device), len(tp), S(len(tp), True), t0, ytest)
            if not os.path.exists(path(t, "local_zl", seed)):
                t0 = time.time()
                m = fit(new(seed), arm, task, X_of(D, tp), D["pseudo"][tp], S(len(tp)), seed, device)
                save(t, "local_zl", seed, predict_proba(m, arm, task, X_of(D, te), device), len(tp), S(len(tp)), t0, ytest)
        trained.clear()
    log("[ext] done")


if __name__ == "__main__":
    main()
