"""bench2_run.py - one array task of bench2 (docs/bench2_plan.md, A/C/D): (task, arm, kind, teacher, loss), 5 seeds.

  --kind gold           regime gold(N) for N in PROTO[task]['Ns'] (0 = whole pool), CE
  --kind pseudo         regime zl(teacher, loss) on the whole pool (no gold) and, unless --no_ours, from that same
                        stage-1 model regime ours(teacher, loss, N): fine-tune on N gold with CE, lr x0.3
Teachers: dr/skin  vlm72b (headline, in *_meta.npz) | qwen3vl | medgemma (CSV from the vlm2 job)
          ecg      classical (v1) | v2          sleep  classical | hmm (AASM-transition Viterbi, alpha 0.6)
Every fit = bench_common.fit (fixed budget, EMA, no label-based selection). Results append to
$BENCH_RESULTS2/<tag>/runs/<name>.jsonl (vlm2 teacher CSVs in $BENCH_RESULTS2/<tag>/vlm2/); test predictions to preds/<key>.npy (probabilities float16 for image tasks
and for zl / gold-N0 signal runs, else int8 labels). RESUMABLE: configs already in the jsonl are skipped.
"""
from __future__ import annotations
import os, json, time, copy, argparse
import numpy as np
from bench_common import (bench_dir, PROTO, NUM_CLASSES, n_steps, build_model, fit, predict_proba, all_metrics,
                          sample_gold, STAGE2_LR_MULT, IS_IMAGE)

IMAGE_ARMS, SIGNAL_ARMS = ["r18_224", "r18_512", "cnx_512"], ["cnn", "po_ft"]
TEACHERS = {"dr": ["vlm72b", "qwen3vl", "medgemma"], "skin": ["vlm72b", "qwen3vl", "medgemma"],
            "ecg": ["classical", "v2"], "sleep": ["classical", "hmm", "mm", "mm_eeg"], "sleepmm": ["classical", "hmm", "mm", "mm_eeg"]}
SLEEP3_KEY = {"mm": "pseudo_mm_eogemg_hmm", "mm_eeg": "pseudo_mm_eeg_hmm"}   # bench3 (sleep3_meta.npz)


def results2_dir():
    return os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


class Rows:
    """Lazy row view X[rows[i]] over a (memory-mapped) array; supports int-array and slice indexing."""
    def __init__(self, X, rows):
        self.X, self.rows = X, np.asarray(rows)
        self.shape = (len(self.rows),) + tuple(X.shape[1:])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.X[self.rows[i]]


def vlm2_pseudo(tag, task, teacher, ids):
    """Map a vlm2 teacher CSV (id, pseudo) onto the cached image order; -1 where missing/unparsed."""
    import pandas as pd
    p = os.path.join(results2_dir(), tag, "vlm2", f"{task}_{teacher}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p); idc = "id_code" if task == "dr" else "image_id"
    m = dict(zip(d[idc].astype(str), d["pseudo"].astype(int)))
    return np.array([m.get(str(i), -1) for i in ids], np.int64)


def load_task(tag, task, arm, teacher):
    d = os.path.join(bench_dir(), tag)
    st = {}
    for f in ("status.json", "status2.json", "status3.json"):
        if os.path.exists(os.path.join(d, f)):
            st.update(json.load(open(os.path.join(d, f))))
    key = {"ecg": "ecg", "sleep": "sleep", "dr": "dr", "skin": "skin", "sleepmm": "sleepmm"}[task]
    if st.get(key) != "ok":
        return None, f"{task} not prepared ({st.get(key)})"
    if IS_IMAGE(task):
        M = dict(np.load(os.path.join(d, f"{task}_meta.npz"), allow_pickle=True))
        X = np.load(os.path.join(d, f"{task}_img.npy"))           # into RAM (DR 2.9 GB, skin 7.9 GB): random
                                                                  # reads from a GPFS memmap were I/O-bound
        ps = None
        if teacher in ("vlm72b",):
            ps = M["pseudo_vlm72b"].astype(np.int64)
        elif teacher not in ("-", None):
            ps = vlm2_pseudo(tag, task, teacher, M["ids"])
            if ps is None:
                return None, f"teacher csv {task}_{teacher}.csv not found"
        return dict(X=X, y=M["y"].astype(np.int64), split=M["split"], groups=M["groups"], pseudo=ps), "ok"
    M = dict(np.load(os.path.join(d, ("sleep" if task == "sleepmm" else task) + "_meta.npz"), allow_pickle=True))
    groups = M["patient"] if task == "ecg" else M["subj"]
    name = {("ecg", "cnn"): "ecg_cnn", ("ecg", "po_ft"): "ecg_po", ("sleep", "cnn"): "sleep_x",
            ("sleep", "po_ft"): "sleep_po", ("sleepmm", "cnn"): "sleepmm_x"}[(task, arm)]
    X = np.load(os.path.join(d, f"{name}.npy"), mmap_mode="r")
    ps = None
    if teacher == "classical":
        ps = M["pseudo_classical"].astype(np.int64)
    elif teacher == "v2":
        if st.get("ecg2") != "ok":
            return None, "ecg2 not prepared"
        ps = np.load(os.path.join(d, "ecg2_meta.npz"))["pseudo_v2"].astype(np.int64)
    elif teacher == "hmm":
        if st.get("sleep2") != "ok":
            return None, "sleep2 not prepared"
        ps = np.load(os.path.join(d, "sleep2_meta.npz"))["pseudo_hmm_rule_a60"].astype(np.int64)
    elif teacher in SLEEP3_KEY:
        if st.get("sleepmm") != "ok":
            return None, "sleepmm (bench3) not prepared"
        ps = np.load(os.path.join(d, "sleep3_meta.npz"))[SLEEP3_KEY[teacher]].astype(np.int64)
    return dict(X=X, y=M["y"].astype(np.int64), split=M["split"], groups=groups, pseudo=ps), "ok"


def run(tag, task, arm, kind, teacher, loss, seeds, steps_override, device, ckpt, ours=True):
    out = os.path.join(results2_dir(), tag)
    for sub in ("runs", "preds"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    name = f"{task}__{arm}__{kind}" + ("" if kind == "gold" else f"__{teacher}__{loss}")
    jl = os.path.join(out, "runs", name + ".jsonl")
    done = {json.loads(l)["key"] for l in open(jl) if l.strip()} if os.path.exists(jl) else set()
    D, st = load_task(tag, task, arm, teacher if kind != "gold" else "-")
    if D is None:
        log(f"[skip] {name}: {st}")
        with open(jl, "a") as f:
            f.write(json.dumps({"key": f"{name}|SKIPPED", "skipped": st}) + "\n")
        return
    K = NUM_CLASSES[task]
    pool, test = np.where(D["split"] == 0)[0], np.where(D["split"] == 1)[0]
    image = IS_IMAGE(task)
    Xp, Xt = (Rows(D["X"], pool), Rows(D["X"], test)) if image else (np.asarray(D["X"][pool]), np.asarray(D["X"][test]))
    yp, yt, gp = D["y"][pool], D["y"][test], D["groups"][pool]
    P = PROTO[task]
    S = (lambda n, stage2=False: steps_override) if steps_override else (lambda n, stage2=False: n_steps(n, task, stage2))
    log(f"[run] {name} pool {len(pool)} test {len(test)} seeds {seeds} device {device}")

    def record(key, regime, N, seed, n_train, steps, proba, t0):
        pred = proba.argmax(1).astype(np.int8)
        keep_proba = image or regime == "zl" or (regime == "gold" and N == 0)
        np.save(os.path.join(out, "preds", key.replace("|", "__") + ".npy"),
                proba.astype(np.float16) if keep_proba else pred)
        rec = dict(key=key, tag=tag, task=task, arm=arm, kind=kind, regime=regime, teacher=teacher if regime != "gold" else "-",
                   loss=loss if regime != "gold" else "ce", N=N, seed=seed, n_train=int(n_train), steps=int(steps),
                   time_s=round(time.time() - t0, 1), **all_metrics(yt, pred, K))
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  {key}: macro-F1 {rec['macro_f1']:.3f} kappa {rec['kappa']:.3f} qwk {rec['qwk']:.3f} ({rec['time_s']}s, {steps} steps)")

    def new_model(seed):
        import torch
        torch.manual_seed(seed); np.random.seed(seed)
        return build_model(task, arm, device=device, ckpt_dir=ckpt)

    for seed in seeds:
        if kind == "gold":
            for N in P["Ns"]:
                key = f"{task}|{arm}|gold|-|ce|N{N}|s{seed}"
                if key in done:
                    continue
                t0 = time.time(); idx = sample_gold(task, yp, gp, N, seed, k=K)
                m = fit(new_model(seed), arm, task, _sub(Xp, idx, image), yp[idx], S(len(idx)), seed, device)
                record(key, "gold", N, seed, len(idx), S(len(idx)), predict_proba(m, arm, task, Xt, device), t0)
                del m
            continue
        keys = [f"{task}|{arm}|zl|{teacher}|{loss}|N0|s{seed}"]
        if ours:
            keys += [f"{task}|{arm}|ours|{teacher}|{loss}|N{N}|s{seed}" for N in P["ours_Ns"]]
        if all(k in done for k in keys):
            continue
        t0 = time.time()
        ps = D["pseudo"][pool]; ok = np.where(ps >= 0)[0]               # teacher abstentions are not trained on
        m1 = fit(new_model(seed), arm, task, _sub(Xp, ok, image), ps[ok], S(len(ok)), seed, device, loss=loss)
        if keys[0] not in done:
            record(keys[0], "zl", 0, seed, len(ok), S(len(ok)), predict_proba(m1, arm, task, Xt, device), t0)
        if ours:
            for N, key in zip(P["ours_Ns"], keys[1:]):
                if key in done:
                    continue
                t1 = time.time(); idx = sample_gold(task, yp, gp, N, seed, k=K)
                m2 = fit(copy.deepcopy(m1), arm, task, _sub(Xp, idx, image), yp[idx], S(len(idx), True), seed + 1000,
                         device, lr_mult=STAGE2_LR_MULT)
                record(key, "ours", N, seed, len(idx), S(len(idx), True), predict_proba(m2, arm, task, Xt, device), t1)
                del m2
        del m1


def _sub(X, idx, image):
    return Rows(X.X, X.rows[idx]) if image else X[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--task", required=True); ap.add_argument("--arm", required=True)
    ap.add_argument("--kind", required=True, choices=["gold", "pseudo"])
    ap.add_argument("--teacher", default="-"); ap.add_argument("--loss", default="ce", choices=["ce", "gce"])
    ap.add_argument("--no_ours", action="store_true")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps_override", type=int, default=0, help="smoke only")
    ap.add_argument("--ckpt", default=os.environ.get("PO_CKPT", ""))
    a = ap.parse_args()
    arms = IMAGE_ARMS if IS_IMAGE(a.task) else SIGNAL_ARMS
    assert a.arm in arms, (a.task, a.arm)
    assert a.kind == "gold" or a.teacher in TEACHERS[a.task], (a.task, a.teacher)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run(a.tag, a.task, a.arm, a.kind, a.teacher, a.loss, [int(s) for s in a.seeds.split(",")], a.steps_override,
        device, a.ckpt, ours=not a.no_ours)
    log("[run] done")


if __name__ == "__main__":
    main()
