"""bench_run.py - one array task of the signal benchmark: (task, arm, kind) over all seeds / budgets.

kind = gold            -> regime gold(N), N in PROTO[task]['Ns'] (0 = whole pool)
kind = pseudo_<T>      -> regime zl(T) (teacher T pseudo-labels on the whole pool, no gold) and, from that
                          same stage-1 model, regime ours(T,N) (fine-tune on N gold, lr x0.3)
Every fit uses bench_common.fit (fixed budget, EMA, no selection). Results append to
$BENCH_RESULTS/<tag>/runs/<task>__<arm>__<kind>.jsonl (one line per config, config echoed) and test
predictions to .../preds/<key>.npy. RESUMABLE: configs already in the jsonl are skipped, so re-submitting
a timed-out task continues where it stopped.

  python bench_run.py --tag full --task ecg --arm po_ft --kind gold
  python bench_run.py --tag smoke --all --seeds 0 --steps_override 5      (smoke: every task x arm x kind)
"""
from __future__ import annotations
import os, sys, json, time, copy, argparse
import numpy as np
from bench_common import (bench_dir, results_dir, PROTO, n_steps, build_model, fit, predict, all_metrics,
                          sample_gold, STAGE2_LR_MULT)

ARMS, KINDS = ["cnn", "po_probe", "po_ft"], ["gold", "pseudo_classical", "pseudo_proto"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def load_task(tag, task, arm):
    d = os.path.join(bench_dir(), tag)
    st = json.load(open(os.path.join(d, "status.json")))
    if st.get(task) != "ok":
        return None, st.get(task, "not prepared")
    M = dict(np.load(os.path.join(d, f"{task}_meta.npz"), allow_pickle=True))
    groups = M["patient"] if task == "ecg" else M["subj"]
    if arm == "po_probe":
        F = np.load(os.path.join(d, f"{task}_feat_po.npy")).astype(np.float32)
        pool = M["split"] == 0
        mu, sd = F[pool].mean(0), F[pool].std(0) + 1e-6            # unsupervised standardization, pool stats
        X = (F - mu) / sd
    else:
        name = {("ecg", "cnn"): "ecg_cnn", ("ecg", "po_ft"): "ecg_po",
                ("sleep", "cnn"): "sleep_x", ("sleep", "po_ft"): "sleep_po"}[(task, arm)]
        X = np.load(os.path.join(d, f"{name}.npy"))                 # into RAM (a few GB)
    return dict(X=X, y=M["y"].astype(np.int64), split=M["split"], groups=groups,
                pseudo_classical=M["pseudo_classical"].astype(np.int64),
                pseudo_proto=M["pseudo_proto"].astype(np.int64)), "ok"


def run(tag, task, arm, kind, seeds, steps_override, device, ckpt):
    out = os.path.join(results_dir(), tag)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True); os.makedirs(os.path.join(out, "preds"), exist_ok=True)
    jl = os.path.join(out, "runs", f"{task}__{arm}__{kind}.jsonl")
    done = set()
    if os.path.exists(jl):
        done = {json.loads(l)["key"] for l in open(jl) if l.strip()}
    D, st = load_task(tag, task, arm)
    if D is None:
        log(f"[skip] {task}: {st}")
        with open(jl, "a") as f:
            f.write(json.dumps({"key": f"{task}|SKIPPED", "skipped": st}) + "\n")
        return
    pool, test = np.where(D["split"] == 0)[0], np.where(D["split"] == 1)[0]
    Xp, Xt = D["X"][pool], D["X"][test]
    yp, yt, gp = D["y"][pool], D["y"][test], D["groups"][pool]
    feat_dim = D["X"].shape[1] if arm == "po_probe" else None
    P = PROTO[task]
    S = (lambda n, stage2=False: steps_override) if steps_override else (lambda n, stage2=False: n_steps(n, task, stage2))
    log(f"[run] {task}/{arm}/{kind} pool {len(pool)} test {len(test)} seeds {seeds} device {device}")

    def record(key, regime, teacher, N, seed, n_train, steps, pred, t0):
        np.save(os.path.join(out, "preds", key.replace("|", "__") + ".npy"), pred)
        rec = dict(key=key, tag=tag, task=task, arm=arm, kind=kind, regime=regime, teacher=teacher, N=N,
                   seed=seed, n_train=int(n_train), steps=int(steps), time_s=round(time.time() - t0, 1),
                   **all_metrics(yt, pred))
        with open(jl, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"  {key}: macro-F1 {rec['macro_f1']:.3f} kappa {rec['kappa']:.3f} ({rec['time_s']}s, {steps} steps)")

    def new_model(seed):
        import torch
        torch.manual_seed(seed); np.random.seed(seed)                # seeds the head / CNN INITIALIZATION too
        return build_model(task, arm, feat_dim=feat_dim, device=device, ckpt_dir=ckpt)

    for seed in seeds:
        if kind == "gold":
            for N in P["Ns"]:
                key = f"{task}|{arm}|gold|-|N{N}|s{seed}"
                if key in done:
                    continue
                t0 = time.time(); idx = sample_gold(task, yp, gp, N, seed)
                m = fit(new_model(seed), arm, task, Xp[idx], yp[idx], S(len(idx)), seed, device)
                record(key, "gold", "-", N, seed, len(idx), S(len(idx)), predict(m, arm, task, Xt, device), t0)
                del m
        else:
            T = kind.replace("pseudo_", "")
            keys = [f"{task}|{arm}|zl|{T}|N0|s{seed}"] + [f"{task}|{arm}|ours|{T}|N{N}|s{seed}" for N in P["ours_Ns"]]
            if all(k in done for k in keys):
                continue
            t0 = time.time(); ps = D[f"pseudo_{T}"][pool]
            m1 = fit(new_model(seed), arm, task, Xp, ps, S(len(pool)), seed, device)
            if keys[0] not in done:
                record(keys[0], "zl", T, 0, seed, len(pool), S(len(pool)), predict(m1, arm, task, Xt, device), t0)
            for N, key in zip(P["ours_Ns"], keys[1:]):
                if key in done:
                    continue
                t1 = time.time(); idx = sample_gold(task, yp, gp, N, seed)
                m2 = fit(copy.deepcopy(m1), arm, task, Xp[idx], yp[idx], S(len(idx), True), seed + 1000, device,
                         lr_mult=STAGE2_LR_MULT)
                record(key, "ours", T, N, seed, len(idx), S(len(idx), True), predict(m2, arm, task, Xt, device), t1)
                del m2
            del m1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--task"); ap.add_argument("--arm"); ap.add_argument("--kind")
    ap.add_argument("--all", action="store_true", help="every task x arm x kind (smoke)")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps_override", type=int, default=0, help="smoke only")
    ap.add_argument("--ckpt", default=os.environ.get("PO_CKPT", ""))
    args = ap.parse_args()
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = [int(s) for s in args.seeds.split(",")]
    combos = ([(t, a, k) for t in ("ecg", "sleep") for a in ARMS for k in KINDS] if args.all
              else [(args.task, args.arm, args.kind)])
    for t, a, k in combos:
        assert a in ARMS and k in KINDS and t in PROTO, (t, a, k)
        run(args.tag, t, a, k, seeds, args.steps_override, device, args.ckpt)
    log("[run] done")


if __name__ == "__main__":
    main()
