"""bench_collect.py - aggregate the benchmark into SUMMARY.md + summary.json (docs/bench_plan.md).

Tables per task: rows = gold(N) / zl(T) / ours(T,N); columns = cnn / po_probe / po_ft (seed mean +/- std of the
primary metric: ECG macro-F1, sleep Cohen kappa). Contrasts po_ft-cnn, po_probe-cnn, po_ft-po_probe with a
GROUPED bootstrap 95% CI (ECG: patients, sleep: subjects; nboot from --nboot). Teacher rows from prep.
Missing configs are listed explicitly (numbers from a partial run must say so).

  python bench_collect.py --tag full
"""
from __future__ import annotations
import os, json, glob, argparse
import numpy as np
from bench_common import bench_dir, results_dir, PROTO, PRIMARY, boot_ci_diff, write_json

ARMS = ["cnn", "po_probe", "po_ft"]
CONTRASTS = [("po_ft", "cnn"), ("po_probe", "cnn"), ("po_ft", "po_probe")]
REF = {  # paper / earlier numbers, for orientation only (different protocol: gold-val epoch selection)
    "ecg": "paper 1D-CNN from scratch (gold-val selection): N=50 0.198, 200 0.395, 1000 0.471; ceiling 0.605; "
           "paper zero-label student 0.253",
    "sleep": "paper BIOT fine-tune (labels only): 8 nights kappa 0.41, 30 nights 0.49; paper zero-label student 0.255; "
             "ceiling 0.660",
}


def rows_for(task):
    P = PROTO[task]
    r = [("gold", "-", N) for N in P["Ns"]]
    for T in ("classical", "proto"):
        r += [("zl", T, 0)] + [("ours", T, N) for N in P["ours_Ns"]]
    return r


def label(task, regime, T, N):
    unit = "" if task == "ecg" else " nights"
    n = "all" if N == 0 else f"{N}{unit}"
    return {"gold": f"gold N={n}", "zl": f"zero-label ({T})", "ours": f"{T} + N={n} gold"}[regime]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--nboot", type=int, default=1000)
    args = ap.parse_args()
    out = os.path.join(results_dir(), args.tag)
    os.makedirs(out, exist_ok=True)
    recs = []
    for f in glob.glob(os.path.join(out, "runs", "*.jsonl")):
        recs += [json.loads(l) for l in open(f) if l.strip()]
    recs = [r for r in recs if "skipped" not in r]
    by = {}
    for r in recs:
        by.setdefault((r["task"], r["arm"], r["regime"], r["teacher"], r["N"]), {})[r["seed"]] = r
    md, js = [f"# Signal benchmark — tag `{args.tag}`\n",
              "Protocol: docs/bench_plan.md (fixed budget, EMA, no label-based selection; test = PTB-XL fold 10 / "
              "MESA canonical test subjects). Cells: seed mean ± std (n seeds). CI: grouped bootstrap 95%.\n"], {}
    for task in ("ecg", "sleep"):
        met = PRIMARY[task]
        meta_p = os.path.join(bench_dir(), args.tag, f"{task}_meta.npz")
        if not os.path.exists(meta_p):
            md.append(f"\n## {task.upper()}: not prepared (see status.json)\n"); continue
        M = np.load(meta_p, allow_pickle=True)
        test = M["split"] == 1
        yt = M["y"][test].astype(np.int64)
        gt = (M["patient"] if task == "ecg" else M["subj"])[test]
        md.append(f"\n## {task.upper()} — primary metric: {met}\n")
        tp = os.path.join(bench_dir(), args.tag, f"{task}_teachers.json")
        if os.path.exists(tp):
            T = json.load(open(tp))
            md.append("Zero-label teachers on the test set: " + ", ".join(
                f"{k} {v['test'][met]:.3f}" for k, v in T.items()) + "\n")
        md.append("| condition | " + " | ".join(ARMS) + " | " + " | ".join(f"{a}−{b} CI95" for a, b in CONTRASTS) + " |")
        md.append("|---|" + "---|" * (len(ARMS) + len(CONTRASTS)))
        missing = []
        for regime, Tn, N in rows_for(task):
            cells, preds = [], {}
            for a in ARMS:
                d = by.get((task, a, regime, Tn, N), {})
                vals = [d[s][met] for s in sorted(d)]
                cells.append(f"{np.mean(vals):.3f} ± {np.std(vals):.3f} ({len(vals)})" if vals else "—")
                if len(vals) < 5:
                    missing.append(f"{label(task, regime, Tn, N)} / {a}: {len(vals)}/5 seeds")
                pp = []
                for s in sorted(d):
                    f = os.path.join(out, "preds", d[s]["key"].replace("|", "__") + ".npy")
                    if os.path.exists(f):
                        pp.append(np.load(f).astype(np.int64))
                preds[a] = pp
                js.setdefault(task, {}).setdefault(label(task, regime, Tn, N), {})[a] = {
                    "mean": float(np.mean(vals)) if vals else None, "std": float(np.std(vals)) if vals else None,
                    "n": len(vals), "per_seed": vals}
            cis = []
            for a, b in CONTRASTS:
                if preds[a] and preds[b]:
                    lo, hi = boot_ci_diff(yt, gt, preds[a], preds[b], met, nboot=args.nboot)
                    cis.append(f"[{lo:+.3f}, {hi:+.3f}]" + (" *" if lo > 0 or hi < 0 else ""))
                    js[task][label(task, regime, Tn, N)][f"{a}-{b}_CI95"] = [lo, hi]
                else:
                    cis.append("—")
            md.append(f"| {label(task, regime, Tn, N)} | " + " | ".join(cells) + " | " + " | ".join(cis) + " |")
        md.append("\n`*` = CI excludes 0.  Reference (different protocol, orientation only): " + REF[task] + "\n")
        if missing:
            md.append("Incomplete cells (numbers there are partial): " + "; ".join(missing) + "\n")
    text = "\n".join(md)
    open(os.path.join(out, "SUMMARY.md"), "w").write(text)
    write_json(os.path.join(out, "summary.json"), js)
    print(text)


if __name__ == "__main__":
    main()
