"""bench2_rare.py - rare-condition probe (docs/bench2_plan.md E / H11). CPU only, a few minutes.

For each rare PTB-XL code (and HAM10000 df / vasc, one-vs-rest) on the TEST split:
  zero-label manual rule                 (ecg_v2.rare_rules; skin: the VLM teacher's 7-class call)
  rule distilled into a PhysioOmni probe (logistic regression on frozen features, trained on the RULE's calls)
  few-shot supervised logistic regression with k = 5/10/20/50 gold positives (+ 20 negatives per positive),
      on (a) the manual's numeric features and (b) PhysioOmni features   [skin: frozen ConvNeXt features], 10 seeds
  fully supervised reference (all pool gold labels)
Primary metric balanced accuracy; also sensitivity, specificity, F1, AUROC (score-based arms).
Grouped bootstrap (patient / lesion) CI for: rule - few-shot(k=10).
"""
from __future__ import annotations
import os, json, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
from bench_common import bench_dir, bal_acc, boot_ci_diff, write_json

KS, NEG_PER_POS, NSEED = [5, 10, 20, 50], 20, 10


def binm(y, p, s=None):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fn, fp, tn = (y & p).sum(), (y & ~p).sum(), (~y & p).sum(), (~y & ~p).sum()
    r = dict(bal_acc=bal_acc(y.astype(int), p.astype(int), 2), sens=float(tp / max(1, tp + fn)),
             spec=float(tn / max(1, tn + fp)), f1=float(2 * tp / max(1, 2 * tp + fp + fn)), n_pos=int(y.sum()))
    if s is not None and 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score
        r["auroc"] = float(roc_auc_score(y, s))
    return r


def prep_X(F, pool):
    F = np.asarray(F, np.float64).copy()
    med = np.nanmedian(F[pool], 0); med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(F); F[bad] = np.take(med, np.where(bad)[1])
    mu, sd = F[pool].mean(0), F[pool].std(0) + 1e-6
    return (F - mu) / sd


def lr_fit_predict(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(class_weight="balanced", C=1.0, max_iter=3000)
    m.fit(Xtr, ytr.astype(int))
    s = m.decision_function(Xte)
    return s > 0, s


def fewshot(Xs, ypool_gold, pool, test, ytest, k, seed):
    rng = np.random.default_rng(seed)
    pos, neg = pool[ypool_gold], pool[~ypool_gold]
    if len(pos) < k:
        return None
    tr = np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, min(len(neg), NEG_PER_POS * k), replace=False)])
    out = {}
    for name, X in Xs.items():
        p, s = lr_fit_predict(X[tr], np.isin(tr, pos), X[test])
        out[name] = (p, s)
    return out


def probe(task_name, y_all, rule_all, Xs, pool, test, groups, nboot, distill_feat=None):
    """y_all: gold bool [N]; rule_all: zero-label manual call bool [N] (or None)."""
    yt, gt = y_all[test], groups[test]
    R = {"n_pos_pool": int(y_all[pool].sum()), "n_pos_test": int(yt.sum())}
    if yt.sum() == 0 or y_all[pool].sum() < KS[0]:
        R["skipped"] = "too few positives"; return R
    R["zero_label_rule"] = binm(yt, rule_all[test])
    if distill_feat is not None and rule_all[pool].any() and (~rule_all[pool]).any():
        p, s = lr_fit_predict(distill_feat[pool], rule_all[pool], distill_feat[test])
        R["zero_label_rule_distilled_probe"] = binm(yt, p, s)
    for name, X in Xs.items():
        p, s = lr_fit_predict(X[pool], y_all[pool], X[test])
        R[f"supervised_all_{name}"] = binm(yt, p, s)
    R["fewshot"] = {}
    for k in KS:
        runs = [fewshot(Xs, y_all[pool], pool, test, yt, k, sd) for sd in range(NSEED)]
        runs = [r for r in runs if r is not None]
        if not runs:
            continue
        for name in Xs:
            ms = [binm(yt, r[name][0], r[name][1]) for r in runs]
            agg = {m: [float(np.mean([x[m] for x in ms if m in x])), float(np.std([x[m] for x in ms if m in x]))]
                   for m in ms[0]}
            if k == 10 and nboot:
                lo, hi = boot_ci_diff(yt.astype(int), gt, [rule_all[test].astype(int)],
                                      [r[name][0].astype(int) for r in runs], "bal_acc", nboot=nboot, k=2)
                agg["rule_minus_this_bal_acc_ci95"] = [lo, hi]
            R["fewshot"][f"k{k}_{name}"] = agg
    print(f"  [{task_name}] pos test {int(yt.sum())} | rule bal-acc {R['zero_label_rule']['bal_acc']:.3f} | "
          + " | ".join(f"k10 {n} {R['fewshot'].get(f'k10_{n}', {}).get('bal_acc', [np.nan])[0]:.3f}" for n in Xs), flush=True)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full"); ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    d = os.path.join(bench_dir(), a.tag)
    out = os.path.join(os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2"), a.tag)
    st = {}
    for f in ("status.json", "status2.json"):
        if os.path.exists(os.path.join(d, f)):
            st.update(json.load(open(os.path.join(d, f))))
    res = {"ecg": {}, "skin": {}}
    if st.get("ecg") == "ok" and st.get("ecg2") == "ok":
        M = dict(np.load(os.path.join(d, "ecg_meta.npz"), allow_pickle=True))
        M2 = dict(np.load(os.path.join(d, "ecg2_meta.npz"), allow_pickle=True))
        pool, test = np.where(M["split"] == 0)[0], np.where(M["split"] == 1)[0]
        Xn = prep_X(M2["numeric_v2"], pool)
        Xp = prep_X(np.load(os.path.join(d, "ecg_feat_po.npy")), pool)
        for j, c in enumerate(M2["rare_codes"]):
            res["ecg"][str(c)] = probe(f"ecg {c}", M2["rare_y"][:, j], M2["rare_rule"][:, j],
                                       {"manual_features": Xn, "physioomni": Xp}, pool, test, M["patient"], a.nboot,
                                       distill_feat=Xp)
    if st.get("skin") == "ok":
        M = dict(np.load(os.path.join(d, "skin_meta.npz"), allow_pickle=True))
        pool, test = np.where(M["split"] == 0)[0], np.where(M["split"] == 1)[0]
        Xc = prep_X(np.load(os.path.join(d, "skin_feat_cnx.npy")), pool)
        for c, name in ((3, "df"), (6, "vasc")):
            res["skin"][name] = probe(f"skin {name}", M["y"] == c, M["pseudo_vlm72b"] == c,
                                      {"imagenet_convnext": Xc}, pool, test, M["groups"], a.nboot)
    write_json(os.path.join(out, "rare.json"), res)
    print("[rare] ->", os.path.join(out, "rare.json"))


if __name__ == "__main__":
    main()
