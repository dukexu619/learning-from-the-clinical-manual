"""bench3_collect.py - aggregate bench3 (docs/bench3_plan.md) into SUMMARY3.md / summary3.json.

  T1 ECG manual-completeness dose-response (E3)        T2 sleep perceivability ladder: EEG -> +EOG -> +EMG (E2)
  T3 external validation + zero-label site adaptation (E1)   T4 rhythm + external rare codes (E5)
  T5 label-free "will it work?" index (E4)             T6 subgroup fairness by sex / age (E6)
  T7 VLM reading the ECG image vs measured manual criteria (E7)   T8 dermoscopy teacher re-run + parser audit
Every section is independent: a missing input only drops that section.
"""
from __future__ import annotations
import os, glob, json, argparse, traceback
import numpy as np
from bench_common import (bench_dir, NUM_CLASSES, PRIMARY, all_metrics, boot_ci_diff, macro_f1, cohen_kappa, qwk,
                          bal_acc, confusion, write_json)

SUPER = ["NORM", "MI", "STTC", "CD", "HYP"]
STAGES = ["W", "N1", "N2", "N3", "REM"]


def results2_dir():
    return os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2")


def f(m, s=None):
    return "n/a" if m is None or not np.isfinite(m) else (f"{m:.3f}" if s is None else f"{m:.3f} ± {s:.3f}")


def ci_s(ci):
    return "n/a" if not ci else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def per_class_f1(y, p, k):
    cm = confusion(y, p, k).astype(float); tp = np.diag(cm)
    return 2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1)


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool); s = np.asarray(s, float); ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if 0 < y[ok].sum() < ok.sum() else np.nan


def auc_ci_diff(y, sa, sb, nboot, seed=0):
    rng = np.random.default_rng(seed); y = np.asarray(y, bool); n = len(y); d = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        if 0 < y[i].sum() < n:
            d.append(auroc(y[i], sa[i]) - auroc(y[i], sb[i]))
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if d else None


def bin_ss(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    return float((p & y).sum() / max(1, y.sum())), float((~p & ~y).sum() / max(1, (~y).sum()))


class Ctx:
    def __init__(self, tag, nboot):
        self.tag, self.nboot = tag, nboot
        self.d = os.path.join(bench_dir(), tag); self.r2 = os.path.join(results2_dir(), tag)
        self.st = {}
        for fn in ("status.json", "status2.json", "status3.json"):
            p = os.path.join(self.d, fn)
            if os.path.exists(p):
                self.st.update(json.load(open(p)))

    def npz(self, name):
        p = os.path.join(self.d, name)
        return dict(np.load(p, allow_pickle=True)) if os.path.exists(p) else None

    def csv(self, name):
        import pandas as pd
        p = os.path.join(self.r2, "vlm2", name)
        return pd.read_csv(p) if os.path.exists(p) else None

    def runs(self):
        rows = []
        for fn in glob.glob(os.path.join(self.r2, "runs", "*.jsonl")):
            for l in open(fn):
                if l.strip():
                    r = json.loads(l)
                    if "skipped" not in r:
                        rows.append(r)
        return rows

    def pred(self, key):
        a = np.load(os.path.join(self.r2, "preds", key.replace("|", "__") + ".npy"))
        return (a.astype(np.float32).argmax(1) if a.ndim == 2 else a.astype(int)), (a.astype(np.float32) if a.ndim == 2 else None)

    def ext(self, modality, target, route):
        ps = sorted(glob.glob(os.path.join(self.r2, "ext", f"{modality}__{target}__{route}__s*.npy")))
        return [np.load(p).astype(np.float32) for p in ps]


# ----------------------------------------------------------------- T1
def t1_dose(C, L, J):
    import ecg_v2 as E
    M, M2 = C.npz("ecg_meta.npz"), C.npz("ecg2_meta.npz")
    te = np.where(M["split"] == 1)[0]; y = M["y"][te].astype(int); g = M["patient"][te]
    V = M2["numeric_v2"][te]; sex = M2["sex"][te]; age = M2["age"][te]
    sx = [None if not np.isfinite(s) else int(s) for s in sex]
    run = lambda keys: np.array([E.rule_with_groups(E.from_vector(v), keys, s, a) for v, s, a in zip(V, sx, age)])
    allk = [k for _, ks in E.CRITERION_GROUPS for k in ks]
    L += ["## T1. ECG teacher vs how much of the manual is executable (PTB-XL test, no labels used)", "",
          "| step | criteria added | macro-F1 | NORM | MI | STTC | CD | HYP |", "|---|---|---|---|---|---|---|---|"]
    J["dose"] = []; enabled, first = [], None
    for i, (name, ks) in enumerate(E.CRITERION_GROUPS):
        enabled += ks; p = run(enabled)
        first = p if first is None else first
        pc = per_class_f1(y, p, 5); m = macro_f1(y, p)
        J["dose"].append(dict(step=i, name=name, macro_f1=m, per_class=pc.tolist()))
        L.append(f"| {i} | {name} | {m:.3f} | " + " | ".join(f"{x:.3f}" for x in pc) + " |")
    full = p
    ci = boot_ci_diff(y, g, [full], [first], "macro_f1", nboot=C.nboot)
    L += ["", f"Full manual − v1 scope: {macro_f1(y, full) - macro_f1(y, first):+.3f} {ci_s(ci)}", "",
          "Leave-one-group-out (full manual minus one criterion group):", "", "| removed | macro-F1 | Δ vs full |", "|---|---|---|"]
    J["dose_loo"] = []
    for name, ks in E.CRITERION_GROUPS[1:]:
        p = run([k for k in allk if k not in ks]); m = macro_f1(y, p)
        J["dose_loo"].append(dict(removed=name, macro_f1=m))
        L.append(f"| {name.lstrip('+ ')} | {m:.3f} | {m - macro_f1(y, full):+.3f} |")
    L.append("")


# ----------------------------------------------------------------- T2
def t2_sleep(C, L, J):
    from sleep_hmm import smooth_soft
    M, S2, S3 = C.npz("sleep_meta.npz"), C.npz("sleep2_meta.npz"), C.npz("sleep3_meta.npz")
    n = len(S3["pseudo_mm_eeg"]); split = M["split"][:n]; te = split == 1
    y = M["y"][:n][te].astype(int); g = M["subj"][:n][te]
    T = {"bench1 per-epoch EEG rule": M["pseudo_classical"][:n], "+ AASM transitions (bench2)": S2["pseudo_hmm_rule_a60"][:n]}
    for nm, lab in (("eeg", "multichannel rule, EEG only"), ("eog", "+ EOG (eye movements)"), ("eogemg", "+ EOG + chin EMG")):
        T[lab] = S3[f"pseudo_mm_{nm}"]; T[lab + " + transitions"] = S3[f"pseudo_mm_{nm}_hmm"]
    L += ["## T2. Sleep: same AASM manual, increasingly the signals the manual refers to (test nights)", "",
          "| teacher | κ | W | N1 | N2 | N3 | REM |", "|---|---|---|---|---|---|---|"]
    J["sleep_ladder"] = {}
    for k, p in T.items():
        p = p[te].astype(int); pc = per_class_f1(y, p, 5); kk = cohen_kappa(y, p)
        J["sleep_ladder"][k] = dict(kappa=kk, per_stage_f1=pc.tolist())
        L.append(f"| {k} | {kk:.3f} | " + " | ".join(f"{x:.3f}" for x in pc) + " |")
    a, b = T["+ EOG + chin EMG + transitions"][te].astype(int), T["+ AASM transitions (bench2)"][te].astype(int)
    L += ["", f"EEG+EOG+EMG (+transitions) − bench2 EEG-only teacher (+transitions): {cohen_kappa(y, a) - cohen_kappa(y, b):+.3f} "
              f"{ci_s(boot_ci_diff(y, g, [a], [b], 'kappa', nboot=C.nboot))}"]
    base = T["multichannel rule, EEG only + transitions"][te].astype(int)          # SAME rule, only the inputs change
    J["sleep_within_rule"] = {}
    for lab in ("+ EOG (eye movements) + transitions", "+ EOG + chin EMG + transitions"):
        q = T[lab][te].astype(int); ci = boot_ci_diff(y, g, [q], [base], "kappa", nboot=C.nboot)
        J["sleep_within_rule"][lab] = dict(delta=cohen_kappa(y, q) - cohen_kappa(y, base), ci=ci)
        L.append(f"Same rule, {lab.replace(' + transitions', '')} vs EEG only (both + transitions): "
                 f"{cohen_kappa(y, q) - cohen_kappa(y, base):+.3f} {ci_s(ci)}")
    L.append("")
    rows = [r for r in C.runs() if r["task"] == "sleepmm" or (r["task"] == "sleep" and r.get("teacher") in ("mm", "mm_eeg"))]
    if rows:
        L += ["Students (κ, mean ± sd over seeds; `+HMM` = AASM transitions applied to the student's probabilities):", "",
              "| task (input) | regime | teacher | N | κ | κ +HMM |", "|---|---|---|---|---|---|"]
        cfg = sorted({(r["task"], r["arm"], r["regime"], r["teacher"], r["N"]) for r in rows})
        J["sleep_students"] = {}
        for c in cfg:
            R = [r for r in rows if (r["task"], r["arm"], r["regime"], r["teacher"], r["N"]) == c]
            ks, kh = [], []
            for r in R:
                p, pr = C.pred(r["key"])
                ks.append(cohen_kappa(y, p))
                if pr is not None:
                    kh.append(cohen_kappa(y, smooth_soft(pr, g).astype(int)))
            m, s = float(np.mean(ks)), float(np.std(ks)); mh = float(np.mean(kh)) if kh else np.nan
            inp = "EEG+EOG+EMG" if c[0] == "sleepmm" else "EEG only"
            J["sleep_students"]["|".join(map(str, c))] = dict(kappa=m, sd=s, kappa_hmm=mh)
            L.append(f"| {inp} ({c[1]}) | {c[2]} | {c[3]} | {c[4]} | {f(m, s)} | {f(mh)} |")
    L.append("")


# ----------------------------------------------------------------- T3
def t3_external(C, L, J):
    J["external"] = {}
    L += ["## T3. External validation and zero-label site adaptation", "",
          "Routes: **sup** = supervised on source gold, applied unchanged; **zl** = zero-label source student, unchanged; "
          "**rule/teacher** = the manual teacher run at the new site (no refit); **adapt** = zl re-distilled on the new "
          "site's UNLABELED pool with the teacher's labels; **local_zl** = zero-label student trained only on that pool.", ""]
    # ---- ECG
    M = C.npz("ecg_meta.npz")
    if M is not None and glob.glob(os.path.join(C.r2, "ext", "ecg__*")):
        yP = M["y"][M["split"] == 1]
        L += ["**ECG — normal vs abnormal** (external: sinus-rhythm records only; abnormal = any diagnostic code)", "",
              "| site | route | AUROC | sensitivity | specificity |", "|---|---|---|---|---|"]
        for route in ("sup", "zl"):
            P = C.ext("ecg", "source", route)
            if P:
                au = [auroc(yP != 0, 1 - p[:, 0]) for p in P]; ss = [bin_ss(yP != 0, p.argmax(1) != 0) for p in P]
                L.append(f"| PTB-XL (source test) | {route} | {f(np.mean(au), np.std(au))} | {np.mean([s[0] for s in ss]):.3f} | {np.mean([s[1] for s in ss]):.3f} |")
        CM = C.npz("chapman_meta.npz")
        if CM is not None:
            te = np.where(CM["split"] == 1)[0]; sin = CM["sinus"][te]; yb = CM["abnormal"][te][sin]
            s, sp = bin_ss(yb, CM["pseudo_v2"][te][sin] != 0)
            L.append(f"| Chapman/Ningbo (China) | rule v2 (no refit) | n/a | {s:.3f} | {sp:.3f} |")
            J["external"]["chapman_rule"] = dict(sens=s, spec=sp)
            mean_scores = {}
            for route in ("sup", "zl", "adapt", "local_zl"):
                P = C.ext("ecg", "chapman", route)
                if not P:
                    continue
                au = [auroc(yb, 1 - p[sin][:, 0]) for p in P]; ss = [bin_ss(yb, p[sin].argmax(1) != 0) for p in P]
                mean_scores[route] = np.mean([1 - p[sin][:, 0] for p in P], 0)
                J["external"][f"chapman_{route}"] = dict(auroc=float(np.mean(au)), sd=float(np.std(au)),
                                                        sens=float(np.mean([x[0] for x in ss])), spec=float(np.mean([x[1] for x in ss])))
                L.append(f"| Chapman/Ningbo (China) | {route} | {f(np.mean(au), np.std(au))} | {np.mean([x[0] for x in ss]):.3f} | {np.mean([x[1] for x in ss]):.3f} |")
            for a_, b_ in (("adapt", "sup"), ("zl", "sup"), ("adapt", "zl")):
                if a_ in mean_scores and b_ in mean_scores:
                    ci = auc_ci_diff(yb, mean_scores[a_], mean_scores[b_], min(C.nboot, 500))
                    L.append(f"| Chapman | AUROC {a_} − {b_} (seed-averaged scores) | {auroc(yb, mean_scores[a_]) - auroc(yb, mean_scores[b_]):+.3f} {ci_s(ci)} | | |")
            # per-superclass presence
            L += ["", "Chapman, per diagnostic superclass present (AUROC of the class probability; rule = balanced accuracy of the multi-label findings):", "",
                  "| route | MI | STTC | CD | HYP |", "|---|---|---|---|---|"]
            Y = CM["super_y"][te]
            L.append("| rule v2 findings (bal-acc) | " + " | ".join(f"{bal_acc(Y[:, k].astype(int), CM['rule_super'][te][:, k].astype(int), 2):.3f}" for k in range(4)) + " |")
            for route in ("sup", "zl", "adapt", "local_zl"):
                P = C.ext("ecg", "chapman", route)
                if P:
                    L.append(f"| {route} | " + " | ".join(f(np.mean([auroc(Y[:, k], p[:, k + 1]) for p in P])) for k in range(4)) + " |")
        MM = C.npz("mimic_meta.npz")
        if MM is not None:
            te = MM["split"] == 1; ym = MM["y"][te].astype(int)
            L += ["", "**MIMIC-IV-ECG (USA), 5-class macro-F1 (report-derived single-superclass gold)**", "",
                  "| route | macro-F1 |", "|---|---|", f"| rule v2 (no refit) | {macro_f1(ym, MM['pseudo_v2'][te].astype(int)):.3f} |"]
            for route in ("sup", "zl", "adapt", "local_zl"):
                P = C.ext("ecg", "mimic", route)
                if P:
                    v = [macro_f1(ym, p.argmax(1)) for p in P]
                    L.append(f"| {route} | {f(np.mean(v), np.std(v))} |")
        L.append("")
    # ---- images
    for mod, task, targets, metric, ep_name, ep_pos in (("dr", "dr", ("messidor", "idrid"), "qwk", "referable DR", [2, 3, 4]),
                                                        ("skin", "skin", ("isic",), "macro_f1", "melanoma", [4])):
        if not glob.glob(os.path.join(C.r2, "ext", f"{mod}__*")):
            continue
        K = NUM_CLASSES[task]
        L += [f"**{mod.upper()} — {metric} and {ep_name} AUROC**", "",
              f"| site | route | {metric} | {ep_name} AUROC | Δ{metric} vs sup (95% CI) |", "|---|---|---|---|---|"]
        SM = C.npz(f"{task}_meta.npz"); ys = SM["y"][SM["split"] == 1].astype(int)
        for site, yy, tsrc in [("source (internal test)", ys, "source")] + \
                [(t, C.npz(f"{t}_meta.npz")["y"][C.npz(f"{t}_meta.npz")["split"] == 1].astype(int), t) for t in targets if C.npz(f"{t}_meta.npz") is not None]:
            sup = C.ext(mod, tsrc, "sup")
            for tname in ("qwen3vl", "medgemma"):
              tcsv = C.csv(f"{tsrc if tsrc != 'source' else task}_{tname}.csv")
              if tcsv is not None and tsrc != "source":
                TM = C.npz(f"{tsrc}_meta.npz"); te = TM["split"] == 1
                mp = dict(zip(tcsv[[c for c in ("id_code", "image_id", "id") if c in tcsv.columns][0]].astype(str), range(len(tcsv))))
                idx = [mp.get(str(i), -1) for i in TM["ids"][te]]
                tp = np.array([tcsv["pseudo"].iloc[i] if i >= 0 else -1 for i in idx]); unparsed = float(np.mean(tp < 0))
                tp = np.where(tp < 0, 0, tp)
                sc = None
                if "p2" in tcsv.columns:
                    sc = np.array([tcsv[[f"p{k}" for k in ep_pos]].iloc[i].sum() if i >= 0 else np.nan for i in idx])
                mval = {"qwk": qwk, "macro_f1": macro_f1}[metric](yy, tp, K)
                lab = {"qwen3vl": "Qwen3-VL", "medgemma": "MedGemma (specialist contrast)"}[tname]
                note = f" — NOT EVALUABLE ({unparsed:.0%} unparsed)" if unparsed > 0.2 else ""
                L.append(f"| {site} | teacher {lab} (no refit){note} | {mval:.3f} | {f(auroc(np.isin(yy, ep_pos), sc)) if sc is not None else 'n/a'} | |")
                J["external"][f"{mod}_{site}_teacher_{tname}"] = dict(metric=mval, unparsed=unparsed)
            for route in ("sup", "zl", "adapt", "local_zl"):
                P = C.ext(mod, tsrc, route)
                if not P:
                    continue
                v = [{"qwk": qwk, "macro_f1": macro_f1}[metric](yy, p.argmax(1), K) for p in P]
                au = [auroc(np.isin(yy, ep_pos), p[:, ep_pos].sum(1)) for p in P]
                ci = boot_ci_diff(yy, np.arange(len(yy)), [p.argmax(1) for p in P], [p.argmax(1) for p in sup], metric,
                                  nboot=C.nboot, k=K) if (route != "sup" and sup) else None
                J["external"][f"{mod}_{site}_{route}"] = dict(metric=float(np.mean(v)), sd=float(np.std(v)), auroc=float(np.nanmean(au)), ci_vs_sup=ci)
                L.append(f"| {site} | {route} | {f(np.mean(v), np.std(v))} | {f(np.nanmean(au))} | {ci_s(ci) if ci else ''} |")
        L.append("")


# ----------------------------------------------------------------- T4
def t4_rare(C, L, J):
    p = os.path.join(C.r2, "rare3.json")
    R = json.load(open(p)); J["rare3"] = R
    L += ["## T4. Rhythm codes (PTB-XL) and rare/rhythm codes at an external site (Chapman/Ningbo); balanced accuracy", "",
          "| site | code [features] | pos test | zero-label rule | rule→probe | few-shot k=10 | k=50 | rule − k10 (95% CI) | "
          "PTB-XL-supervised, transferred | all-gold supervised (local) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for site, codes in R.items():
        for c, r in codes.items():
            if "skipped" in r:
                L.append(f"| {site} | {c} | {r.get('n_pos_test')} | skipped ({r['skipped']}) | | | | | | |"); continue
            for fe in sorted({k.split("_", 1)[1] for k in r["fewshot"]}):
                k10 = r["fewshot"].get(f"k10_{fe}", {}); k50 = r["fewshot"].get(f"k50_{fe}", {})
                tr = r.get(f"ptbxl_supervised_transfer_{fe}", {}).get("bal_acc", np.nan)
                L.append(f"| {site} | {c} [{fe}] | {r['n_pos_test']} | {f(r['zero_label_rule']['bal_acc'])} | "
                         f"{f(r.get('zero_label_rule_distilled_probe', {}).get('bal_acc', np.nan))} | "
                         f"{f(*k10.get('bal_acc', [np.nan, np.nan]))} | {f(*k50.get('bal_acc', [np.nan, np.nan]))} | "
                         f"{ci_s(k10.get('rule_minus_this_bal_acc_ci95'))} | {f(tr)} | {f(r.get(f'supervised_all_{fe}', {}).get('bal_acc', np.nan))} |")
    L.append("")


# ----------------------------------------------------------------- T5
def t5_labelfree(C, L, J):
    """Label-free agreement between independent teachers vs the teacher's real (relative) accuracy."""
    from scipy.stats import spearmanr
    s2 = json.load(open(os.path.join(C.r2, "summary2.json")))
    ceil = {}
    for k, v in s2.get("students", {}).items():
        t, arm, reg, T, loss, N = k.split("|")
        if reg == "gold" and N == "N0":
            ceil[t] = max(ceil.get(t, 0), v["mean"])
    teachers = {}
    M = {t: C.npz(f"{t}_meta.npz") for t in ("dr", "skin", "ecg", "sleep")}
    for t in ("dr", "skin"):
        if M[t] is None:
            continue
        te = M[t]["split"] == 1; ids = M[t]["ids"][te]; teachers[t] = {"vlm72b": M[t]["pseudo_vlm72b"][te]}
        for n in ("qwen3vl", "medgemma"):
            d = C.csv(f"{t}_{n}.csv")
            if d is not None:
                idc = "id_code" if t == "dr" else "image_id"; mp = dict(zip(d[idc].astype(str), d["pseudo"]))
                teachers[t][n] = np.array([mp.get(str(i), -1) for i in ids])
    if M["ecg"] is not None:
        te = M["ecg"]["split"] == 1
        teachers["ecg"] = {"classical": M["ecg"]["pseudo_classical"][te]}
        E2 = C.npz("ecg2_meta.npz")
        if E2 is not None:
            teachers["ecg"]["v2"] = E2["pseudo_v2"][te]
        d = C.csv("ecg_qwen3vl.csv")
        if d is not None:
            mp = dict(zip(d["ecg_id"], d["pseudo"])); teachers["ecg"]["qwen3vl"] = np.array([mp.get(i, -1) for i in M["ecg"]["ecg_id"][te]])
    if M["sleep"] is not None:
        te = M["sleep"]["split"] == 1
        teachers["sleep"] = {"classical": M["sleep"]["pseudo_classical"][te], "proto": M["sleep"]["pseudo_proto"][te]}
        S2 = C.npz("sleep2_meta.npz")
        if S2 is not None:
            teachers["sleep"]["hmm"] = S2["pseudo_hmm_rule_a60"][te]
        S3 = C.npz("sleep3_meta.npz")
        if S3 is not None and len(S3["pseudo_mm_eogemg_hmm"]) == len(M["sleep"]["split"]):
            teachers["sleep"]["mm_eogemg_hmm"] = S3["pseudo_mm_eogemg_hmm"][te]
    pts = []
    L += ["## T5. Can we tell, without labels, whether the manual route will work? (inter-teacher agreement vs accuracy)", "",
          "| task | teacher | mean κ with the other teachers (label-free) | teacher primary metric | % of supervised ceiling |",
          "|---|---|---|---|---|"]
    for t, T in teachers.items():
        if len(T) < 2 or t not in ceil:
            continue
        y = M[t]["y"][M[t]["split"] == 1].astype(int); K = NUM_CLASSES[t]
        for n, p in T.items():
            p = np.where(np.asarray(p) < 0, 0, np.asarray(p)).astype(int)
            agree = np.mean([cohen_kappa(p, np.where(np.asarray(q) < 0, 0, np.asarray(q)).astype(int), K) for m, q in T.items() if m != n])
            acc = {"qwk": qwk, "macro_f1": macro_f1, "kappa": cohen_kappa}[PRIMARY[t]](y, p, K)
            pts.append((t, n, agree, acc, acc / ceil[t]))
            L.append(f"| {t} | {n} | {agree:.3f} | {acc:.3f} | {100 * acc / ceil[t]:.0f}% |")
    if len(pts) >= 5:
        a = np.array([p[2] for p in pts]); b = np.array([p[4] for p in pts])
        rho = spearmanr(a, b).correlation
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            i = rng.integers(0, len(a), len(a))
            if len(set(i)) > 2:
                bs.append(spearmanr(a[i], b[i]).correlation)
        L += ["", f"Spearman ρ(label-free agreement, % of ceiling) = {rho:.2f} [{np.nanpercentile(bs, 2.5):.2f}, "
                  f"{np.nanpercentile(bs, 97.5):.2f}] over {len(pts)} teacher points"]
        J["labelfree"] = dict(points=[list(map(lambda x: x if isinstance(x, str) else float(x), p)) for p in pts], spearman=float(rho))
    L.append("")


# ----------------------------------------------------------------- T6
def t6_fair(C, L, J):
    import ecg_v2 as E
    M, M2 = C.npz("ecg_meta.npz"), C.npz("ecg2_meta.npz")
    te = np.where(M["split"] == 1)[0]; y = M["y"][te].astype(int)
    sex, age = M2["sex"][te], M2["age"][te]
    groups = {"male": sex == 0, "female": sex == 1, "age < 60": age < 60, "age ≥ 60": age >= 60}
    V = M2["numeric_v2"][te]; sx = [None if not np.isfinite(s) else int(s) for s in sex]
    nosex = [k for _, ks in E.CRITERION_GROUPS for k in ks if k != "__sex__"]
    src = {"teacher v1": M["pseudo_classical"][te].astype(int), "teacher v2": M2["pseudo_v2"][te].astype(int),
           "teacher v2 without sex/age thresholds": np.array([E.rule_with_groups(E.from_vector(v), nosex, s, a) for v, s, a in zip(V, sx, age)])}
    rows = C.runs()
    for name, sel in (("cnn zl v2 (ce)", dict(task="ecg", arm="cnn", regime="zl", teacher="v2", loss="ce")),
                      ("po_ft zl v2 (ce)", dict(task="ecg", arm="po_ft", regime="zl", teacher="v2", loss="ce"))):
        R = [r for r in rows if all(r.get(k) == v for k, v in sel.items())]
        if R:
            src[name] = [C.pred(r["key"])[0] for r in R]
    r1 = os.path.join(os.environ.get("BENCH_RESULTS") or os.path.expanduser("~/handbook/runs/bench"), C.tag)
    for arm in ("cnn", "po_ft"):
        P = sorted(glob.glob(os.path.join(r1, "preds", f"ecg__{arm}__gold__-__N0__s*.npy")))
        if P:
            src[f"{arm} supervised (all gold)"] = [np.load(p).astype(int) for p in P]
    L += ["## T6. Subgroups (PTB-XL test, macro-F1)", "", "| model | " + " | ".join(groups) + " | |male − female| |",
          "|---|" + "---|" * (len(groups) + 1)]
    J["fairness"] = {}
    for name, p in src.items():
        P = p if isinstance(p, list) else [p]
        vals = {gname: float(np.mean([macro_f1(y[m], q[m]) for q in P])) for gname, m in groups.items() if m.sum() > 20}
        J["fairness"][name] = vals
        L.append(f"| {name} | " + " | ".join(f"{vals.get(gn, np.nan):.3f}" for gn in groups) +
                 f" | {abs(vals.get('male', np.nan) - vals.get('female', np.nan)):.3f} |")
    L.append("")


# ----------------------------------------------------------------- T7
def t7_ecgimg(C, L, J):
    M, M2 = C.npz("ecg_meta.npz"), C.npz("ecg2_meta.npz")
    te = M["split"] == 1; ids = M["ecg_id"][te]; y = M["y"][te].astype(int)
    L += ["## T7. Reading the ECG like a clinician (image) vs measuring the manual's criteria (PTB-XL test)", "",
          "| teacher | input | parsed | macro-F1 | abnormal sens | abnormal spec |", "|---|---|---|---|---|---|"]
    J["ecgimg"] = {}
    def row(name, inp, p):
        ok = p >= 0; pp = np.where(ok, p, 0); s, sp = bin_ss(y != 0, pp != 0)
        J["ecgimg"][name] = dict(parsed=float(ok.mean()), macro_f1=macro_f1(y, pp))
        L.append(f"| {name} | {inp} | {ok.mean():.3f} | {macro_f1(y, pp):.3f} | {s:.3f} | {sp:.3f} |")
    for n in ("qwen3vl", "medgemma"):
        d = C.csv(f"ecgimg_{n}.csv")
        if d is not None:
            mp = dict(zip(d["id"].astype(str), d["pseudo"])); row(f"{n} (VLM)", "12-lead ECG image", np.array([mp.get(str(i), -1) for i in ids]))
    d = C.csv("ecg_qwen3vl.csv")
    if d is not None:
        mp = dict(zip(d["ecg_id"], d["pseudo"])); row("qwen3vl (LLM)", "7 verbalized features (paper)", np.array([mp.get(i, -1) for i in ids]))
    row("rule v1", "7 measured features", M["pseudo_classical"][te].astype(int))
    row("rule v2", "complete measured manual criteria", M2["pseudo_v2"][te].astype(int))
    L.append("")


# ----------------------------------------------------------------- T8
def t8_skin(C, L, J):
    p = os.path.join(C.r2, "vlm2", "skin_parser_audit.json")
    A = json.load(open(p)); J["skin_audit"] = A
    L += ["## T8. Dermoscopy new teachers re-run with the strict parser; audit of the paper's substring parser", "",
          "| teacher | n | unparsed (strict) | unparsed (paper parser) | agreement paper vs strict | macro-F1 strict | macro-F1 paper |",
          "|---|---|---|---|---|---|---|"]
    for n, a in A.items():
        if isinstance(a, dict) and "n" in a:
            L.append(f"| {n} | {a['n']} | {a['unparsed_strict']:.3f} | {a['unparsed_paper']:.3f} | {a['agree']:.3f} | "
                     f"{a['f1_strict']:.3f} | {a['f1_paper']:.3f} |")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full"); ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    C = Ctx(a.tag, a.nboot)
    L, J = [f"# bench3 summary (tag `{a.tag}`)", "", f"cache status: `{json.dumps(C.st)}`", ""], {}
    for name, fn in (("T1", t1_dose), ("T2", t2_sleep), ("T3", t3_external), ("T4", t4_rare), ("T5", t5_labelfree),
                     ("T6", t6_fair), ("T7", t7_ecgimg), ("T8", t8_skin)):
        try:
            fn(C, L, J)
        except Exception as e:
            L += [f"## {name}: not available ({type(e).__name__}: {e})", ""]
            traceback.print_exc()
    os.makedirs(C.r2, exist_ok=True)
    open(os.path.join(C.r2, "SUMMARY3.md"), "w").write("\n".join(L))
    write_json(os.path.join(C.r2, "summary3.json"), J)
    print("\n".join(L))


if __name__ == "__main__":
    main()
