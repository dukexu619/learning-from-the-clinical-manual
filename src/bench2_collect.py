"""bench2_collect.py - aggregate bench2 into SUMMARY2.md / summary2.json (docs/bench2_plan.md).

Reads bench2 runs (+ bench1 runs for the classical-teacher / CE signal baselines), the caches (gold labels, splits,
groups, teacher pseudo-labels), the vlm2 teacher CSVs and rare.json. Produces:
  T1 teachers on test            T2 students (mean +/- sd over seeds)     T3 pre-specified contrasts with grouped
  bootstrap 95% CIs (H5-H8)      T4 sleep student + AASM-HMM smoothing    T5 clinical endpoints (H12)
  T6 rare conditions (H11)       T7 hypothesis scoreboard (mechanical; the paper text is written by hand)
"""
from __future__ import annotations
import os, glob, json, argparse
import numpy as np
from bench_common import (bench_dir, results_dir, NUM_CLASSES, PRIMARY, all_metrics, boot_ci_diff, bal_acc,
                          macro_f1, cohen_kappa, qwk, write_json)

FN = {"macro_f1": macro_f1, "kappa": cohen_kappa, "qwk": qwk}
TASKS = ["dr", "skin", "ecg", "sleep"]


def results2_dir():
    return os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2")


def fmt(m, s=None):
    return "n/a" if m is None or not np.isfinite(m) else (f"{m:.3f}" if s is None else f"{m:.3f} ± {s:.3f}")


class Ctx:
    def __init__(self, tag, nboot):
        self.tag, self.nboot = tag, nboot
        self.d = os.path.join(bench_dir(), tag)
        self.r2 = os.path.join(results2_dir(), tag); self.r1 = os.path.join(results_dir(), tag)
        st = {}
        for f in ("status.json", "status2.json"):
            p = os.path.join(self.d, f)
            if os.path.exists(p):
                st.update(json.load(open(p)))
        self.status = st
        self.meta, self.rows = {}, []
        for t in TASKS:
            p = os.path.join(self.d, f"{t}_meta.npz")
            if st.get(t) == "ok" and os.path.exists(p):
                M = dict(np.load(p, allow_pickle=True))
                g = M.get("groups", M.get("patient", M.get("subj")))
                te = M["split"] == 1
                self.meta[t] = dict(y=M["y"][te].astype(int), g=np.asarray(g)[te], te=te, M=M)
        for base, src in ((self.r2, "bench2"), (self.r1, "bench1")):
            for f in glob.glob(os.path.join(base, "runs", "*.jsonl")):
                for l in open(f):
                    if not l.strip():
                        continue
                    r = json.loads(l)
                    if "skipped" in r:
                        continue
                    if src == "bench1":                      # bench1: classical/proto teachers, CE, cnn/po_ft/po_probe
                        r.setdefault("loss", "ce")
                    r["src"] = src
                    self.rows.append(r)

    # --- predictions -------------------------------------------------------------------------------------
    def pred_file(self, r):
        base = self.r2 if r["src"] == "bench2" else self.r1
        return os.path.join(base, "preds", r["key"].replace("|", "__") + ".npy")

    def preds(self, r):
        a = np.load(self.pred_file(r))
        return (a.astype(np.float32).argmax(1) if a.ndim == 2 else a.astype(int)), (a.astype(np.float32) if a.ndim == 2 else None)

    def select(self, **kw):
        out = [r for r in self.rows if all(r.get(k) == v for k, v in kw.items())]
        seen, uniq = set(), []
        for r in sorted(out, key=lambda r: r["src"] != "bench2"):        # prefer bench2 if duplicated
            if r["key"] not in seen:
                seen.add(r["key"]); uniq.append(r)
        return sorted(uniq, key=lambda r: r["seed"])

    def teacher(self, task, name):
        """Teacher predictions on the test items (-1 abstentions mapped to class 0 = counted as a guess)."""
        if task not in self.meta:
            return None
        M, te = self.meta[task]["M"], self.meta[task]["te"]
        if task in ("dr", "skin"):
            if name == "vlm72b":
                p = M["pseudo_vlm72b"]
            else:
                import pandas as pd
                f = os.path.join(self.r2, "vlm2", f"{task}_{name}.csv")
                if not os.path.exists(f):
                    return None
                d = pd.read_csv(f); idc = "id_code" if task == "dr" else "image_id"
                m = dict(zip(d[idc].astype(str), d["pseudo"].astype(int)))
                p = np.array([m.get(str(i), -1) for i in M["ids"]])
        elif task == "ecg":
            if name == "classical":
                p = M["pseudo_classical"]
            elif name == "v2":
                f = os.path.join(self.d, "ecg2_meta.npz")
                if not os.path.exists(f):
                    return None
                p = np.load(f)["pseudo_v2"]
            else:
                import pandas as pd
                f = os.path.join(self.r2, "vlm2", f"ecg_{name}.csv")
                if not os.path.exists(f):
                    return None
                d = pd.read_csv(f); m = dict(zip(d["ecg_id"], d["pseudo"].astype(int)))
                p = np.array([m.get(i, -1) for i in M["ecg_id"]])
        else:
            if name in ("classical", "proto"):
                p = M[f"pseudo_{name}"]
            else:
                f = os.path.join(self.d, "sleep2_meta.npz")
                if not os.path.exists(f):
                    return None
                S = np.load(f); key = {"hmm": "pseudo_hmm_rule_a60"}.get(name, f"pseudo_{name}")
                if key not in S:
                    return None
                p = S[key]
        p = np.asarray(p, int)[te]
        return np.where(p < 0, 0, p)

    def teacher_soft(self, task, name):
        if task != "dr" or name in ("vlm72b",):
            return None
        import pandas as pd
        f = os.path.join(self.r2, "vlm2", f"dr_{name}.csv")
        if not os.path.exists(f):
            return None
        d = pd.read_csv(f); m = {str(i): r for i, r in zip(d["id_code"], d[[f"p{k}" for k in range(5)]].to_numpy())}
        M = self.meta["dr"]["M"]
        return np.array([m.get(str(i), np.full(5, np.nan)) for i in M["ids"][self.meta["dr"]["te"]]], float)

    def ci(self, task, A, B, metric=None):
        """Grouped bootstrap CI of mean(metric(A_s)) - mean(metric(B_s)); A/B = lists of prediction vectors."""
        if not A or not B or not self.nboot:
            return None
        m = metric or PRIMARY[task]
        return boot_ci_diff(self.meta[task]["y"], self.meta[task]["g"], A, B, m, nboot=self.nboot, k=NUM_CLASSES[task])

    def score(self, task, p, metric=None):
        return FN[metric or PRIMARY[task]](self.meta[task]["y"], p, NUM_CLASSES[task])


# ----------------------------------------------------------------- endpoints
def bin_metrics(y, p, s=None):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fn, fp, tn = (y & p).sum(), (y & ~p).sum(), (~y & p).sum(), (~y & ~p).sum()
    r = dict(sens=float(tp / max(1, tp + fn)), spec=float(tn / max(1, tn + fp)))
    if s is not None and np.isfinite(s).all() and 0 < y.sum() < len(y):
        from sklearn.metrics import roc_auc_score
        r["auroc"] = float(roc_auc_score(y, s))
    return r


ENDPOINTS = {  # name -> (positive class set, description)
    "dr": [("referable DR (grade >= 2)", [2, 3, 4])],
    "skin": [("melanoma vs rest", [4]), ("malignant (mel, bcc, akiec) vs benign", [0, 1, 4])],
    "ecg": [("abnormal vs normal ECG", [1, 2, 3, 4])],
}


def endpoint_row(y, pred, proba, pos):
    yb, pb = np.isin(y, pos), np.isin(pred, pos)
    s = proba[:, pos].sum(1) if proba is not None else None
    return bin_metrics(yb, pb, s)


def sleep_endpoints(y, p, g):
    """Per-night total sleep time, N3 time (minutes) and sleep efficiency: MAE and bias vs the gold hypnogram."""
    out = {"tst_min": [], "n3_min": [], "se_pct": []}
    for s in np.unique(g):
        i = g == s; n = i.sum()
        for k, f in (("tst_min", lambda a: 0.5 * (a != 0).sum()), ("n3_min", lambda a: 0.5 * (a == 3).sum()),
                     ("se_pct", lambda a: 100.0 * (a != 0).sum() / max(1, n))):
            out[k].append(f(p[i]) - f(y[i]))
    return {k: dict(mae=float(np.mean(np.abs(v))), bias=float(np.mean(v))) for k, v in out.items()}


def agg(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (np.nan, np.nan)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full"); ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    C = Ctx(a.tag, a.nboot)
    L, J = [f"# bench2 summary (tag `{a.tag}`)", "", f"cache status: `{json.dumps(C.status)}`", ""], {}

    # T1 teachers ------------------------------------------------------------------------------------------
    L += ["## T1. Teachers on the test split (no labels used to build any of them)", "",
          "| task | teacher | primary | macro-F1 | kappa | QWK |", "|---|---|---|---|---|---|"]
    tnames = {"dr": ["vlm72b", "qwen3vl", "medgemma"], "skin": ["vlm72b", "qwen3vl", "medgemma"],
              "ecg": ["classical", "v2", "qwen3vl"],
              "sleep": ["classical", "hmm", "hmm_rule_a50", "hmm_rule_a70", "proto", "hmm_proto_a60", "hmm_proto_soft"]}
    J["teachers"] = {}
    for t in TASKS:
        if t not in C.meta:
            continue
        for n in tnames[t]:
            p = C.teacher(t, n)
            if p is None:
                continue
            m = all_metrics(C.meta[t]["y"], p, NUM_CLASSES[t]); J["teachers"][f"{t}/{n}"] = m
            L.append(f"| {t} | {n}{' (specialist contrast)' if n == 'medgemma' else ''} | {fmt(m[PRIMARY[t]])} | "
                     f"{fmt(m['macro_f1'])} | {fmt(m['kappa'])} | {fmt(m['qwk'])} |")
    L.append("")

    # T2 students --------------------------------------------------------------------------------------------
    L += ["## T2. Students (primary metric, mean ± sd over seeds)", "",
          "| task | arm | regime | teacher | loss | N | n seeds | primary | vs own teacher (Δ, 95% CI) |",
          "|---|---|---|---|---|---|---|---|---|"]
    J["students"] = {}
    cfgs = sorted({(r["task"], r["arm"], r["regime"], r["teacher"], r.get("loss", "ce"), r["N"]) for r in C.rows
                   if r["task"] in C.meta})
    for (t, arm, reg, T, loss, N) in cfgs:
        R = C.select(task=t, arm=arm, regime=reg, teacher=T, loss=loss, N=N)
        if not R:
            continue
        P = [C.preds(r)[0] for r in R]
        m, s = agg([C.score(t, p) for p in P])
        d = ""
        if reg == "zl":
            tp = C.teacher(t, T)
            if tp is not None:
                ci = C.ci(t, P, [tp]); dm = m - C.score(t, tp)
                d = f"{dm:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else f"{dm:+.3f}"
        J["students"][f"{t}|{arm}|{reg}|{T}|{loss}|N{N}"] = dict(mean=m, sd=s, n=len(R))
        L.append(f"| {t} | {arm} | {reg} | {T} | {loss} | {N} | {len(R)} | {fmt(m, s)} | {d} |")
    L.append("")

    def zl(t, arm, T, loss):
        return [C.preds(r)[0] for r in C.select(task=t, arm=arm, regime="zl", teacher=T, loss=loss)]

    # T3 contrasts ----------------------------------------------------------------------------------------
    L += ["## T3. Pre-specified contrasts (grouped bootstrap 95% CI; image tasks: images / lesions, ECG: patients, "
          "sleep: subjects)", "", "| hypothesis | task | contrast | Δ primary | 95% CI |", "|---|---|---|---|---|"]
    J["contrasts"] = []

    def contrast(h, t, name, A, B):
        if t not in C.meta or not A or not B:
            return
        dm = np.mean([C.score(t, p) for p in A]) - np.mean([C.score(t, p) for p in B])
        ci = C.ci(t, A, B)
        J["contrasts"].append(dict(h=h, task=t, contrast=name, delta=float(dm), ci=ci))
        L.append(f"| {h} | {t} | {name} | {dm:+.3f} | " + (f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "n/a") + " |")

    for t in ("dr", "skin"):
        contrast("H5", t, "r18_512_ce − r18_224_ce (resolution)", zl(t, "r18_512", "vlm72b", "ce"), zl(t, "r18_224", "vlm72b", "ce"))
        contrast("H5b", t, "cnx_512_ce − r18_512_ce (backbone)", zl(t, "cnx_512", "vlm72b", "ce"), zl(t, "r18_512", "vlm72b", "ce"))
        contrast("H6 (primary)", t, "cnx_512_gce − cnx_512_ce", zl(t, "cnx_512", "vlm72b", "gce"), zl(t, "cnx_512", "vlm72b", "ce"))
        for T in ("vlm72b", "qwen3vl"):
            tp = C.teacher(t, T)
            if tp is not None:
                contrast("H8", t, f"cnx_512_gce student − {T} teacher", zl(t, "cnx_512", T, "gce"), [tp])
    for t, Tn, Tnew in (("ecg", "classical", "v2"), ("sleep", "classical", "hmm")):
        a0, a1 = C.teacher(t, Tn), C.teacher(t, Tnew)
        if a0 is not None and a1 is not None:
            contrast("H7", t, f"teacher {Tnew} − teacher {Tn}", [a1], [a0])
        for arm in ("cnn", "po_ft"):
            for T in (Tn, Tnew):
                contrast("H6", t, f"{arm} {T}: gce − ce", zl(t, arm, T, "gce"), zl(t, arm, T, "ce"))
                tp = C.teacher(t, T)
                if tp is not None:
                    contrast("H8", t, f"{arm} {T} gce student − {T} teacher", zl(t, arm, T, "gce"), [tp])
    L.append("")

    # T4 sleep + HMM smoothing of student probabilities --------------------------------------------------------
    if "sleep" in C.meta:
        from sleep_hmm import smooth_soft
        L += ["## T4. Sleep: student per-epoch probabilities + AASM-transition Viterbi (no labels)", "",
              "| config | κ raw | κ + HMM | Δ (95% CI) |", "|---|---|---|---|"]
        J["sleep_hmm_students"] = {}
        g = C.meta["sleep"]["g"]
        for (t, arm, reg, T, loss, N) in cfgs:
            if t != "sleep" or not (reg == "zl" or (reg == "gold" and N == 0)):
                continue
            R = C.select(task=t, arm=arm, regime=reg, teacher=T, loss=loss, N=N)
            raw, sm = [], []
            for r in R:
                p, pr = C.preds(r)
                if pr is None:
                    continue
                raw.append(p); sm.append(smooth_soft(pr, g).astype(int))
            if not raw:
                continue
            k0, k1 = np.mean([C.score("sleep", p) for p in raw]), np.mean([C.score("sleep", p) for p in sm])
            ci = C.ci("sleep", sm, raw)
            J["sleep_hmm_students"][f"{arm}|{reg}|{T}|{loss}"] = dict(raw=k0, hmm=k1, ci=ci)
            L.append(f"| {arm} {reg} {T} {loss} | {k0:.3f} | {k1:.3f} | {k1 - k0:+.3f} " +
                     (f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "") + " |")
        L.append("")

    # T5 clinical endpoints ------------------------------------------------------------------------------------
    L += ["## T5. Clinical endpoints (descriptive, H12)", ""]
    J["endpoints"] = {}
    for t, eps in ENDPOINTS.items():
        if t not in C.meta:
            continue
        y = C.meta[t]["y"]
        for name, pos in eps:
            L += [f"**{t}: {name}** (positives in test: {int(np.isin(y, pos).sum())})", "",
                  "| source | sensitivity | specificity | AUROC |", "|---|---|---|---|"]
            for T in tnames[t]:
                p = C.teacher(t, T)
                if p is None:
                    continue
                r = endpoint_row(y, p, C.teacher_soft(t, T), pos); J["endpoints"][f"{t}|{name}|teacher {T}"] = r
                L.append(f"| teacher {T} | {fmt(r['sens'])} | {fmt(r['spec'])} | {fmt(r.get('auroc', np.nan))} |")
            for (tt, arm, reg, T, loss, N) in cfgs:
                if tt != t or not (reg == "zl" or (reg == "gold" and N == 0)):
                    continue
                rs = []
                for r0 in C.select(task=t, arm=arm, regime=reg, teacher=T, loss=loss, N=N):
                    p, pr = C.preds(r0)
                    rs.append(endpoint_row(y, p, pr, pos))
                if not rs:
                    continue
                mm = {k: agg([x.get(k, np.nan) for x in rs]) for k in ("sens", "spec", "auroc")}
                J["endpoints"][f"{t}|{name}|{arm} {reg} {T} {loss} N{N}"] = mm
                L.append(f"| {arm} {reg} {T} {loss}{' all-gold' if reg == 'gold' else ''} | {fmt(*mm['sens'])} | "
                         f"{fmt(*mm['spec'])} | {fmt(*mm['auroc'])} |")
            L.append("")
    if "sleep" in C.meta:
        y, g = C.meta["sleep"]["y"], C.meta["sleep"]["g"]
        L += ["**sleep: per-night total sleep time, N3 time (min) and sleep efficiency (%) — MAE (bias)**", "",
              "| source | TST | N3 | SE |", "|---|---|---|---|"]
        def srow(name, plist):
            es = [sleep_endpoints(y, p, g) for p in plist]
            m = {k: (np.mean([e[k]["mae"] for e in es]), np.mean([e[k]["bias"] for e in es])) for k in es[0]}
            J["endpoints"][f"sleep|{name}"] = m
            L.append(f"| {name} | " + " | ".join(f"{m[k][0]:.1f} ({m[k][1]:+.1f})" for k in ("tst_min", "n3_min", "se_pct")) + " |")
        for T in ("classical", "hmm"):
            p = C.teacher("sleep", T)
            if p is not None:
                srow(f"teacher {T}", [p])
        for (tt, arm, reg, T, loss, N) in cfgs:
            if tt == "sleep" and (reg == "zl" or (reg == "gold" and N == 0)):
                P = [C.preds(r)[0] for r in C.select(task="sleep", arm=arm, regime=reg, teacher=T, loss=loss, N=N)]
                if P:
                    srow(f"{arm} {reg} {T} {loss}", P)
        L.append("")

    # T6 rare ----------------------------------------------------------------------------------------------------
    rp = os.path.join(C.r2, "rare.json")
    if os.path.exists(rp):
        R = json.load(open(rp)); J["rare"] = R
        L += ["## T6. Rare conditions (balanced accuracy on test; few-shot = mean ± sd over 10 draws)", "",
              "| task | code | pos test | zero-label rule | rule→PhysioOmni probe | few-shot k=5 | k=10 | k=20 | k=50 | "
              "rule − k10 (95% CI) | all-gold supervised |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t, codes in R.items():
            for c, r in codes.items():
                if "skipped" in r:
                    L.append(f"| {t} | {c} | {r.get('n_pos_test')} | skipped ({r['skipped']}) |||||||| "); continue
                feats = sorted({k.split("_", 1)[1] for k in r["fewshot"]})
                for fe in feats:
                    fs = [r["fewshot"].get(f"k{k}_{fe}", {}).get("bal_acc", [np.nan, np.nan]) for k in (5, 10, 20, 50)]
                    ci = r["fewshot"].get(f"k10_{fe}", {}).get("rule_minus_this_bal_acc_ci95")
                    sup = r.get(f"supervised_all_{fe}", {}).get("bal_acc", np.nan)
                    dist = r.get("zero_label_rule_distilled_probe", {}).get("bal_acc", np.nan)
                    L.append(f"| {t} | {c} [{fe}] | {r['n_pos_test']} | {fmt(r['zero_label_rule']['bal_acc'])} | {fmt(dist)} | "
                             + " | ".join(fmt(*x) for x in fs) + " | " + (f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "n/a")
                             + f" | {fmt(sup)} |")
        if "skin" in C.meta:                                            # zero-label image STUDENT, one-vs-rest
            y = C.meta["skin"]["y"]
            for c, nm in ((3, "df"), (6, "vasc")):
                for loss in ("ce", "gce"):
                    P = zl("skin", "cnx_512", "vlm72b", loss)
                    if P:
                        m, s = agg([bal_acc((y == c).astype(int), (p == c).astype(int), 2) for p in P])
                        L.append(f"| skin | {nm} [zero-label cnx_512 {loss} student] | {int((y == c).sum())} | {fmt(m, s)} |||||||| ")
        L.append("")

    # T7 scoreboard ----------------------------------------------------------------------------------------------
    L += ["## T7. Hypothesis scoreboard (mechanical: 'supported' = CI excludes 0 in the predicted direction)", ""]
    for c in J.get("contrasts", []):
        ci = c["ci"]
        v = "n/a" if not ci else ("supported" if ci[0] > 0 else ("contradicted" if ci[1] < 0 else "inconclusive"))
        if c["h"] == "H8" and ci:
            v = "student ≥ teacher (CI > 0)" if ci[0] > 0 else ("student < teacher" if ci[1] < 0 else "tie")
        L.append(f"- {c['h']} · {c['task']} · {c['contrast']}: Δ {c['delta']:+.3f} → **{v}**")
    tq = {t: J["teachers"].get(f"{t}/qwen3vl", {}).get(PRIMARY[t]) for t in ("dr", "skin")}
    t72 = {t: J["teachers"].get(f"{t}/vlm72b", {}).get(PRIMARY[t]) for t in ("dr", "skin")}
    if all(v is not None for v in list(tq.values()) + list(t72.values())):
        L.append(f"- H9: Qwen3-VL-32B vs Qwen2.5-VL-72B — DR {tq['dr']:.3f} vs {t72['dr']:.3f}, skin {tq['skin']:.3f} vs "
                 f"{t72['skin']:.3f}; skin < 0.5: {tq['skin'] < 0.5}")
    mg = J["teachers"].get("dr/medgemma", {}).get("qwk")
    if mg is not None:
        L.append(f"- H10: MedGemma-27B DR QWK {mg:.3f} (specialist contrast) vs best general "
                 f"{max(v for v in (tq['dr'], t72['dr']) if v is not None):.3f}")
    L.append("")
    os.makedirs(C.r2, exist_ok=True)
    open(os.path.join(C.r2, "SUMMARY2.md"), "w").write("\n".join(L))
    write_json(os.path.join(C.r2, "summary2.json"), J)
    print("\n".join(L))


if __name__ == "__main__":
    main()
