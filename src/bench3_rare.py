"""bench3_rare.py - E5 (+ E1 for codes): rhythm codes on PTB-XL and rare/rhythm codes at an external site.

  PTB-XL rhythm (AFIB, SBRAD, STACH, PVC): zero-label rule vs few-shot supervised (bench2_rare.probe, same protocol)
  Chapman/Ningbo (China), codes 1AVB, RBBB, LVH, WPW, AFIB, SBRAD, STACH, PVC:
    rule_direct      the manual rule run at the new site (no refit, no labels)
    ptbxl_sup        logistic regression trained on ALL PTB-XL gold labels, transferred unchanged
                     (manual features + rhythm features, and PhysioOmni features; standardized with PTB-XL stats)
    local few-shot   k gold positives from the Chapman pool (+ rule distilled into a PhysioOmni probe) via probe()
CPU only. Output: $BENCH_RESULTS2/<tag>/rare3.json
"""
from __future__ import annotations
import os, json, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
from bench_common import bench_dir, write_json
from bench2_rare import probe, prep_X, lr_fit_predict, binm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full"); ap.add_argument("--nboot", type=int, default=1000)
    a = ap.parse_args()
    d = os.path.join(bench_dir(), a.tag)
    out = os.path.join(os.environ.get("BENCH_RESULTS2") or os.path.expanduser("~/handbook/runs/bench2"), a.tag)
    st = {}
    for f in ("status.json", "status2.json", "status3.json"):
        if os.path.exists(os.path.join(d, f)):
            st.update(json.load(open(os.path.join(d, f))))
    res = {"ptbxl_rhythm": {}, "chapman": {}}
    if not all(st.get(k) == "ok" for k in ("ecg", "ecg2", "ecg3")):
        write_json(os.path.join(out, "rare3.json"), res); print("[rare3] PTB-XL caches missing"); return
    M = dict(np.load(os.path.join(d, "ecg_meta.npz"), allow_pickle=True))
    M2 = dict(np.load(os.path.join(d, "ecg2_meta.npz"), allow_pickle=True))
    M3 = dict(np.load(os.path.join(d, "ecg3_meta.npz"), allow_pickle=True))
    pool, test = np.where(M["split"] == 0)[0], np.where(M["split"] == 1)[0]
    NUM = np.c_[M2["numeric_v2"], M3["rhythm"]]
    Xn = prep_X(NUM, pool); POf = np.load(os.path.join(d, "ecg_feat_po.npy")); Xp = prep_X(POf, pool)
    for j, c in enumerate(M3["rhythm_codes"]):
        res["ptbxl_rhythm"][str(c)] = probe(f"ptbxl {c}", M3["rhythm_y"][:, j], M3["rhythm_rule"][:, j],
                                             {"manual_features": Xn, "physioomni": Xp}, pool, test, M["patient"], a.nboot,
                                             distill_feat=Xp)
    if st.get("chapman") != "ok":
        write_json(os.path.join(out, "rare3.json"), res); print("[rare3] Chapman missing -> PTB-XL part only"); return
    from bench3_prep import EXT_CODES
    C = dict(np.load(os.path.join(d, "chapman_meta.npz"), allow_pickle=True))
    cp, ct = np.where(C["split"] == 0)[0], np.where(C["split"] == 1)[0]
    CN = np.c_[C["numeric_v2"], C["rhythm"]]; CP = np.load(os.path.join(d, "chapman_feat_po.npy"))

    def std_with(Fs, Ft, pool_idx):                                       # PTB-XL statistics only (zero target labels)
        Fs = np.asarray(Fs, np.float64); Ft = np.asarray(Ft, np.float64)
        med = np.nanmedian(Fs[pool_idx], 0); med = np.where(np.isfinite(med), med, 0.0)
        fill = lambda F: np.where(np.isfinite(F), F, med)
        S, T = fill(Fs), fill(Ft); mu, sd = S[pool_idx].mean(0), S[pool_idx].std(0) + 1e-6
        return (S - mu) / sd, (T - mu) / sd

    Sn, Tn = std_with(NUM, CN, pool); Sp, Tp = std_with(POf, CP, pool)
    rule_names = [str(x) for x in C["rule_names"]]
    rare2 = [str(x) for x in M2["rare_codes"]]; rh = [str(x) for x in M3["rhythm_codes"]]
    for j, name in enumerate(C["code_names"]):
        name = str(name); _, ptb_code, rule_name = EXT_CODES[name]
        yC = C["code_y"][:, j]; ruleC = C["rule"][:, rule_names.index(rule_name)]
        R = probe(f"chapman {name}", yC, ruleC, {"manual_features": prep_X(CN, cp), "physioomni": prep_X(CP, cp)},
                  cp, ct, C["groups"], a.nboot, distill_feat=prep_X(CP, cp))
        if ptb_code in rare2:
            yP = M2["rare_y"][:, rare2.index(ptb_code)]
        elif ptb_code in rh:
            yP = M3["rhythm_y"][:, rh.index(ptb_code)]
        else:
            yP = None
        if yP is not None and yP[pool].sum() >= 5:
            for fname, (Ss, Tt) in (("manual_features", (Sn, Tn)), ("physioomni", (Sp, Tp))):
                p, s = lr_fit_predict(Ss[pool], yP[pool], Tt[ct])
                R[f"ptbxl_supervised_transfer_{fname}"] = binm(yC[ct], p, s)
        res["chapman"][name] = R
    write_json(os.path.join(out, "rare3.json"), res)
    print("[rare3] ->", os.path.join(out, "rare3.json"))


if __name__ == "__main__":
    main()
