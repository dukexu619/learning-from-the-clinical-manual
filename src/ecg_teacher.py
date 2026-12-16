"""
ecg_teacher.py - signal arm #2 (cardiac). An LLM reads an ECG-interpretation manual + verbalized 12-lead
features and assigns one of 5 diagnostic superclasses (PTB-XL: NORM/MI/STTC/CD/HYP). Same feature ->
verbalize -> LLM path as sleep/HAR (no native signal model in the teacher pipeline). No human labels; the
cardiologist superclass only scores TEST. Output runs/ecg/<llm>_pseudo.csv (ecg_id, pseudo, real, fold).

Needs wfdb + neurokit2. --max_recs for smoke tests; --samples>1 = self-consistency. Snellius GPU.
"""
from __future__ import annotations
import os, re, argparse
import numpy as np
from ecg_ptbxl import SUPER, load_meta, read_waveform, verbalize_ecg

_SIDX = {s: i for i, s in enumerate(SUPER)}
MANUAL = (
    "NORM = normal ECG: sinus rhythm, normal rate and intervals, no ST-T abnormality, no hypertrophy. "
    "MI = myocardial infarction: ST elevation, or ST depression / T-wave inversion in a coronary "
    "territory (anterior V2-V4, inferior II/III/aVF, lateral I/V5-V6), and/or pathological Q waves. "
    "STTC = ST/T change: ST-segment depression or T-wave abnormality (ischemic or nonspecific) that does "
    "not meet infarction criteria. "
    "CD = conduction disturbance: prolonged PR (AV block) or wide QRS (bundle-branch block / "
    "intraventricular conduction delay). "
    "HYP = hypertrophy: left-ventricular hypertrophy (high QRS voltage) or atrial enlargement."
)
PROMPT = ("You are a cardiologist assigning the single best diagnostic superclass to a 12-lead ECG using "
          "the manual below.\n" + MANUAL +
          "\nMany screening ECGs are normal (NORM); do not over-call pathology. ECG findings:\n{ev}\n"
          "Reply with ONLY: CLASS: <one of NORM|MI|STTC|CD|HYP>")
PROMPT_NOMANUAL = ("Assign a diagnostic superclass to this 12-lead ECG.\nECG findings:\n{ev}\n"
                   "Reply with ONLY: CLASS: <one of NORM|MI|STTC|CD|HYP>")


def parse_cls(text):
    m = re.search(r"CLASS:\s*([A-Za-z]+)", text.upper())
    cand = (m.group(1) if m else text).upper()
    for s in SUPER:
        if s in cand:
            return _SIDX[s]
    return -1


def _vote(cls):
    c = [x for x in cls if x >= 0]
    return int(np.bincount(c, minlength=5).argmax()) if c else -1


def _vote_dist(cls):
    """Per-class vote fractions over the SC samples -> soft scores for prior-correction (M1)."""
    c = [x for x in cls if x >= 0]
    if not c:
        return np.full(5, 0.2)
    v = np.bincount(c, minlength=5).astype(float)
    return v / v.sum()


class LLM:
    def __init__(self, model, dry=False, samples=1, temp=0.0):
        self.dry, self.samples = dry, samples
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM as V, SamplingParams
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        quant = "awq" if "awq" in model.lower() else None
        self.llm = V(model=model, dtype="bfloat16", gpu_memory_utilization=0.92,
                     max_model_len=2048, quantization=quant, enforce_eager=True)
        self.sp = SamplingParams(n=samples, max_tokens=12, temperature=temp)

    def ask(self, prompts):
        if self.dry:
            return [["CLASS: NORM"]] * len(prompts)
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                 tokenize=False, add_generation_prompt=True) for p in prompts]
        return [[s.text for s in o.outputs] for o in self.llm.generate(texts, self.sp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch-shared/%s/ptbxl" % os.environ.get("USER", ""))
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--folds", default="1,2,3,4,5,6,7,8,9", help="which folds to pseudo-label (pool); test=fold 10")
    ap.add_argument("--max_recs", type=int, default=0, help="0 = all selected; else smoke subset")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", default="runs/ecg/llm72b_pseudo.csv")
    ap.add_argument("--cache_feats", default="runs/ecg/feats.csv", help="verbalized features cache")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_manual", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--save_scores", default="", help="path to save N x 5 SC vote-fraction scores (.npz) for M1; needs --samples>1")
    args = ap.parse_args()
    import pandas as pd

    meta = load_meta(args.root)
    folds = set(int(x) for x in args.folds.split(","))
    meta = meta[meta["strat_fold"].isin(folds)].reset_index(drop=True)
    if args.max_recs:
        meta = meta.iloc[:args.max_recs].reset_index(drop=True)
    print(f"[ecg] {len(meta)} records (folds {sorted(folds)}), model={args.model}, dry={args.dry_run}", flush=True)

    # 1) verbalize features (cacheable; the slow part is neurokit2, not the LLM)
    if os.path.exists(args.cache_feats):
        fc = pd.read_csv(args.cache_feats); ev_by_id = dict(zip(fc.ecg_id, fc.ev))
    else:
        ev_by_id = {}
    evs = []
    for i, r in enumerate(meta.itertuples(index=False)):
        if r.ecg_id in ev_by_id:
            evs.append(ev_by_id[r.ecg_id]); continue
        if args.dry_run:
            evs.append("heart rate 70 bpm (normal); all intervals normal."); continue
        try:
            sig = read_waveform(args.root, r.filename_lr)
            evs.append(verbalize_ecg(sig))
        except Exception as e:
            evs.append("unavailable")
        if i % 500 == 0:
            print(f"  verbalized {i}/{len(meta)}", flush=True)
    os.makedirs(os.path.dirname(args.cache_feats) or ".", exist_ok=True)
    pd.DataFrame({"ecg_id": meta.ecg_id, "ev": evs}).to_csv(args.cache_feats, index=False)

    # 2) LLM teacher over the verbalized features
    PR = PROMPT_NOMANUAL if args.no_manual else PROMPT
    mode = (f"SC@{args.samples}" if args.samples > 1 else "base")
    if args.save_scores and args.samples <= 1:
        print("[warn] --save_scores needs --samples>1 (SC vote fractions).", flush=True)
    llm = LLM(args.model, args.dry_run, samples=args.samples, temp=args.temp)
    preds = []
    scores = [] if args.save_scores else None
    for k in range(0, len(evs), args.bs):
        outs = llm.ask([PR.format(ev=e) for e in evs[k:k + args.bs]])
        for samp in outs:
            cls = [parse_cls(s) for s in samp]
            preds.append(_vote(cls))
            if args.save_scores:
                scores.append(_vote_dist(cls))
        if (k // args.bs) % 20 == 0:
            P = np.array(preds); print(f"  {len(preds)}/{len(evs)} dist {np.bincount(P[P >= 0], minlength=5)}", flush=True)

    P = np.array(preds); y = meta["super_label"].to_numpy()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame({"ecg_id": meta.ecg_id, "pseudo": P, "real": y, "fold": meta.strat_fold}).to_csv(args.out, index=False)
    from sklearn.metrics import accuracy_score, f1_score
    m = P >= 0
    print(f"[done] {m.sum()}/{len(P)} labeled -> {args.out}", flush=True)
    print(f"[LLM teacher | eval-only | {mode}] macro-F1={f1_score(y[m], P[m], average='macro', labels=range(5), zero_division=0):.3f}  "
          f"accuracy={accuracy_score(y[m], P[m]):.3f}  (ECG manual + verbalized 12-lead features, zero labels)", flush=True)
    if args.save_scores:
        S = np.vstack(scores)
        np.savez(args.save_scores, scores=S, real=y, ids=meta.ecg_id.to_numpy())
        print(f"[scores] saved {S.shape} SC vote-fractions -> {args.save_scores}; "
              f"run: python src/deep/m1_eval.py --scores {args.save_scores} --metric macrof1 --classes 5", flush=True)


if __name__ == "__main__":
    main()
