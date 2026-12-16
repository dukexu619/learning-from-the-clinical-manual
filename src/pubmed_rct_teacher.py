"""
pubmed_rct_teacher.py - text arm #2 (clinical/biomedical): an LLM reads the structured-abstract
role manual + a raw sentence from an RCT abstract and assigns its rhetorical role. 5 classes.
Same manual -> teacher pattern as Banking77; different text domain -> shows the text layer is not
task-specific. No human labels; labels only score TEST. vLLM + Qwen2.5-72B (cached).

Output runs/text/pubmed_llm72b_pseudo.csv (idx, pseudo, real). Robust to schema. --dry_run testable.
"""
from __future__ import annotations
import os, re, argparse
import numpy as np

ROLES = ["BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS"]
MANUAL = (
    "BACKGROUND = context or rationale: what is already known, the clinical problem, why the study "
    "matters. "
    "OBJECTIVE = the specific aim, research question, or hypothesis of THIS study. "
    "METHODS = study design, participants, interventions, measurements - how the study was done. "
    "RESULTS = the findings: reported data, effect sizes, outcomes, statistics observed. "
    "CONCLUSIONS = interpretation and implications: what the findings mean, recommendations."
)
PROMPT = ("You are labelling ONE sentence from a randomized-controlled-trial abstract with its "
          "rhetorical role, using the structured-abstract manual.\n" + MANUAL +
          "\nSentence: \"{msg}\"\n"
          "Reply with ONLY: LABEL: <one of BACKGROUND|OBJECTIVE|METHODS|RESULTS|CONCLUSIONS>")


def parse_role(text, norm):
    m = re.search(r"LABEL:\s*([A-Za-z]+)", text)
    cand = (m.group(1) if m else text).strip().upper()
    if cand in norm:
        return norm[cand]
    for r in ROLES:
        if r in text.upper():
            return norm[r]
    return -1


class LLM:
    def __init__(self, model, dry=False):
        self.dry = dry
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM as V, SamplingParams
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)
        quant = "awq" if "awq" in model.lower() else None
        self.llm = V(model=model, dtype="bfloat16", gpu_memory_utilization=0.92,
                     max_model_len=2048, quantization=quant, enforce_eager=True)
        self.sp = SamplingParams(max_tokens=8, temperature=0.0)

    def ask_batch(self, prompts):
        if self.dry:
            return ["LABEL: METHODS"] * len(prompts)
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                 tokenize=False, add_generation_prompt=True) for p in prompts]
        return [o.outputs[0].text for o in self.llm.generate(texts, self.sp)]


def load_split(ds, split):
    cols = ds[split].column_names
    tcol = next(c for c in ["text", "sentence"] if c in cols)
    lcol = next(c for c in ["label", "target", "labels"] if c in cols)
    feat = ds[split].features[lcol]
    if hasattr(feat, "names"):                      # ClassLabel: map its names onto ROLES order
        nm = feat.names
        # normalize each dataset name to a ROLE by prefix match
        idmap = {}
        for i, n in enumerate(nm):
            up = n.upper()
            idmap[i] = next((k for k, r in enumerate(ROLES) if r.startswith(up[:4]) or up.startswith(r[:4])), -1)
        labels = np.array([idmap[int(x)] for x in ds[split][lcol]])
    else:                                           # string labels
        labels = np.array([next((k for k, r in enumerate(ROLES)
                                 if str(x).upper().startswith(r[:4])), -1) for x in ds[split][lcol]])
    return list(ds[split][tcol]), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pietrolesci/pubmed-200k-rct")
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--max_n", type=int, default=15000, help="cap sentences (0=all)")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--out", default="runs/text/pubmed_llm72b_pseudo.csv")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_manual", action="store_true", help="ablation: drop role definitions, keep label names")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.dataset)
    norm = {r: i for i, r in enumerate(ROLES)}
    texts, reals = load_split(ds, args.split)
    keep = reals >= 0
    texts = [t for t, k in zip(texts, keep) if k]; reals = reals[keep]
    n = len(texts) if not args.max_n else min(args.max_n, len(texts))
    # shuffle so max_n isn't order-biased
    order = np.random.default_rng(0).permutation(len(texts))[:n]
    texts = [texts[i] for i in order]; reals = reals[order]
    print(f"[pubmed] {n} sentences, roles {ROLES}, model={args.model}, dry={args.dry_run}", flush=True)

    PROMPT_NM = ("Label ONE sentence from a randomized-controlled-trial abstract with its section role.\n"
                 "Sentence: \"{msg}\"\nReply with ONLY: LABEL: <one of BACKGROUND|OBJECTIVE|METHODS|RESULTS|CONCLUSIONS>")
    PR = PROMPT_NM if args.no_manual else PROMPT
    llm = LLM(args.model, args.dry_run)
    ids, preds = [], []
    for k in range(0, n, args.bs):
        outs = llm.ask_batch([PR.format(msg=t) for t in texts[k:k + args.bs]])
        for j, o in enumerate(outs):
            ids.append(int(order[k + j])); preds.append(parse_role(o, norm))
        if (k // args.bs) % 20 == 0:
            P = np.array(preds); print(f"  {len(ids)}/{n}  parsed {np.mean(P >= 0):.2f}  dist {np.bincount(P[P>=0], minlength=5)}", flush=True)

    import pandas as pd
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame({"idx": ids, "pseudo": preds, "real": reals[:len(ids)]}).to_csv(args.out, index=False)
    from sklearn.metrics import accuracy_score, f1_score
    P, R = np.array(preds), np.array(reals[:len(ids)]); m = P >= 0
    print(f"[done] {m.sum()}/{len(P)} labeled -> {args.out}", flush=True)
    print(f"[LLM teacher | eval-only] accuracy={accuracy_score(R[m],P[m]):.3f}  "
          f"macro-F1={f1_score(R[m],P[m],average='macro',labels=range(5),zero_division=0):.3f}  "
          f"(structured-abstract manual + raw sentence, zero labels)", flush=True)


if __name__ == "__main__":
    main()
