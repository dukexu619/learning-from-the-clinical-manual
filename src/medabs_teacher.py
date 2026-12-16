"""
medabs_teacher.py - clinical text arm #2. An LLM reads a disease-category manual + a medical research
abstract and assigns one of 5 condition classes (Medical-Abstracts-TC-Corpus, sebischair, CC BY-SA 3.0).
Same manual -> teacher -> student pipeline as the other tasks. No human labels for supervision; the
condition labels only score TEST. Output runs/medabs/<llm>_pseudo.csv (idx, pseudo, real) consumed by
text_distilbert.py --task medabs.

Data: clone https://github.com/sebischair/Medical-Abstracts-TC-Corpus -> medical_tc_{train,test}.csv
(columns: condition_label in 1..5, medical_abstract). Label map (per the repo README):
1=neoplasms, 2=digestive, 3=nervous, 4=cardiovascular, 5=general pathological.
--samples>1 -> self-consistency (majority vote). CPU-testable via --dry_run. Snellius GPU.
"""
from __future__ import annotations
import os, re, argparse
import numpy as np

CLASSES = ["neoplasms", "digestive", "nervous", "cardiovascular", "general_pathological"]
MANUAL = (
    "neoplasms = tumors and cancers (benign or malignant abnormal tissue growth, carcinoma, sarcoma, "
    "lymphoma, metastasis). "
    "digestive = diseases of the digestive/gastrointestinal system (esophagus, stomach, intestine, "
    "liver, pancreas, gallbladder; e.g. ulcer, hepatitis, colitis, cirrhosis). "
    "nervous = diseases of the nervous system (brain, spinal cord, peripheral nerves; e.g. epilepsy, "
    "stroke, neuropathy, multiple sclerosis, Parkinson, meningitis). "
    "cardiovascular = diseases of the heart and blood vessels (e.g. myocardial infarction, hypertension, "
    "arrhythmia, heart failure, atherosclerosis, aneurysm). "
    "general_pathological = general pathological conditions not specific to the above systems "
    "(e.g. inflammation, infection, metabolic or systemic disorders)."
)
PROMPT = ("You are classifying a biomedical research abstract into exactly ONE disease category using "
          "the codebook below.\n" + MANUAL +
          "\nAbstract:\n{text}\n"
          "Assign the single best category. Reply with ONLY: CLASS: <one of "
          "neoplasms|digestive|nervous|cardiovascular|general_pathological>")
PROMPT_NOMANUAL = ("Classify this biomedical abstract into one disease category.\nAbstract:\n{text}\n"
                   "Reply with ONLY: CLASS: <one of neoplasms|digestive|nervous|cardiovascular|general_pathological>")
_IDX = {c: i for i, c in enumerate(CLASSES)}


def parse_cls(text):
    m = re.search(r"CLASS:\s*([a-zA-Z_]+)", text)
    cand = (m.group(1) if m else text).lower()
    for c in CLASSES:
        if c.split("_")[0] in cand:
            return _IDX[c]
    return -1


def load_split(root, split):
    """Returns (list_of_abstracts, np.int label 0..4). Reads medical_tc_<split>.csv."""
    import pandas as pd
    df = pd.read_csv(os.path.join(root, f"medical_tc_{split}.csv"))
    tcol = next(c for c in ["medical_abstract", "abstract", "text"] if c in df.columns)
    lcol = next(c for c in ["condition_label", "label", "target"] if c in df.columns)
    y = df[lcol].to_numpy().astype(int) - 1          # 1..5 -> 0..4
    return df[tcol].astype(str).tolist(), y


def _vote(cls):
    c = [x for x in cls if x >= 0]
    return int(np.bincount(c, minlength=5).argmax()) if c else -1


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
                     max_model_len=4096, quantization=quant, enforce_eager=True)
        self.sp = SamplingParams(n=samples, max_tokens=12, temperature=temp)

    def ask(self, prompts):
        if self.dry:
            return [[ "CLASS: neoplasms" ]] * len(prompts)
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                 tokenize=False, add_generation_prompt=True) for p in prompts]
        return [[s.text for s in o.outputs] for o in self.llm.generate(texts, self.sp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch-shared/%s/medabs" % os.environ.get("USER", ""),
                    help="dir with medical_tc_train.csv / medical_tc_test.csv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--split", default="train", help="pool to pseudo-label (train); test is eval-only elsewhere")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_chars", type=int, default=2000, help="truncate long abstracts")
    ap.add_argument("--out", default="runs/medabs/llm72b_pseudo.csv")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_manual", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=0, help="0 = all; else smoke subset")
    args = ap.parse_args()
    import pandas as pd

    texts, y = load_split(args.root, args.split)
    if args.max:
        texts, y = texts[:args.max], y[:args.max]
    PR = PROMPT_NOMANUAL if args.no_manual else PROMPT
    mode = (f"SC@{args.samples}" if args.samples > 1 else "base")
    print(f"[medabs] {len(texts)} abstracts ({args.split}), model={args.model}, dry={args.dry_run}", flush=True)
    llm = LLM(args.model, args.dry_run, samples=args.samples, temp=args.temp)

    preds = []
    for k in range(0, len(texts), args.bs):
        chunk = texts[k:k + args.bs]
        outs = llm.ask([PR.format(text=t[:args.max_chars]) for t in chunk])
        preds.extend(_vote([parse_cls(s) for s in samp]) for samp in outs)
        if (k // args.bs) % 20 == 0:
            P = np.array(preds); print(f"  {len(preds)}/{len(texts)} dist {np.bincount(P[P >= 0], minlength=5)}", flush=True)

    P = np.array(preds)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame({"idx": np.arange(len(P)), "pseudo": P, "real": y}).to_csv(args.out, index=False)
    from sklearn.metrics import accuracy_score, f1_score
    m = P >= 0
    print(f"[done] {m.sum()}/{len(P)} labeled -> {args.out}", flush=True)
    print(f"[LLM teacher | eval-only | {mode}] accuracy={accuracy_score(y[m], P[m]):.3f}  "
          f"macro-F1={f1_score(y[m], P[m], average='macro', labels=range(5), zero_division=0):.3f}  "
          f"(disease-category manual + abstract, zero labels)", flush=True)


if __name__ == "__main__":
    main()
