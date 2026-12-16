"""
llm_teacher.py - the LLM reads the AASM manual and labels unlabeled real epochs (the strong teacher).

Pipeline (NO human labels): manual-named signal cues -> verbalized as within-recording percentiles
-> a local open-weight LLM applies the manual's rules -> per-epoch pseudo stage. Everything traces
to the manual text + unlabeled signals; labels only ever score TEST.

Backends: vLLM (fast, batched; default) or transformers (fallback). Big models supported, e.g.
Qwen2.5-72B-Instruct-AWQ on 1x H100 (~40GB), or -32B / -7B. Labels FULL recordings (contiguous) so
the sequence student can consume them. Optional 2-pass temporal context (--context): pass 1 is
context-free; pass 2 re-scores each epoch given its neighbours' pass-1 stages (AASM continuation
rules). Both passes are batched.

Output npz (allow_pickle):
  subjects : (R,) recording ids (basename without ext)
  labels   : (R,) object; each a full-length per-epoch int array (-1 = unlabeled/invalid epoch)
  X,y,subject : flat rich-feature rows for valid epochs (feeds the GB distiller)
-> consumed by train_student_deep.py / label_efficiency_deep.py / distill_student.py --pseudo.

Runs on Snellius GPU. verbalize + parse are CPU-testable via --dry_run (mock LLM).
Model weights stay local; no raw signal leaves the node.
"""
from __future__ import annotations
import os, sys, re, argparse
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_HERE); sys.path.append(os.path.dirname(_HERE))
import config as CFG
import data_r2 as D
from eval_rich_features import spec_features
from distill_student import _idx, DELTA, THETA, ALPHA, BETA, SPBURST, SLOPE, ENERGY

IDX_TO_STAGE = {v: k for k, v in CFG.STAGE_TO_IDX.items()}

RULES = (
    "AASM 30s-epoch scoring, using each signal's PERCENTILE within THIS night (0=lowest, 100=highest). "
    "Chin-EMG muscle tone is the key discriminator across wake/NREM/REM: "
    "W (wake): EMG high (top third) with fast/mixed or alpha EEG. "
    "N1: EMG mid, low-amplitude theta EEG; a brief drowsy transition. "
    "N2: EMG mid, sleep spindles (11-16 Hz) on a low-voltage background, little slow wave. "
    "N3: EEG slow-wave dominant (delta in roughly the top 30th percentile of the night), EMG low. "
    "REM: chin-EMG at its LOWEST for the night (roughly bottom 20th percentile = muscle atonia) with "
    "low-amplitude FAST/mixed EEG (beta relatively high, delta low, NOT slow-wave). "
    "Typical night proportions: ~5-10% W, ~5% N1, ~45-55% N2, ~10-20% N3, ~20% REM. Do NOT systematically "
    "miss REM: whenever EMG sits at the night's low AND the EEG is fast/mixed rather than slow, score REM."
)


def _lvl(pct):
    return ("very low", "low", "moderate", "high", "very high")[min(4, int(pct * 5))]


def verbalize(row):
    """row: dict feature->percentile[0,1] within recording -> one English evidence line.
    Uses fine numeric percentiles (not 5 coarse buckets) so REM atonia (EMG lowest) is visible.
    EOG dropped: in this representation it tracks wake, not REM, and misleads the model."""
    p = {k: int(round(row[k] * 100)) for k in row}
    return (f"Within tonight's own distribution (percentiles): "
            f"chin-EMG muscle tone {p['emg']}th; "
            f"EEG slow-wave/delta {p['delta']}th, theta {p['theta']}th, alpha {p['alpha']}th, "
            f"fast/beta {p['beta']}th; sleep-spindle bursts {p['spindle']}th.")


PROMPT = ("You are an expert polysomnography scorer applying the AASM manual to ONE 30-second epoch. "
          + RULES +
          "\nEvidence (percentiles within THIS recording, 0=lowest 100=highest): {ev}\n"
          "Decide the single best stage. Reply with ONLY: STAGE: <W|N1|N2|N3|REM>")

CTX_PROMPT = ("You are an expert polysomnography scorer applying the AASM manual to ONE 30-second epoch. "
              + RULES +
              "\nAASM continuation rules matter: N2 continues after a K-complex/spindle until a clear "
              "change; brief arousals do not by themselves reset staging; REM tends to persist in runs. "
              "\nContext: the PREVIOUS epoch was scored {prev}; the NEXT epoch was scored {nxt}. "
              "\nEvidence (percentiles within THIS recording, 0=lowest 100=highest): {ev}\n"
              "Decide the single best stage for THIS epoch. Reply with ONLY: STAGE: <W|N1|N2|N3|REM>")


def parse_stage(text):
    m = re.search(r"STAGE:\s*(W|N1|N2|N3|REM)", text.upper())
    if not m:
        m = re.search(r"\b(N1|N2|N3|REM|W)\b", text.upper())
    return CFG.STAGE_TO_IDX[m.group(1)] if m else -1


def recording_percentiles(F):
    """F: (n,36) rich features of ONE recording -> per-epoch percentile dict for the key manual cues."""
    def pct(col):
        return col.argsort().argsort() / max(1, len(col) - 1)
    return {"delta": pct(F[:, _idx(0, DELTA)]), "theta": pct(F[:, _idx(0, THETA)]),
            "alpha": pct(F[:, _idx(0, ALPHA)]), "beta": pct(F[:, _idx(0, BETA)]),
            "spindle": pct(F[:, _idx(0, SPBURST)]), "emg": pct(F[:, _idx(2, ENERGY)]),
            "eog": pct(F[:, _idx(1, ENERGY)])}


class LLM:
    """Batched local LLM. backend='vllm' (fast) or 'hf' (transformers). dry=mock for CPU tests."""
    def __init__(self, model, backend="vllm", dry=False):
        self.dry, self.backend = dry, backend
        if dry:
            return
        if backend == "vllm":
            # FlashInfer's sampler kernel is incompatible with this torch/CUDA stack; use native torch
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            from vllm import LLM as VLLM, SamplingParams
            from transformers import AutoTokenizer
            quant = "awq" if "awq" in model.lower() else None
            self.llm = VLLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.92,
                            max_model_len=1024, quantization=quant, enforce_eager=True)
            self.sp = SamplingParams(max_tokens=8, temperature=0.0)
            self.tok = AutoTokenizer.from_pretrained(model)
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model)
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            self.tok.padding_side = "left"
            self.model = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype=torch.bfloat16, device_map="auto")

    def _chat(self, prompt):
        return self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                            tokenize=False, add_generation_prompt=True)

    def ask_batch(self, prompts):
        if self.dry:
            return ["STAGE: N2"] * len(prompts)
        texts = [self._chat(p) for p in prompts]
        if self.backend == "vllm":
            outs = self.llm.generate(texts, self.sp)
            return [o.outputs[0].text for o in outs]
        res = []
        for i in range(0, len(texts), 64):
            chunk = texts[i:i + 64]
            inp = self.tok(chunk, return_tensors="pt", padding=True).to(self.model.device)
            with self.torch.no_grad():
                g = self.model.generate(**inp, max_new_tokens=8, do_sample=False)
            for j in range(len(chunk)):
                res.append(self.tok.decode(g[j, inp.input_ids.shape[1]:], skip_special_tokens=True))
        return res


def label_recording(llm, rows, use_context):
    """rows: list of per-epoch percentile dicts -> np.int64 labels (context-free, then optional pass 2)."""
    labs = np.array([parse_stage(t) for t in
                     llm.ask_batch([PROMPT.format(ev=verbalize(r)) for r in rows])], np.int64)
    if not use_context:
        return labs
    prompts = []
    for i in range(len(rows)):
        prev = IDX_TO_STAGE.get(int(labs[i - 1]), "unknown") if i > 0 else "recording start"
        nxt = IDX_TO_STAGE.get(int(labs[i + 1]), "unknown") if i < len(rows) - 1 else "recording end"
        prompts.append(CTX_PROMPT.format(ev=verbalize(rows[i]), prev=prev, nxt=nxt))
    return np.array([parse_stage(t) for t in llm.ask_batch(prompts)], np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec_dir", default="/scratch-shared/%s/handbook_r2/spec" % os.environ.get("USER", ""))
    ap.add_argument("--dataset", default="mesa")
    ap.add_argument("--model", default="Qwen/Qwen2.5-72B-Instruct-AWQ")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--max_recs", type=int, default=60, help="how many dev recordings to fully label")
    ap.add_argument("--context", action="store_true", help="enable 2-pass temporal-context scoring")
    ap.add_argument("--out", default="runs/teacher/llm_pseudo.npz")
    ap.add_argument("--dry_run", action="store_true", help="mock LLM; test verbalize+parse+plumbing on CPU")
    args = ap.parse_args()

    devp, _ = D.dev_test_split(args.spec_dir, [args.dataset])
    devp = devp[:args.max_recs]
    print(f"[teacher] model={args.model} backend={args.backend} recs={len(devp)} context={args.context}", flush=True)
    llm = LLM(args.model, args.backend, args.dry_run)

    subjects, labels, Xv, yv, sv = [], [], [], [], []
    real_eval, pred_eval = [], []      # eval-only: teacher pseudo vs real DEV labels (measures teacher quality)
    for p in devp:
        d = np.load(p); yreal = d["y"].astype(np.int64); m = np.where(yreal >= 0)[0]
        if len(m) == 0:
            continue
        F = spec_features(d["spec"][m].astype(np.float32), rich=True)
        Fz = (F - F.mean(0)) / (F.std(0) + 1e-6)
        pc = recording_percentiles(F)
        rows = [{k: pc[k][i] for k in pc} for i in range(len(F))]
        labs = label_recording(llm, rows, args.context)          # (len(m),)
        full = -np.ones(len(yreal), np.int64); full[m] = labs      # align to spectrogram epochs
        sid = os.path.splitext(os.path.basename(p))[0]
        subjects.append(sid); labels.append(full)
        vm = labs >= 0
        Xv.append(Fz[vm]); yv.append(labs[vm]); sv.append(np.array([sid] * int(vm.sum())))
        real_eval.append(yreal[m][vm]); pred_eval.append(labs[vm])
        print(f"  {sid}: {len(labs)} epochs  dist {np.bincount(labs[vm], minlength=5)}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, subjects=np.array(subjects),
             labels=np.array(labels, dtype=object),
             X=np.concatenate(Xv), y=np.concatenate(yv), subject=np.concatenate(sv))
    allc = np.concatenate([f[f >= 0] for f in labels])
    print(f"[done] {len(subjects)} recs, {len(allc)} epochs -> {args.out}  dist {np.bincount(allc, minlength=5)}",
          flush=True)
    # eval-only teacher quality (dev labels used ONLY to score, never to train): C1
    from sklearn.metrics import cohen_kappa_score, f1_score
    re_, pe_ = np.concatenate(real_eval), np.concatenate(pred_eval)
    print(f"[teacher quality | eval-only] kappa={cohen_kappa_score(re_, pe_, labels=range(5)):.3f}  "
          f"macro-F1={f1_score(re_, pe_, average='macro', labels=range(5), zero_division=0):.3f}  "
          f"(vs naive-rules ~0.10-0.42; student should exceed this)", flush=True)


if __name__ == "__main__":
    main()
