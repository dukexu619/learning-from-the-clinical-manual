"""
dr_vlm_teacher.py - the GENERALITY arm: a VLM reads the ICDR grading manual + a fundus image and
assigns a diabetic-retinopathy grade. Same manual -> teacher -> student pipeline as the sleep task,
but a DIFFERENT manual, a DIFFERENT modality (2D image), and a VLM instead of an LLM. No task-specific
tuning. No human labels for supervision; the diagnosis labels only score TEST (eval-only QWK).

Backend: vLLM + Qwen2.5-VL (multimodal, batched). Data: APTOS-2019 (public, de-identified) via the
RohanAi mirror (images) + its train.csv (id_code,diagnosis). Output: runs/dr/vlm_pseudo.csv
(id_code, pseudo, real) consumed by dr_student.py. Metric: quadratic-weighted kappa (ordinal).

Verbalize/parse are CPU-testable via --dry_run. Runs on Snellius GPU. Weights stay local.
"""
from __future__ import annotations
import os, re, argparse
import numpy as np
from PIL import Image

# The MANUAL the VLM reads (International Clinical Diabetic Retinopathy severity scale).
ICDR = (
    "0 = No DR: no visible abnormalities. "
    "1 = Mild non-proliferative DR (NPDR): microaneurysms only. "
    "2 = Moderate NPDR: more than just microaneurysms (dot/blot hemorrhages, hard exudates, or "
    "cotton-wool spots) but less than severe NPDR. "
    "3 = Severe NPDR: any of - more than 20 intraretinal hemorrhages in each of 4 quadrants, "
    "definite venous beading in 2 or more quadrants, or prominent intraretinal microvascular "
    "abnormalities (IRMA) in 1 or more quadrant, with NO neovascularization. "
    "4 = Proliferative DR: neovascularization and/or vitreous or preretinal hemorrhage."
)
PROMPT = ("You are an ophthalmologist grading diabetic-retinopathy severity from ONE color fundus "
          "photograph using the International Clinical Diabetic Retinopathy (ICDR) scale.\n" + ICDR +
          "\nImportant: in a screening population about HALF of fundus photographs show NO diabetic "
          "retinopathy (grade 0). Do NOT over-grade. Assign grade 0 unless you can clearly identify "
          "definite lesions (microaneurysms, hemorrhages, hard exudates, or cotton-wool spots). "
          "Grade 1 requires visible microaneurysms; reserve grades 3-4 for clearly severe or "
          "proliferative disease (extensive hemorrhages, venous beading, IRMA, or neovascularization).\n"
          "Examine the image and assign the single best ICDR grade. "
          "Reply with ONLY: GRADE: <0|1|2|3|4>")


def parse_grade(text):
    m = re.search(r"GRADE:\s*([0-4])", text)
    if not m:
        m = re.search(r"\b([0-4])\b", text)
    return int(m.group(1)) if m else -1


# manual-ablation prompt: only the label range, NO ICDR definitions -> tests whether the manual matters
PROMPT_NOMANUAL = ("Grade the diabetic retinopathy in this fundus photograph on the ICDR scale from 0 "
                   "to 4. Reply with ONLY: GRADE: <0|1|2|3|4>")

# prompt-robustness paraphrases: SAME ICDR content, different wording -> tests prompt sensitivity (--prompt_id 1/2)
PROMPT_ALT1 = ("As a retina specialist, assign an International Clinical Diabetic Retinopathy (ICDR) "
               "grade (0-4) to this single color fundus photograph.\n" + ICDR +
               "\nRoughly half of screening images are grade 0; grade conservatively and escalate only "
               "when lesions are unambiguous. Output exactly: GRADE: <0|1|2|3|4>")
PROMPT_ALT2 = ("Examine this color fundus photograph and determine its diabetic-retinopathy severity on "
               "the ICDR 0-4 scale.\n" + ICDR +
               "\nFirst look for microaneurysms, hemorrhages, hard exudates, cotton-wool spots, venous "
               "beading, IRMA, and neovascularization; if none are clearly present the grade is 0. Do not "
               "over-grade. Respond only with: GRADE: <0|1|2|3|4>")
# reproducibility probe: NEUTRAL prompt = ICDR definitions only, NO "do not over-grade" instruction
# (tests whether the conservative wording in PROMPT suppresses grades 3-4 and lowers QWK) -> --prompt_id 3
PROMPT_NEUTRAL = ("You are an ophthalmologist grading diabetic-retinopathy severity from ONE color fundus "
                  "photograph using the International Clinical Diabetic Retinopathy (ICDR) scale.\n" + ICDR +
                  "\nExamine the image and assign the single best ICDR grade. "
                  "Reply with ONLY: GRADE: <0|1|2|3|4>")
# BALANCED prompt = ICDR + the typical grade prevalence (calibration, not suppression) -> --prompt_id 4
PROMPT_BALANCED = (PROMPT_NEUTRAL[:-len("Reply with ONLY: GRADE: <0|1|2|3|4>")] +
                   "Typical ICDR prevalence is roughly 50% grade 0, 10% grade 1, 27% grade 2, 5% grade 3, "
                   "8% grade 4; use the full scale when lesions warrant it. "
                   "Reply with ONLY: GRADE: <0|1|2|3|4>")
PROMPTS = [PROMPT, PROMPT_ALT1, PROMPT_ALT2, PROMPT_NEUTRAL, PROMPT_BALANCED]

# ---- agentic (2-step) teacher: parse the ICDR notebook procedurally -------------------------------
# step 1: extract the manual-named findings from the image; step 2: apply the ICDR decision rule to
# the extracted evidence (text-only). Tests whether *procedural manual application* raises the teacher
# where the manual is hard to apply (medical image) -- vs. whether it is capped by perceivability.
STEP1_FINDINGS = (
    "You are examining ONE color fundus photograph for diabetic retinopathy. Report ONLY the findings "
    "you can actually see, conservatively (most screening images are normal).\n"
    "Reply EXACTLY in this format, one per line:\n"
    "microaneurysms: <none|few|many>\n"
    "hemorrhages: <none|mild|moderate|severe>; quadrants_with_>20: <0-4>\n"
    "hard_exudates: <none|present>\n"
    "cotton_wool_spots: <none|present>\n"
    "venous_beading_quadrants: <0|1|2+>\n"
    "IRMA: <none|present>\n"
    "neovascularization: <none|present>\n"
    "vitreous_or_preretinal_hemorrhage: <none|present>")
STEP2_RULE = (
    "Apply the International Clinical Diabetic Retinopathy (ICDR) scale to the findings from a fundus "
    "photograph.\n" + ICDR +
    "\nAbout half of screening images are grade 0; do not over-grade. Findings:\n{ev}\n"
    "Assign the single best ICDR grade. Reply with ONLY: GRADE: <0|1|2|3|4>")


def _vote_grade(grades):
    g = [x for x in grades if x >= 0]
    return int(np.bincount(g, minlength=5).argmax()) if g else -1


def _vote_dist(grades):
    """Per-grade vote fractions over the self-consistency samples -> soft scores for prior-correction."""
    g = [x for x in grades if x >= 0]
    if not g:
        return np.full(5, 0.2)
    c = np.bincount(g, minlength=5).astype(float)
    return c / c.sum()


class VLM:
    """Batched local vision-language model via vLLM. dry=mock for CPU plumbing tests.
    samples>1 -> self-consistency (majority vote over samples at temperature `temp`).
    agentic   -> 2-step: extract ICDR findings from the image, then apply the rule (text-only)."""
    def __init__(self, model, dry=False, prompt=PROMPT, samples=1, temp=0.0, agentic=False):
        self.dry, self.samples, self.agentic = dry, samples, agentic
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")   # same fix as the LLM teacher
        from vllm import LLM, SamplingParams
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.92,
                       max_model_len=4096, enforce_eager=True, limit_mm_per_prompt={"image": 1},
                       trust_remote_code=True)
        self.sp = SamplingParams(n=samples, max_tokens=8, temperature=temp)          # grade step
        self.sp1 = SamplingParams(n=1, max_tokens=200, temperature=0.0)              # findings step (greedy)
        img_p = STEP1_FINDINGS if agentic else prompt
        self.text = self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": img_p}]}],
            tokenize=False, add_generation_prompt=True)

    def _txt(self, ptext):
        return self.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": ptext}]}],
                                             tokenize=False, add_generation_prompt=True)

    def grade_batch(self, images):
        """Returns a list of integer grades (voting / agentic handled internally)."""
        if self.dry:
            return [0] * len(images)
        reqs = [{"prompt": self.text, "multi_modal_data": {"image": im}} for im in images]
        if not self.agentic:
            outs = self.llm.generate(reqs, self.sp)
            return [_vote_grade([parse_grade(s.text) for s in o.outputs]) for o in outs]
        ev = [o.outputs[0].text for o in self.llm.generate(reqs, self.sp1)]           # step 1: findings
        reqs2 = [{"prompt": self._txt(STEP2_RULE.format(ev=e))} for e in ev]          # step 2: apply rule
        outs2 = self.llm.generate(reqs2, self.sp)
        return [_vote_grade([parse_grade(s.text) for s in o.outputs]) for o in outs2]

    def score_batch(self, images):
        """SC vote-fraction scores (len(images) x 5). Requires samples>1 to be informative.
        Non-agentic only; used by --save_scores for prior-correction (M1)."""
        if self.dry:
            return [np.full(5, 0.2) for _ in images]
        reqs = [{"prompt": self.text, "multi_modal_data": {"image": im}} for im in images]
        outs = self.llm.generate(reqs, self.sp)
        return [_vote_dist([parse_grade(s.text) for s in o.outputs]) for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="RohanAi/Aptos-blindness-detection")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--max_imgs", type=int, default=0, help="0 = all 3662")
    ap.add_argument("--img_px", type=int, default=512, help="longest side after resize")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--out", default="runs/dr/vlm_pseudo.csv")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_manual", action="store_true", help="ablation: drop ICDR definitions, keep only label range")
    ap.add_argument("--prompt_id", type=int, default=3, help="CANONICAL headline=3 (neutral, ICDR-only). "
                    "0=conservative 'do-not-over-grade' (suppresses grades 3-4, QWK~0.57 -- NOT the headline), "
                    "1/2=paraphrases (prompt-robustness), 4=balanced (prevalence-calibrated)")
    ap.add_argument("--samples", type=int, default=1, help=">1 = self-consistency (majority vote over samples)")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature (use ~0.7 with --samples>1)")
    ap.add_argument("--agentic", action="store_true", help="2-step teacher: extract ICDR findings, then apply the rule")
    ap.add_argument("--save_scores", default="", help="path to save N x 5 SC vote-fraction scores (.npz) for M1 prior-correction; needs --samples>1")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download, snapshot_download
    import pandas as pd
    csv = hf_hub_download(args.repo, "train.csv", repo_type="dataset")
    df = pd.read_csv(csv)
    root = snapshot_download(args.repo, repo_type="dataset", allow_patterns=["train_images/*"])
    imdir = os.path.join(root, "train_images")
    if args.max_imgs:
        df = df.iloc[:args.max_imgs]
    print(f"[dr] {len(df)} fundus images, model={args.model}, dry={args.dry_run}", flush=True)

    vlm = VLM(args.model, args.dry_run, PROMPT_NOMANUAL if args.no_manual else PROMPTS[args.prompt_id],
              samples=args.samples, temp=args.temp, agentic=args.agentic)
    mode = ("agentic" if args.agentic else f"SC@{args.samples}" if args.samples > 1 else "base")

    def load_img(idc):
        im = Image.open(os.path.join(imdir, f"{idc}.png")).convert("RGB")
        im.thumbnail((args.img_px, args.img_px))
        return im

    if args.save_scores and args.samples <= 1:
        print("[warn] --save_scores needs --samples>1 (SC vote fractions); scores will be near-degenerate.", flush=True)

    rows = list(df.itertuples(index=False))
    ids, preds, reals = [], [], []
    scores = [] if args.save_scores else None
    for i in range(0, len(rows), args.bs):
        chunk = rows[i:i + args.bs]
        imgs = None if args.dry_run else [load_img(r.id_code) for r in chunk]
        batch = imgs if imgs is not None else chunk
        if args.save_scores:
            dists = vlm.score_batch(batch)
            outs = [int(np.argmax(d)) for d in dists]
            scores.extend(dists)
        else:
            outs = vlm.grade_batch(batch)
        for r, o in zip(chunk, outs):
            ids.append(r.id_code); preds.append(int(o)); reals.append(int(r.diagnosis))
        if (i // args.bs) % 10 == 0:
            done = np.array(preds); print(f"  {len(ids)}/{len(rows)}  pseudo dist "
                  f"{np.bincount(done[done >= 0], minlength=5)}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame({"id_code": ids, "pseudo": preds, "real": reals}).to_csv(args.out, index=False)

    from sklearn.metrics import cohen_kappa_score, f1_score
    P, R = np.array(preds), np.array(reals); m = P >= 0
    qwk = cohen_kappa_score(R[m], P[m], weights="quadratic", labels=range(5))
    lin = cohen_kappa_score(R[m], P[m], labels=range(5))
    f1 = f1_score(R[m], P[m], average="macro", labels=range(5), zero_division=0)
    print(f"[done] {m.sum()}/{len(P)} graded -> {args.out}  pseudo dist {np.bincount(P[m], minlength=5)}",
          flush=True)
    print(f"[VLM teacher | eval-only | {mode}] QWK={qwk:.3f}  linear-kappa={lin:.3f}  macro-F1={f1:.3f}  "
          f"(ICDR manual + image, zero labels)", flush=True)

    if args.save_scores:
        S = np.vstack(scores)
        np.savez(args.save_scores, scores=S, real=R, ids=np.array(ids))
        print(f"[scores] saved {S.shape} SC vote-fractions -> {args.save_scores}; "
              f"run: python src/deep/m1_eval.py --scores {args.save_scores}", flush=True)


if __name__ == "__main__":
    main()
