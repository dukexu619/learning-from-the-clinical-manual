"""
skin_vlm_teacher.py - medical-image arm #2. A VLM reads a dermoscopy diagnostic manual + a dermatoscopic
image and assigns one of 7 skin-lesion classes (HAM10000). Same manual -> teacher -> student pipeline as
retinopathy, different manual/lesion set. No human labels for supervision; the dermatologist labels only
score TEST. Output runs/skin/<vlm>_pseudo.csv (image_id, pseudo, real).

Data (non-commercial, research only): HAM10000_metadata.csv (image_id, dx, lesion_id) + image folders
HAM10000_images_part_1/ , HAM10000_images_part_2/ (<image_id>.jpg). Classes = the 7 HAM dx codes.
Metric: macro-F1 / accuracy (severe class imbalance -> macro-F1 is primary). vLLM + Qwen2.5-VL.
--samples>1 = self-consistency; --agentic = extract dermoscopic findings then apply criteria. Snellius GPU.
"""
from __future__ import annotations
import os, re, argparse, glob
import numpy as np
from PIL import Image

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]   # fixed index order
MANUAL = (
    "nv = melanocytic nevus (benign mole): symmetric, regular pigment network, uniform color. "
    "mel = melanoma (malignant): asymmetry, atypical/irregular pigment network, irregular streaks or "
    "globules, blue-white veil, regression structures, multiple colors. "
    "bcc = basal cell carcinoma: pearly/translucent papule, arborizing (branching) vessels, blue-gray "
    "ovoid nests, ulceration, no pigment network. "
    "akiec = actinic keratosis / intraepidermal carcinoma: rough scaly erythematous macule on "
    "sun-damaged skin, surface scale, strawberry pattern. "
    "bkl = benign keratosis (seborrheic keratosis, solar lentigo, lichen-planus-like keratosis): "
    "milia-like cysts, comedo-like openings, sharp 'stuck-on' demarcation. "
    "df = dermatofibroma: firm papule with a central white scar-like patch and a peripheral pigment network. "
    "vasc = vascular lesion (angioma, hemorrhage): red-purple well-demarcated lacunae."
)
PROMPT = ("You are a dermatologist classifying a dermatoscopic image into exactly ONE lesion class using "
          "the dermoscopy codebook below.\n" + MANUAL +
          "\nMost lesions in screening are benign nevi (nv). Examine the dermoscopic structures and assign "
          "the single best class. Reply with ONLY: CLASS: <one of akiec|bcc|bkl|df|mel|nv|vasc>")
PROMPT_NOMANUAL = ("Classify this dermatoscopic skin-lesion image into one class. "
                   "Reply with ONLY: CLASS: <one of akiec|bcc|bkl|df|mel|nv|vasc>")
STEP1_FINDINGS = (
    "You are examining ONE dermatoscopic image. Report the dermoscopic findings you actually see.\n"
    "Reply EXACTLY in this format, one per line:\n"
    "pigment_network: <absent|regular|atypical>\n"
    "colors: <count 1-6 and which>\n"
    "vessels: <none|arborizing|dotted|linear-irregular>\n"
    "streaks_or_globules: <none|regular|irregular>\n"
    "blue_white_veil: <no|yes>\n"
    "milia_like_cysts_or_comedo: <no|yes>\n"
    "scale_or_keratin: <no|yes>\n"
    "red_purple_lacunae: <no|yes>\n"
    "symmetry: <symmetric|asymmetric>")
STEP2_RULE = (
    "Apply the dermoscopy codebook to the findings from a dermatoscopic image.\n" + MANUAL +
    "\nMost screening lesions are benign nevi (nv). Findings:\n{ev}\n"
    "Assign the single best class. Reply with ONLY: CLASS: <one of akiec|bcc|bkl|df|mel|nv|vasc>")
_IDX = {c: i for i, c in enumerate(CLASSES)}


def parse_cls(text):
    m = re.search(r"CLASS:\s*([a-zA-Z]+)", text)
    cand = (m.group(1) if m else text).lower()
    for c in CLASSES:
        if c in cand:
            return _IDX[c]
    return -1


def _vote(cls):
    c = [x for x in cls if x >= 0]
    return int(np.bincount(c, minlength=7).argmax()) if c else -1


def _vote_dist(cls):
    """Per-class vote fractions over the SC samples -> soft scores for prior-correction (M1)."""
    c = [x for x in cls if x >= 0]
    if not c:
        return np.full(7, 1.0 / 7)
    v = np.bincount(c, minlength=7).astype(float)
    return v / v.sum()


class VLM:
    def __init__(self, model, dry=False, prompt=PROMPT, samples=1, temp=0.0, agentic=False):
        self.dry, self.samples, self.agentic = dry, samples, agentic
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.92,
                       max_model_len=4096, enforce_eager=True, limit_mm_per_prompt={"image": 1},
                       trust_remote_code=True)
        self.sp = SamplingParams(n=samples, max_tokens=12, temperature=temp)
        self.sp1 = SamplingParams(n=1, max_tokens=220, temperature=0.0)
        img_p = STEP1_FINDINGS if agentic else prompt
        self.text = self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": img_p}]}],
            tokenize=False, add_generation_prompt=True)

    def _txt(self, p):
        return self.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": p}]}],
                                             tokenize=False, add_generation_prompt=True)

    def classify(self, images):
        if self.dry:
            return [5] * len(images)              # 'nv'
        reqs = [{"prompt": self.text, "multi_modal_data": {"image": im}} for im in images]
        if not self.agentic:
            outs = self.llm.generate(reqs, self.sp)
            return [_vote([parse_cls(s.text) for s in o.outputs]) for o in outs]
        ev = [o.outputs[0].text for o in self.llm.generate(reqs, self.sp1)]
        reqs2 = [{"prompt": self._txt(STEP2_RULE.format(ev=e))} for e in ev]
        outs2 = self.llm.generate(reqs2, self.sp)
        return [_vote([parse_cls(s.text) for s in o.outputs]) for o in outs2]

    def score_batch(self, images):
        """SC vote-fraction scores (len(images) x 7); needs samples>1. Non-agentic; used by --save_scores (M1)."""
        if self.dry:
            return [np.full(7, 1.0 / 7) for _ in images]
        reqs = [{"prompt": self.text, "multi_modal_data": {"image": im}} for im in images]
        outs = self.llm.generate(reqs, self.sp)
        return [_vote_dist([parse_cls(s.text) for s in o.outputs]) for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/scratch-shared/%s/ham10000" % os.environ.get("USER", ""))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-72B-Instruct-AWQ")
    ap.add_argument("--max_imgs", type=int, default=0, help="0 = all 10015")
    ap.add_argument("--img_px", type=int, default=450)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default="runs/skin/vlm72b_pseudo.csv")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_manual", action="store_true")
    ap.add_argument("--prompt_id", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--agentic", action="store_true")
    ap.add_argument("--save_scores", default="", help="path to save N x 7 SC vote-fraction scores (.npz) for M1; needs --samples>1")
    args = ap.parse_args()
    import pandas as pd

    meta = pd.read_csv(os.path.join(args.root, "HAM10000_metadata.csv"))
    imgdirs = [os.path.join(args.root, d) for d in
               ["HAM10000_images_part_1", "HAM10000_images_part_2", "images", "."]]
    def find_img(iid):
        for d in imgdirs:
            p = os.path.join(d, iid + ".jpg")
            if os.path.exists(p):
                return p
        hits = glob.glob(os.path.join(args.root, "**", iid + ".jpg"), recursive=True)
        return hits[0] if hits else None

    if args.max_imgs and args.max_imgs < len(meta):     # random (not first-N) so the smoke subset is representative
        meta = meta.sample(n=args.max_imgs, random_state=0).reset_index(drop=True)
    rows = list(meta.itertuples(index=False))
    print(f"[skin] {len(rows)} dermatoscopic images, model={args.model}, dry={args.dry_run}", flush=True)
    vlm = VLM(args.model, args.dry_run, PROMPT_NOMANUAL if args.no_manual else PROMPT,
              samples=args.samples, temp=args.temp, agentic=args.agentic)
    mode = ("agentic" if args.agentic else f"SC@{args.samples}" if args.samples > 1 else "base")

    def load(iid):
        im = Image.open(find_img(iid)).convert("RGB"); im.thumbnail((args.img_px, args.img_px)); return im

    if args.save_scores and args.samples <= 1:
        print("[warn] --save_scores needs --samples>1 (SC vote fractions).", flush=True)
    ids, preds, reals = [], [], []
    scores = [] if args.save_scores else None
    for i in range(0, len(rows), args.bs):
        chunk = rows[i:i + args.bs]
        imgs = None if args.dry_run else [load(r.image_id) for r in chunk]
        batch = imgs if imgs is not None else chunk
        if args.save_scores:
            dists = vlm.score_batch(batch)
            outs = [int(np.argmax(d)) for d in dists]
            scores.extend(dists)
        else:
            outs = vlm.classify(batch)
        for r, o in zip(chunk, outs):
            ids.append(r.image_id); preds.append(int(o)); reals.append(_IDX.get(str(r.dx).lower(), -1))
        if (i // args.bs) % 20 == 0:
            P = np.array(preds); print(f"  {len(ids)}/{len(rows)} dist {np.bincount(P[P >= 0], minlength=7)}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    pd.DataFrame({"image_id": ids, "pseudo": preds, "real": reals}).to_csv(args.out, index=False)
    from sklearn.metrics import accuracy_score, f1_score
    P, R = np.array(preds), np.array(reals); m = (P >= 0) & (R >= 0)
    print(f"[done] {m.sum()}/{len(P)} classified -> {args.out}", flush=True)
    print(f"[VLM teacher | eval-only | {mode}] macro-F1={f1_score(R[m], P[m], average='macro', labels=range(7), zero_division=0):.3f}  "
          f"accuracy={accuracy_score(R[m], P[m]):.3f}  (dermoscopy manual + image, zero labels)", flush=True)
    if args.save_scores:
        S = np.vstack(scores)
        np.savez(args.save_scores, scores=S, real=R, ids=np.array(ids))
        print(f"[scores] saved {S.shape} SC vote-fractions -> {args.save_scores}; "
              f"run: python src/deep/m1_eval.py --scores {args.save_scores} --metric macrof1 --classes 7", flush=True)


if __name__ == "__main__":
    main()
