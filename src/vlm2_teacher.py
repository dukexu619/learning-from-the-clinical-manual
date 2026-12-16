"""vlm2_teacher.py - newer general VLM / medical-specialist teachers on the SAME manuals and SAME prompts as the
paper (docs/bench2_plan.md D / H9 / H10). Runs in the separate `vlm2` conda env (recent vLLM).

  --task dr    ICDR neutral prompt (dr_vlm_teacher.PROMPT_NEUTRAL, the headline prompt), fundus at --img_px (768).
               The answer prefix "GRADE: " is pre-filled so the next token is the grade: the argmax equals the greedy
               answer, and the next-token probabilities over 0-4 are saved as soft scores (AUROC for referable DR).
  --task skin  dermoscopy codebook prompt (skin_vlm_teacher.PROMPT), image at --img_px (450); greedy class.
  --task ecg   text teacher on the paper's verbalized ECG features (ecg_teacher.PROMPT), greedy class.
Item sets and gold labels are read from the bench2 caches ($BENCH_DIR/<tag>/{dr,skin,ecg}_meta.npz) so every teacher
is scored on exactly the same items as the students. Gold labels are only written to the CSV for evaluation.
MedGemma is a SPECIALIST CONTRAST (trained on labelled fundus/dermoscopy data) - never a zero-label teacher.
"""
from __future__ import annotations
import os, sys, time, argparse
import numpy as np

DIGITS = ["0", "1", "2", "3", "4"]
# Fallback for answers that name the lesion instead of the codebook abbreviation (e.g. "Melanocytic nevus").
# Used ONLY when the paper's parser (skin_vlm_teacher.parse_cls) returns -1, so already-parsed answers never change.
# Order matters: "actinic keratosis" before generic "keratosis"; "melanoma" before "melanocytic nevus".
SKIN_SYNONYMS = [(0, ["actinic keratos", "bowen", "intraepithelial carcinoma", "in situ"]), (1, ["basal cell"]),
                 (4, ["melanoma"]), (3, ["dermatofibroma"]),
                 (6, ["vascular", "angioma", "angiokeratoma", "pyogenic granuloma", "hemorrhage", "haemorrhage"]),
                 (2, ["seborrh", "lentigo", "lichen planus", "benign keratos", "keratosis"]),
                 (5, ["nevus", "naevus", "nevi", "naevi", "mole"])]


SKIN_ABBR = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def parse_skin_strict(text):
    """Whole-word codebook abbreviation after 'CLASS:' (so 'Melanocytic nevus' is NOT read as 'mel'), else the
    lesion-name fallback. The paper's parse_cls matched substrings ('mel' in 'melanocytic')."""
    import re
    m = re.search(r"CLASS:\s*(.*)", text, re.S)
    s = (m.group(1) if m else text).lower()
    w = re.search(r"\b(akiec|bcc|bkl|df|mel|nv|vasc)\b", s)
    return SKIN_ABBR.index(w.group(1)) if w else parse_skin_fallback(s)


def parse_skin_fallback(text):
    t = text.lower()
    for c, keys in SKIN_SYNONYMS:
        if any(k in t for k in keys):
            return c
    return -1


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def items(task, tag):
    from bench_common import bench_dir
    d = os.path.join(bench_dir(), tag)
    if task == "ecg":
        import pandas as pd
        M = np.load(os.path.join(d, "ecg_meta.npz"), allow_pickle=True)
        ev = pd.read_csv(os.path.join(d, "ecg_feats_verbal.csv"))
        m = dict(zip(ev.ecg_id, ev.ev))
        return M["ecg_id"], M["y"].astype(int), [m.get(i, "unavailable") for i in M["ecg_id"]]
    M = np.load(os.path.join(d, f"{task}_meta.npz"), allow_pickle=True)
    return M["ids"].astype(str), M["y"].astype(int), None


DR_LIKE, SKIN_LIKE = ("dr", "messidor", "idrid"), ("skin", "isic")
ECG_IMG_PROMPT = None


def ecg_img_prompt():
    from ecg_teacher import MANUAL
    return ("You are a cardiologist reading ONE standard 12-lead ECG printed on ECG paper (25 mm/s, 10 mm/mV; "
            "3x4 lead layout plus a lead-II rhythm strip). Assign the single best diagnostic superclass using the "
            "manual below.\n" + MANUAL + "\nMany screening ECGs are normal (NORM); do not over-call pathology. "
            "Reply with ONLY: CLASS: <one of NORM|MI|STTC|CD|HYP>")


def image_loader(task, hf_cache, px):
    from PIL import Image
    import io
    if task in ("messidor", "idrid", "isic", "ecgimg"):               # bench3 caches: <=1024 px copies written by prep
        from bench_common import bench_dir
        d = os.path.join(bench_dir(), os.environ.get("BENCH3_TAG", "full"), f"img_{task}")
        def load(i):
            p = os.path.join(d, f"{i}.png" if task == "ecgimg" else f"{i}.jpg")
            im = Image.open(p).convert("RGB"); im.thumbnail((px, px)); return im
        return load
    if task == "dr":
        root = os.environ.get("APTOS_DIR")
        if not root:
            from huggingface_hub import snapshot_download
            root = snapshot_download("RohanAi/Aptos-blindness-detection", repo_type="dataset",
                                     allow_patterns=["train_images/*"], cache_dir=hf_cache)
        def load(i):
            im = Image.open(os.path.join(root, "train_images", f"{i}.png")).convert("RGB"); im.thumbnail((px, px)); return im
        return load
    from bench2_prep import _ham_sources
    src, _, _ = _ham_sources(hf_cache)
    def load(i):
        s = src[i]
        im = Image.open(io.BytesIO(s) if isinstance(s, (bytes, bytearray)) else s).convert("RGB"); im.thumbnail((px, px))
        return im
    return load


class Engine:
    def __init__(self, model, text_only, dry):
        self.dry = dry
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained(model, trust_remote_code=True)
        kw = dict(model=model, dtype="float16" if "awq" in model.lower() else "bfloat16", gpu_memory_utilization=0.90, max_model_len=8192,
                  trust_remote_code=True, limit_mm_per_prompt={"image": 0 if text_only else 1})
        self.llm = LLM(**kw)

    def prompt(self, text, image, prefill):
        content = ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]
        p = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                          add_generation_prompt=True)
        return p + prefill


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["dr", "skin", "ecg", "messidor", "idrid", "isic", "ecgimg"])
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="full"); ap.add_argument("--img_px", type=int, default=768)
    ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--max_items", type=int, default=0)
    ap.add_argument("--hf_cache", default=os.environ.get("HF_BIG") or None)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    ids, y, texts = items(a.task, a.tag)
    if a.max_items:
        sel = np.random.default_rng(0).permutation(len(ids))[:a.max_items]; ids, y = ids[sel], y[sel]
        texts = [texts[i] for i in sel] if texts is not None else None
    os.environ["BENCH3_TAG"] = a.tag
    if a.task in DR_LIKE:
        from dr_vlm_teacher import PROMPT_NEUTRAL as PR, parse_grade as parse
        prefill, max_tok, K = "GRADE: ", 1, 5
    elif a.task == "ecgimg":
        from ecg_teacher import parse_cls as parse
        PR = ecg_img_prompt(); prefill, max_tok, K = "CLASS: ", 8, 5
    elif a.task in SKIN_LIKE:
        from skin_vlm_teacher import PROMPT as PR
        parse = parse_skin_strict
        prefill, max_tok, K = "CLASS: ", 16, 7
    else:
        from ecg_teacher import PROMPT as PR, parse_cls as parse
        prefill, max_tok, K = "CLASS: ", 8, 5
    log(f"[vlm2] task={a.task} model={a.model} items={len(ids)} px={a.img_px} dry={a.dry_run}")
    eng = Engine(a.model, a.task == "ecg", a.dry_run)
    load = image_loader(a.task, a.hf_cache, a.img_px) if (a.task != "ecg" and not a.dry_run) else None
    preds, soft, raw = [], [], []
    t0 = time.time()
    if a.dry_run:                                                     # plumbing test only (no model)
        preds = [0] * len(ids); soft = [np.full(5, 0.2)] * len(ids); raw = [""] * len(ids)
    else:
        from vllm import SamplingParams  # vlm2 env
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tok, logprobs=20 if a.task in DR_LIKE else None)
    with ThreadPoolExecutor(16) as pool:
      if not a.dry_run:
          for s in range(0, len(ids), a.chunk):
              if a.task == "ecg":
                  reqs = [{"prompt": eng.prompt(PR.format(ev=e), False, prefill)} for e in texts[s:s + a.chunk]]
              else:
                  ims = list(pool.map(load, ids[s:s + a.chunk]))
                  p = eng.prompt(PR, True, prefill)
                  reqs = [{"prompt": p, "multi_modal_data": {"image": im}} for im in ims]
              for o in eng.llm.generate(reqs, sp, use_tqdm=False):
                  out = o.outputs[0]; raw.append(out.text.strip().replace("\n", " ")[:80])
                  if a.task in DR_LIKE:
                      pr = np.zeros(5)
                      if out.logprobs:
                          for lp in out.logprobs[0].values():
                              tok = (lp.decoded_token or "").strip()
                              if tok in DIGITS:
                                  pr[int(tok)] += np.exp(lp.logprob)
                      if pr.sum() > 0:
                          pr = pr / pr.sum(); preds.append(int(pr.argmax())); soft.append(pr)
                      else:
                          g = parse(prefill + out.text); preds.append(g); soft.append(np.full(5, np.nan))
                  else:
                      g = parse(prefill + out.text)
                      preds.append(g)
              P = np.array(preds)
              log(f"  {len(preds)}/{len(ids)} ({time.time() - t0:.0f}s) dist {np.bincount(P[P >= 0], minlength=K)}")
    P = np.array(preds)
    idc = {"dr": "id_code", "skin": "image_id", "ecg": "ecg_id"}.get(a.task, "id")
    df = pd.DataFrame({idc: ids, "pseudo": P, "real": y, "raw": raw})
    if a.task in DR_LIKE:
        S = np.vstack(soft)
        for k in range(5):
            df[f"p{k}"] = S[:, k]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    from bench_common import all_metrics
    m = P >= 0
    log(f"[vlm2 | eval-only] {a.task} {a.model}: parsed {m.mean():.3f} | " +
        " ".join(f"{k} {v:.3f}" for k, v in all_metrics(y[m], P[m], K).items()) + f" -> {a.out}")


if __name__ == "__main__":
    main()
