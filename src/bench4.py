"""Matched comparisons: sleep-teacher channels, prompt content and label budgets.

Reads the caches of the earlier stages and writes only below BENCH4_OUT."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import bench_common as B
from bench2_run import Rows

D = Path(B.bench_dir()) / "full"
R = Path(os.environ.get("BENCH_RESULTS2", Path.home() / "manual-benchmark/runs/bench2")) / "full"
O = Path(os.environ.get("BENCH4_OUT", Path.home() / "manual-benchmark/runs/bench4/full"))
SEEDS = range(5)
TASKS = ("sleep", "dr", "skin", "budget")
ARMS = {"sleep": ("eeg", "eog"), "dr": ("names",), "skin": ("names",), "budget": ("random",)}
MODEL = "Qwen/Qwen3-VL-32B-Instruct-FP8"
PX = {"dr": 768, "skin": 450}
CHUNK = 256
FIT_SOURCES = ("bench4.py", "bench_common.py", "bench2_run.py")
TEACHER_SOURCES = ("vlm2_teacher.py", "dr_vlm_teacher.py", "skin_vlm_teacher.py", "bench2_prep.py")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def meta(t):
    with np.load(D / (t + "_meta.npz"), allow_pickle=True) as f:
        return dict(f)


def atomic(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, **data)
    tmp.replace(path)


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            require(not part.dtype.hasobject, "unstable array type")
            h.update(str((part.shape, part.dtype)).encode())
            h.update(np.ascontiguousarray(part).tobytes())
        else:
            h.update(str(part).encode())
        h.update(b"\0")
    return h.hexdigest()


def old(t, teacher, n=0, regime="zl", loss="ce", arm=None):
    arm = arm or ("cnx_512" if t in PX else "cnn")
    return [R / "preds" / f"{t}__{arm}__{regime}__{teacher}__{loss}__N{n}__s{s}.npy" for s in SEEDS]


def probs(a, n, k):
    require(a.shape == (n, k) and np.isfinite(a).all() and a.min() >= 0
            and np.allclose(a.sum(1, dtype=float), 1, atol=.003), f"invalid probabilities {a.shape}, expected {(n,k)}")
    return a


def previous(paths, n, k):
    return np.stack([probs(np.load(p), n, k) for p in paths])


def manual_labels(t, m, teacher="qwen3vl"):
    path = R / "vlm2" / f"{t}_{teacher}.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = next(x for x in ("id_code", "image_id", "id") if x in rows[0])
    table = {r[key]: r for r in rows}
    ids = m["ids"].astype(str)
    require(len(table) == len(rows) == len(ids) == len(set(ids)) and set(table) == set(ids),
            f"missing/duplicate teacher IDs: {path}")
    require(np.array_equal([int(table[i]["real"]) for i in ids], m["y"]), f"reference mismatch: {path}")
    labels = np.array([int(table[i]["pseudo"]) for i in ids])
    require(labels.min() >= -1 and labels.max() < (7 if t in ("isic", "skin") else 5), "invalid class")
    return labels


def prompts(t):
    if t == "dr":
        from dr_vlm_teacher import PROMPT_NEUTRAL as original, ICDR as definitions
        names = ("0 = No DR. 1 = Mild non-proliferative DR (NPDR). 2 = Moderate NPDR. "
                 "3 = Severe NPDR. 4 = Proliferative DR.")
    else:
        from skin_vlm_teacher import PROMPT as original, MANUAL as definitions
        names = ("nv = melanocytic nevus (benign mole). mel = melanoma (malignant). "
                 "bcc = basal cell carcinoma. akiec = actinic keratosis / intraepidermal carcinoma. "
                 "bkl = benign keratosis (seborrheic keratosis, solar lentigo, lichen-planus-like keratosis). "
                 "df = dermatofibroma. vasc = vascular lesion (angioma, hemorrhage).")
    require(original.count(definitions) == 1, "manual prompt changed")
    return original, original.replace(definitions, names)


def random_subset(pool, seed, n):
    require(n <= len(pool), "budget exceeds pool")
    return np.sort(np.random.default_rng(40000 + seed).permutation(pool)[:n])


def check_split(t, m):
    g = m["subj" if t == "sleep" else "groups"]
    y, split = m["y"], m["split"]
    pool, test = [np.flatnonzero(split == i) for i in (0, 1)]
    require(len(g) == len(y) == len(split) == len(pool)+len(test) and len(pool) and len(test)
            and not np.intersect1d(g[pool], g[test]).size, f"invalid split: {t}")
    require(y.min() >= 0 and y.max() < B.NUM_CLASSES[t], "reference out of range")
    if t == "sleep":
        require(len(set(m["subj_names"])) == len(m["subj_names"]) == 270 and
                np.all(np.diff(g.astype(int)) >= 0) and np.array_equal(np.unique(g[pool]), np.arange(135))
                and np.array_equal(np.unique(g[test]), np.arange(135,270)), "expected 135/135 MESA subjects")
    else:
        require(len(y) == {"dr":3662, "skin":10015}[t], "unexpected image count")
    return pool, test


def newfile(task, arm, seed):
    return O / task / f"{arm}_{seed}.npz"


def fields(arm):
    return ("gold20", "gold100", "tuned20", "tuned100", "base") if arm == "random" else ("p",)


class Study:
    def __init__(self, task):
        self.task = task
        t = self.t = "dr" if task == "budget" else task
        self.m = m = meta(t)
        self.pool, self.test = check_split(t, m)
        self.k = B.NUM_CLASSES[t]
        self.data = D / ("sleep_x.npy" if t == "sleep" else f"{t}_img.npy")
        if t == "sleep":
            z = meta("sleep3")
            self.labels = {a: z[f"pseudo_mm_{a}_hmm"].astype(int) for a in ("eeg","eog","eogemg")}
            ref, expected = "mm", .376
            identity = (m["subj"], m["subj_names"].astype(str))
        else:
            self.labels = {"manual": manual_labels(t, m)}
            ref, expected = "qwen3vl", {"dr":.836, "skin":.358}[t]
            identity = (m["groups"], m["ids"].astype(str))
        self.base = previous(old(t, ref), len(self.test), self.k)
        for a, p in self.labels.items():
            require(p.shape == m["y"].shape and p.min() >= 0 and p.max() < self.k, f"bad labels {a}")
        # Agreement with the earlier run of the reference condition.
        score = B.cohen_kappa if t == "sleep" else getattr(B, B.PRIMARY[t])
        y = m["y"][self.test].astype(int)
        actual = np.mean([score(y, p.argmax(1), self.k) for p in self.base])
        require(abs(actual-expected) < .001, f"historical {ref} anchor mismatch: {actual:.5f} vs {expected}")
        expected_t = {"eeg":.222,"eog":.292,"eogemg":.324,"manual":.820 if t=="dr" else .318}
        for a, p in self.labels.items():
            require(abs(score(y,p[self.test],self.k)-expected_t[a]) < .001, f"historical teacher mismatch: {a}")
        sources = FIT_SOURCES + (TEACHER_SOURCES if task in PX else ())
        revision = [(name, hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest())
                    for name in sources]
        self.sig = digest(task, revision, *identity, m["split"], m["y"], *self.labels.values(),
                          B.PROTO[t], B.LR, B.EMA_DECAY, B.LABEL_SMOOTH, B.WD, B.STAGE2_LR_MULT,
                          *([MODEL, PX[t], prompts(t)] if task in PX else []))

    def chunks(self):
        for start in range(0, len(self.m["y"]), CHUNK):
            stop = min(start+CHUNK, len(self.m["y"]))
            yield O / self.task / "teacher" / f"{start:05d}.npz", start, stop

    def predicted(self, partial=False):
        result = np.full(len(self.m["y"]), -2, int)
        for path, i, j in self.chunks():
            if partial and not path.exists():
                continue
            with np.load(path) as z:
                p = z["labels"]
                require(str(z["sig"]) == self.sig and p.shape == (j-i,) and p.min() >= -1 and p.max() < self.k
                        and np.array_equal(z["ids"], self.m["ids"][i:j].astype(str)), f"stale teacher: {path}")
                result[i:j] = p
        return result

    def read(self, arm, seed):
        path = newfile(self.task, arm, seed)
        with np.load(path) as z:
            require(str(z["sig"]) == self.sig and int(z["seed"]) == seed and str(z["arm"]) == arm,
                    f"stale result: {path}")
            if arm == "names":
                require(str(z["teacher"]) == digest(self.predicted()), f"changed teacher: {path}")
            return {key: probs(z[key], len(self.test), self.k) for key in fields(arm)}

    def todo(self):
        pending = []
        for a in ARMS[self.task]:
            for seed in SEEDS:
                if newfile(self.task,a,seed).exists():
                    self.read(a,seed)
                else:
                    pending.append((a,seed))
        return pending

    def preflight(self):
        pending = self.todo()
        if not pending:
            return "DONE"
        X = np.load(self.data, mmap_mode="r")
        shape = (6000,) if self.t == "sleep" else (512,512,3)
        require(X.shape == (len(self.m["y"]),*shape), f"input shape mismatch: {self.data}")
        count = 0
        if self.t in PX:
            weights = list((Path(os.environ["TORCH_HOME"])/"hub/checkpoints").glob("convnext_tiny-*.pth"))
            require(any(p.stat().st_size > 100_000_000 for p in weights), "missing cached ConvNeXt-T weights")
        if self.task in PX:
            p = self.predicted(partial=True)
            count = int((p == -2).sum())
            if count:
                check_vlm(self.t)
            else:
                require((p[self.pool] >= 0).all(), "unparsed training cases: collect coverage, review matched pool first")
        return f"READY {len(pending)} seed units, {len(pending)*(5 if self.task=='budget' else 1)} fits, {count} new images"


def check_vlm(t):
    require((Path(os.environ["VLM2_ENV"])/"bin/python").is_file(), "missing vlm2 env")
    hf = Path(os.environ["HF_BIG"])
    root = hf / ("models--" + MODEL.replace("/","--"))
    snap = root / "snapshots" / (root/"refs/main").read_text().strip()
    index = json.loads((snap/"model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()) | {"config.json", "tokenizer.json", "preprocessor_config.json"}:
        require((snap/name).is_file() and (snap/name).stat().st_size, f"missing model file: {name}")
    if t == "dr":
        paths = [Path(os.environ["APTOS_DIR"])] if os.environ.get("APTOS_DIR") else list(
            hf.glob("datasets--RohanAi--Aptos-blindness-detection/snapshots/*"))
        require(any((p/"train_images").is_dir() for p in paths), "missing original APTOS cache")
    else:
        roots = [Path(os.environ.get("HAM",".")), Path.home()/"data/ham10000", hf.parent/"ham10000"]
        require(any((r/"HAM10000_metadata.csv").is_file() for r in roots) or
                any(hf.glob("datasets--marmal88--skin_cancer/snapshots/**/*.parquet")), "missing original HAM cache")


def teacher(study):
    """Checkpoint name-only inference by input block. Reuse the published manual predictions."""
    from vlm2_teacher import Engine, image_loader, parse_skin_strict, DIGITS
    from dr_vlm_teacher import parse_grade
    from vllm import SamplingParams
    from concurrent.futures import ThreadPoolExecutor
    t = study.t
    if not (study.predicted(True) == -2).any():
        return
    loader = image_loader(t, os.environ["HF_BIG"], PX[t])
    ids = study.m["ids"].astype(str)
    loader(ids[0])
    loader(ids[-1])
    engine = Engine(MODEL, False, False)
    prefix = "GRADE: " if t == "dr" else "CLASS: "
    sp = SamplingParams(n=1, temperature=0., max_tokens=1 if t=="dr" else 16,
                        logprobs=20 if t=="dr" else None)
    full, names = prompts(t)

    def decode(o):
        if t == "skin":
            return parse_skin_strict(prefix + o.text)
        pr = np.zeros(5)
        if o.logprobs:
            for lp in o.logprobs[0].values():
                tok = (lp.decoded_token or "").strip()
                if tok in DIGITS:
                    pr[int(tok)] += np.exp(lp.logprob)
        return int(pr.argmax()) if pr.sum() else parse_grade(prefix + o.text)

    with ThreadPoolExecutor(12) as pool:
        def infer(text, ix):
            prompt = engine.prompt(text, True, prefix)
            requests = [{"prompt":prompt,"multi_modal_data":{"image":im}} for im in pool.map(loader, ids[ix])]
            outputs = [z.outputs[0] for z in engine.llm.generate(requests, sp, use_tqdm=False)]
            require(len(outputs) == len(ix), "short teacher batch")
            return np.array([decode(o) for o in outputs]), np.array([o.text[:100] for o in outputs])

        # The complete-criteria prompt has to reproduce its labels on a fixed set of training images.
        ix = np.random.default_rng(42).choice(study.pool, 32, replace=False)
        replay, _ = infer(full, ix)
        mismatch = int((replay != study.labels["manual"][ix]).sum())
        print(f"manual replay disagreement {mismatch}/32", flush=True)
        require(mismatch <= 1, "manual replay drift, check model, images and prompt before proceeding")
        for path, i, j in study.chunks():
            if path.exists():
                continue
            labels, raw = infer(names, np.arange(i,j))
            atomic(path, sig=study.sig, labels=labels, ids=ids[i:j], raw=raw, replay_errors=mismatch,
                   prompt=names, manual=full, model=MODEL, px=PX[t])
            print(f"{t} committed {j}/{len(ids)}", flush=True)


def fit_seed(study, X, arm, seed, device="cuda"):
    import torch
    t = study.t
    model_type = "cnn" if t == "sleep" else "cnx_512"
    def train(idx, labels, base=None):
        stage2 = base is not None
        if not stage2:
            torch.manual_seed(seed)
            np.random.seed(seed)
        m = copy.deepcopy(base) if stage2 else B.build_model(t, model_type, device=device)
        return B.fit(m, model_type, t, Rows(X, idx), labels[idx], B.n_steps(len(idx),t,stage2),
                     seed+1000 if stage2 else seed, device, lr_mult=B.STAGE2_LR_MULT if stage2 else 1.)
    def predict(model):
        a = B.predict_proba(model, model_type, t, Rows(X,study.test), device).astype(np.float16)
        return probs(a, len(study.test), study.k)

    started = time.monotonic()
    out = {}
    if arm == "random":
        # The earlier runs stored no weights, so this seed is trained again before fine-tuning.
        base = train(study.pool, study.labels["manual"])
        out["base"] = predict(base)
        for n in (20,100):
            idx = random_subset(study.pool,seed,n)
            out[f"idx{n}"] = idx
            out[f"tuned{n}"] = predict(train(idx, study.m["y"], base))
            out[f"gold{n}"] = predict(train(idx, study.m["y"]))
    else:
        labels = study.predicted() if arm=="names" else study.labels[arm]
        require((labels[study.pool] >= 0).all(), "unparsed training labels, collect coverage first")
        out["teacher"] = digest(labels)
        out["p"] = predict(train(study.pool, labels))
    atomic(newfile(study.task,arm,seed), sig=study.sig, arm=arm, seed=seed, **out,
           time_s=time.monotonic()-started, torch_version=str(torch.__version__), numpy_version=np.__version__)
    print(f"committed {study.task} {arm} s{seed} in {time.monotonic()-started:.1f}s", flush=True)


def train_pending(study):
    import torch
    require(torch.cuda.is_available(), "no CUDA device")
    pending = study.todo()
    if not pending:
        return
    if study.task in PX:
        require((study.predicted()[study.pool] >= 0).all(), "unparsed training labels, collect coverage first")
    X = np.load(study.data)
    for arm, seed in pending:
        fit_seed(study, X, arm, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("check","need","infer","fit"))
    parser.add_argument("task", nargs="?", choices=TASKS)
    args = parser.parse_args()
    require(not os.getenv("BENCH_BS_OVERRIDE"), "unset BENCH_BS_OVERRIDE for production")
    if args.mode == "check":
        for task in TASKS:
            try:
                print(task, Study(task).preflight())
            except Exception as e:
                print(task,"BLOCKED",type(e).__name__,e)
        for t in ("ecg","ecg2","ecg3","messidor","idrid","isic","chapman"):
            print(t, "metadata present" if (D/f"{t}_meta.npz").is_file() else "missing metadata")
        print("Test predictions:", len(list((R/"preds").glob("*.npy"))),
              "External:",len(list((R/"ext").glob("*.npy"))))
        return
    require(args.task, "task required")
    s = Study(args.task)
    if args.mode == "need":
        state = s.preflight()
        print(state)
        if state == "DONE":
            raise SystemExit(10)
        if args.task in PX and (s.predicted(True) == -2).any():
            raise SystemExit(11)
        return
    require(os.getenv("SLURM_JOB_ID"), "submit with submit_bench4.sh")
    if args.mode == "infer":
        teacher(s)
    else:
        train_pending(s)


if __name__ == "__main__":
    main()
