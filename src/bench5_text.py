"""bench5_text.py - clinical-text benchmark: teacher and students scored on the same held-out test split.

  check     inputs present and consistent (CPU, no model)
  teacher   language-model teacher on each test split; replays cached pool labels first
  student   DistilBERT students, five seeds: zero-label (teacher labels) and supervised (reference labels)
  collect   scores, seed s.d. and paired bootstrap by abstract -> SUMMARY5.md, summary5.json

Tasks
  pubmed        PubMed 200k RCT: 15,000-sentence training pool, full test split
  medabs        Medical-Abstracts: official training and test splits
  medabs_clean  Medical-Abstracts without texts that carry more than one label

Paths come from the environment (slurm/bench5_env.sh): BENCH5_OUT, TEXT_DATA, PUBMED_PSEUDO, MEDABS_PSEUDO.
Finished outputs are reused, so an interrupted job can be resubmitted.
"""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import medabs_teacher as MA
import pubmed_rct_teacher as PM

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("BENCH5_OUT", "runs/bench5"))
DATA = Path(os.environ.get("TEXT_DATA", "data/text"))
MODEL = os.environ.get("TEXT_TEACHER", "Qwen/Qwen2.5-72B-Instruct-AWQ")
SEEDS = (0, 1, 2, 3, 4)
ARMS = ("zero", "sup")
K, NBOOT, SPLIT_SEED, POOL_N, LR = 5, 2000, 20240619, 15000, 3e-5
TASKS = {"pubmed": dict(src="pubmed", metric="accuracy", max_len=128),
         "medabs": dict(src="medabs", metric="macro-F1", max_len=256),
         "medabs_clean": dict(src="medabs", metric="macro-F1", max_len=256)}


# --- data
def norm(texts):
    return [" ".join(str(t).lower().split()) for t in texts]


def load_split(src, split):
    """Texts and labels 0..4 in the class order of the teacher prompt."""
    if src == "medabs":
        return MA.load_split(str(DATA), split)
    df = pd.read_parquet(DATA / f"pubmed200k_{split}.parquet")
    names = ["BACKGROUND", "CONCLUSIONS", "METHODS", "OBJECTIVE", "RESULTS"]        # order in the source file
    lut = np.array([PM.ROLES.index(n) for n in names])
    return df["text"].tolist(), lut[df["labels"].to_numpy()]


def pool_index(src, n):
    return np.random.default_rng(0).permutation(n)[:POOL_N] if src == "pubmed" else np.arange(n)


def multi_label_texts():
    """Medical-Abstracts texts listed under more than one category in the two official files together."""
    parts = [load_split("medabs", s) for s in ("train", "test")]
    df = pd.DataFrame({"t": norm(parts[0][0]) + norm(parts[1][0]), "y": np.concatenate([p[1] for p in parts])})
    n = df.groupby("t")["y"].nunique()
    return set(n[n > 1].index)


def test_groups(src, texts):
    if src == "medabs":
        return pd.factorize(pd.Series(norm(texts)))[0]
    sizes = np.loadtxt(HERE / "pubmed200k_test_abstract_sizes.txt", dtype=int)      # sentences per abstract, in order
    if sizes.sum() != len(texts):
        raise ValueError(f"test split has {len(texts)} sentences, expected {sizes.sum()}")
    return np.repeat(np.arange(len(sizes)), sizes)


def pool_labels(src):
    """Cached teacher labels of the training pool: frame with idx, pseudo, real."""
    own = OUT / f"pool_{src}.csv"
    path = own if own.exists() else Path(os.environ.get(f"{src.upper()}_PSEUDO", str(own)))
    return pd.read_csv(path) if path.exists() else None


def load_task(task):
    src = TASKS[task]["src"]
    tr_x, tr_y = load_split(src, "train"); te_x, te_y = load_split(src, "test")
    groups = test_groups(src, te_x)
    ps = pool_labels(src)
    if ps is None:
        raise FileNotFoundError(f"no pool labels for {src}: run the teacher stage first")
    if not np.array_equal(ps["real"].to_numpy(), tr_y[ps["idx"].to_numpy()]):
        raise ValueError(f"{src}: cached pool labels do not line up with the training split")
    ps = ps[ps["pseudo"] >= 0]
    keep = np.ones(len(te_x), bool)
    if task == "medabs_clean":
        bad = multi_label_texts()
        t = np.array(norm(tr_x), dtype=object)
        ok = np.array([x not in bad for x in t]) & ~pd.Series(t).duplicated().to_numpy()
        ps = ps[ok[ps["idx"].to_numpy()]]
        s = pd.Series(norm(te_x))
        keep = (~s.isin(bad) & ~s.duplicated()).to_numpy()
    idx = ps["idx"].to_numpy()
    return dict(pool_x=[tr_x[i] for i in idx], pool_teacher=ps["pseudo"].to_numpy(), pool_ref=tr_y[idx],
                test_x=[x for x, k in zip(te_x, keep) if k], test_y=te_y[keep], groups=groups[keep], keep=keep)


def val_split(n, frac=0.1):
    perm = np.random.default_rng(SPLIT_SEED).permutation(n); nv = int(n * frac)
    return perm[nv:], perm[:nv]


# --- teacher
class Teacher:
    def __init__(self, dry=False):
        self.dry = dry
        if dry:
            return
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.llm = LLM(model=MODEL, dtype="bfloat16", gpu_memory_utilization=0.92, max_model_len=4096,
                       quantization="awq" if "awq" in MODEL.lower() else None, enforce_eager=True)

    def __call__(self, src, texts):
        prompts = [prompt(src, t) for t in texts]
        if self.dry:
            return [dry_answer(src, t) for t in texts]
        from vllm import SamplingParams
        chat = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                             add_generation_prompt=True) for p in prompts]
        sp = SamplingParams(max_tokens=8 if src == "pubmed" else 12, temperature=0.0)
        return [o.outputs[0].text for o in self.llm.generate(chat, sp)]


def prompt(src, text):
    return PM.PROMPT.format(msg=text) if src == "pubmed" else MA.PROMPT.format(text=text[:2000])


def parse(src, answer):
    if src == "pubmed":
        return PM.parse_role(answer, {r: i for i, r in enumerate(PM.ROLES)})
    return MA.parse_cls(answer)


def dry_answer(src, text):
    k = int(hashlib.sha1(text.encode()).hexdigest(), 16) % K
    return f"LABEL: {PM.ROLES[k]}" if src == "pubmed" else f"CLASS: {MA.CLASSES[k]}"


def run_teacher(dry=False, limit=0, max_mismatch=2):
    OUT.mkdir(parents=True, exist_ok=True)
    llm = None
    for src in ("pubmed", "medabs"):
        dest = OUT / f"teacher_{src}.csv"
        have_pool = pool_labels(src) is not None
        if dest.exists() and have_pool:
            print(f"[teacher] {src}: done"); continue
        llm = llm or Teacher(dry)
        tr_x, tr_y = load_split(src, "train")
        if not have_pool:
            idx = pool_index(src, len(tr_x))[:limit or None]
            ans = llm(src, [tr_x[i] for i in idx])
            write_csv(OUT / f"pool_{src}.csv", dict(idx=idx, pseudo=[parse(src, a) for a in ans], real=tr_y[idx]))
        elif not dry:
            ps = pool_labels(src).iloc[:64]
            again = np.array([parse(src, a) for a in llm(src, [tr_x[i] for i in ps["idx"]])])
            bad = int((again != ps["pseudo"].to_numpy()).sum())
            print(f"[teacher] {src}: replay of 64 cached pool labels, {bad} differ", flush=True)
            if bad > max_mismatch:
                raise SystemExit(f"{src}: teacher does not reproduce its cached labels; stop")
        te_x, te_y = load_split(src, "test")
        ans = llm(src, te_x)
        pred = np.array([parse(src, a) for a in ans])
        write_csv(dest, dict(idx=np.arange(len(te_x)), pseudo=pred, real=te_y, answer=ans))
        print(f"[teacher] {src}: {len(pred)} test items, {np.mean(pred < 0):.4f} unparsed", flush=True)


def write_csv(path, cols):
    tmp = path.with_suffix(".tmp"); pd.DataFrame(cols).to_csv(tmp, index=False); os.replace(tmp, path)


# --- students
def run_students(tasks, seeds=SEEDS, limit=0, epochs=15):
    import torch
    import text_distilbert as TD
    from transformers import AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(TD.BASE)
    for task in tasks:
        todo = [(a, s) for a in ARMS for s in seeds if not (OUT / task / f"{a}_s{s}.npy").exists()]
        if not todo:
            print(f"[student] {task}: done"); continue
        d = load_task(task); L = TASKS[task]["max_len"]
        (OUT / task).mkdir(parents=True, exist_ok=True)
        tr, va = val_split(len(d["pool_x"]))
        if limit:
            tr, va = tr[:limit], va[:max(limit // 4, 8)]
        enc = tok(d["test_x"], truncation=True, max_length=L, padding=True, return_tensors="pt")
        X = lambda ix: [d["pool_x"][i] for i in ix]
        print(f"[student] {task}: train {len(tr)}, validation {len(va)}, test {len(d['test_y'])}", flush=True)
        for arm, seed in todo:
            y = d["pool_teacher"] if arm == "zero" else d["pool_ref"]
            p = TD.finetune(X(tr), y[tr], X(va), y[va], enc, d["test_y"], tok, K, dev, LR, L, epochs=epochs,
                            seed=seed, return_pred=True)
            tmp = OUT / task / f".{arm}_s{seed}.npy"; np.save(tmp, p.astype(np.int8))
            os.replace(tmp, OUT / task / f"{arm}_s{seed}.npy")
            print(f"[student] {task} {arm} seed {seed}: {TASKS[task]['metric']} "
                  f"{score(conf(d['test_y'], p), TASKS[task]['metric']):.4f}", flush=True)


# --- statistics
def conf(y, p, groups=None):
    """Confusion counts [reference, prediction]; column K holds unparsed answers. One matrix per group if given."""
    p = np.where(np.asarray(p) < 0, K, p).astype(int); y = np.asarray(y).astype(int)
    g = np.zeros(len(y), int) if groups is None else groups
    c = np.zeros((g.max() + 1, K, K + 1)); np.add.at(c, (g, y, p), 1)
    return c[0] if groups is None else c


def score(c, metric):
    """Accuracy or macro-F1 from confusion counts of shape [..., K, K+1]; unparsed answers count as errors."""
    tp = np.einsum("...ii->...i", c[..., :K])
    if metric == "accuracy":
        return tp.sum(-1) / c.sum((-1, -2))
    den = c.sum(-1) + c[..., :K].sum(-2)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean(-1)


def bootstrap(per_group, metric, nboot=NBOOT, seed=0):
    """per_group: {name: [runs, groups, K, K+1]} -> {name: nboot run-averaged scores} on shared resamples."""
    g = next(iter(per_group.values())).shape[1]
    w = np.random.default_rng(seed).multinomial(g, np.full(g, 1 / g), size=nboot).astype(float)
    return {n: np.mean([score((w @ r.reshape(g, -1)).reshape(nboot, K, K + 1), metric) for r in c], 0)
            for n, c in per_group.items()}


def collect(nboot=NBOOT, seeds=SEEDS):
    res = {}
    for task, cfg in TASKS.items():
        d = load_task(task); m = cfg["metric"]; y = d["test_y"]
        t = pd.read_csv(OUT / f"teacher_{cfg['src']}.csv")
        runs = {"teacher": [t["pseudo"].to_numpy()[d["keep"]]]}
        for a in ARMS:
            runs[a] = [np.load(OUT / task / f"{a}_s{s}.npy") for s in seeds]
        gid = pd.factorize(d["groups"])[0]
        s = {n: np.array([score(conf(y, p), m) for p in r]) for n, r in runs.items()}
        b = bootstrap({n: np.stack([conf(y, p, gid) for p in r]) for n, r in runs.items()}, m, nboot)
        diff = lambda u, v: [float(s[u].mean() - s[v].mean()), *map(float, np.percentile(b[u] - b[v], [2.5, 97.5]))]
        res[task] = dict(metric=m, n_pool=len(d["pool_x"]), n_test=len(y), n_groups=int(gid.max() + 1),
                         seeds=list(seeds), teacher_pool=float(score(conf(d["pool_ref"], d["pool_teacher"]), m)),
                         unparsed_test=float(np.mean(runs["teacher"][0] < 0)),
                         scores={n: v.tolist() for n, v in s.items()}, mean={n: float(v.mean()) for n, v in s.items()},
                         sd={n: float(v.std(ddof=1)) if len(v) > 1 else 0.0 for n, v in s.items()},
                         zero_minus_teacher=diff("zero", "teacher"), zero_minus_sup=diff("zero", "sup"),
                         percent_of_supervised=float(100 * s["zero"].mean() / s["sup"].mean()))
    (OUT / "summary5.json").write_text(json.dumps(dict(teacher=MODEL, nboot=nboot, tasks=res), indent=1))
    ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# Text tasks on the held-out test split", "",
         f"Teacher {MODEL}, greedy decoding. Students: mean ± s.d. over {len(seeds)} seeds. Differences: paired "
         f"bootstrap over test abstracts, {nboot} resamples.", "",
         "| task | metric | pool | test (abstracts) | teacher, pool | teacher, test | zero-label | supervised | % | "
         "zero-label − teacher | zero-label − supervised |", "|" + "---|" * 11]
    for k, r in res.items():
        a, e = r["mean"], r["sd"]
        L.append(f"| {k} | {r['metric']} | {r['n_pool']} | {r['n_test']} ({r['n_groups']}) | {r['teacher_pool']:.3f} | "
                 f"{a['teacher']:.3f} | {a['zero']:.3f} ± {e['zero']:.3f} | {a['sup']:.3f} ± {e['sup']:.3f} | "
                 f"{r['percent_of_supervised']:.0f} | {ci(r['zero_minus_teacher'])} | {ci(r['zero_minus_sup'])} |")
    L += ["", "Unparsed teacher answers on the test split count as errors: " +
          ", ".join(f"{k} {100 * r['unparsed_test']:.2f}%" for k, r in res.items()) + "."]
    (OUT / "SUMMARY5.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


# --- checks
def check():
    ok = True
    for src in ("pubmed", "medabs"):
        try:
            tr, te = load_split(src, "train"), load_split(src, "test")
        except (FileNotFoundError, OSError) as e:
            print(f"[check] {src}: data missing ({e})"); ok = False; continue
        g = test_groups(src, te[0]); ps = pool_labels(src)
        msg = f"[check] {src}: train {len(tr[0])}, test {len(te[0])} from {g.max() + 1} abstracts"
        if ps is None:
            print(msg + ", pool labels missing (the teacher stage will create them)"); continue
        same = np.array_equal(ps["real"].to_numpy(), tr[1][ps["idx"].to_numpy()]); ok &= same
        m = "accuracy" if src == "pubmed" else "macro-F1"; v = ps[ps["pseudo"] >= 0]
        print(f"{msg}, pool labels {len(ps)} ({'aligned' if same else 'NOT ALIGNED'}), "
              f"teacher {m} on the training pool {score(conf(v['real'], v['pseudo']), m):.3f}")
    raise SystemExit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "teacher", "student", "collect"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--dry_run", action="store_true", help="hash-based answers instead of the language model")
    ap.add_argument("--limit", type=int, default=0, help="training items per fit (smoke test)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--nboot", type=int, default=NBOOT)
    a = ap.parse_args()
    if a.stage == "check":
        check()
    elif a.stage == "teacher":
        run_teacher(a.dry_run, a.limit)
    elif a.stage == "student":
        run_students(a.tasks, a.seeds, a.limit, a.epochs)
    else:
        collect(a.nboot, a.seeds)


if __name__ == "__main__":
    main()
