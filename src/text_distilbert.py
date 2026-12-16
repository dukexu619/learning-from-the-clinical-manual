"""
text_distilbert.py - strong, CONSISTENT text student/ceiling (P2) with a validation-based, leakage-free
tuning protocol (P1).

Why: the TF-IDF+LR text ceiling is weak (e.g. PubMed 0.79), so "% of ceiling" for text is not comparable
to the neural ceilings used for image/sleep. Here the student AND the supervised ceiling are the same small
fine-tuned transformer (DistilBERT), matching the "small neural deployable student" used elsewhere.

Protocol (P1), identical for every arm, no test peeking:
  * a validation split is carved from the TRAIN POOL (test is never touched);
  * model selection = best epoch on validation (pseudo-labelled val for the zero-label/ours arms, which have
    no gold; gold val for the supervised ceiling);
  * one fixed HP set per run, applied identically to baseline and ours; sweep --lr to show robustness.
Metrics: accuracy AND macro-F1 (uniform secondary metric across the paper).

Aligns to the existing teacher pseudo-labels via the CSV 'idx' column (same as text_student.py / pubmed_student.py).

Usage (GPU):
  python src/deep/text_distilbert.py --task banking --pseudo runs/text/llm72b_pseudo.csv --lr 3e-5
  python src/deep/text_distilbert.py --task pubmed  --pseudo runs/text/pubmed_llm72b_pseudo.csv --lr 3e-5
"""
from __future__ import annotations
import argparse, os
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

ROLES = ["BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS"]


def load_task(task, root=None):
    from datasets import load_dataset
    if task == "medabs":                         # Medical-Abstracts-TC-Corpus (5 disease classes)
        import pandas as pd
        def ld(sp):
            df = pd.read_csv(os.path.join(root, f"medical_tc_{sp}.csv"))
            tc = next(c for c in ["medical_abstract", "abstract", "text"] if c in df.columns)
            lc = next(c for c in ["condition_label", "label", "target"] if c in df.columns)
            return df[tc].astype(str).tolist(), df[lc].to_numpy().astype(int) - 1
        tr_text_all, _ = ld("train"); te_text, te_y = ld("test")
        names = ["neoplasms", "digestive", "nervous", "cardiovascular", "general_pathological"]
        return tr_text_all, te_text, te_y, names
    if task == "banking":
        ds = load_dataset("mteb/banking77")
        tcol = "text"
        def labs(split):
            id2n = {int(i): t for i, t in zip(ds[split]["label"], ds[split]["label_text"])}
            names = [id2n[i] for i in range(max(id2n) + 1)]
            return list(ds[split][tcol]), np.array([int(i) for i in ds[split]["label"]]), names
        tr_text_all, _, names = labs("train"); te_text, te_y, _ = labs("test")
    else:  # pubmed -> map to ROLES order
        ds = load_dataset("pietrolesci/pubmed-200k-rct")
        def labs(split):
            cols = ds[split].column_names
            tc = next(c for c in ["text", "sentence"] if c in cols)
            lc = next(c for c in ["label", "target", "labels"] if c in cols)
            feat = ds[split].features[lc]
            if hasattr(feat, "names"):
                m = {i: next((k for k, r in enumerate(ROLES) if r.startswith(feat.names[i].upper()[:4])
                              or feat.names[i].upper().startswith(r[:4])), -1) for i in range(len(feat.names))}
                y = np.array([m[int(x)] for x in ds[split][lc]])
            else:
                y = np.array([next((k for k, r in enumerate(ROLES) if str(x).upper().startswith(r[:4])), -1) for x in ds[split][lc]])
            return list(ds[split][tc]), y
        tr_text_all, _ = labs("train"); te_text, te_y = labs("test")
        names = [r.title() for r in ROLES]
        m = te_y >= 0; te_text = [t for t, k in zip(te_text, m) if k]; te_y = te_y[m]
    return tr_text_all, te_text, te_y, names


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, y): self.enc, self.y = enc, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}; d["labels"] = int(self.y[i]); return d


def finetune(train_texts, train_y, val_texts, val_y, te_enc, te_y, tok, K, dev, lr, max_len, epochs=15, bs=32, patience=3):
    from transformers import AutoModelForSequenceClassification
    m = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=K).to(dev)
    tr_enc = tok(train_texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    va_enc = tok(val_texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    tl = torch.utils.data.DataLoader(DS(tr_enc, train_y), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    cnt = np.bincount(train_y, minlength=K).astype(float); cnt = np.maximum(cnt, 1.0)
    cw = torch.tensor((1.0 / cnt) / (1.0 / cnt).sum() * K, dtype=torch.float32, device=dev)
    def predict(enc):
        m.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(enc["input_ids"]), 128):
                b = {k: v[i:i+128].to(dev) for k, v in enc.items()}
                P.append(m(**b).logits.argmax(1).cpu().numpy())
        return np.concatenate(P)
    best_f1, best_state, bad = -1, None, 0
    for ep in range(epochs):
        m.train()
        for b in tl:
            y = b.pop("labels").to(dev); b = {k: v.to(dev) for k, v in b.items()}
            loss = nn.functional.cross_entropy(m(**b).logits, y, weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
        vf1 = f1_score(val_y, predict(va_enc), average="macro")   # model selection on VAL (never test)
        if vf1 > best_f1 + 1e-4:
            best_f1, best_state, bad = vf1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state)
    p = predict(te_enc)
    return accuracy_score(te_y, p), f1_score(te_y, p, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["banking", "pubmed", "medabs"])
    ap.add_argument("--data_root", default="/scratch-shared/%s/medabs" % os.environ.get("USER", ""))
    ap.add_argument("--pseudo", required=True)
    ap.add_argument("--Ns", default="0,200,1000")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--val_frac", type=float, default=0.1)
    args = ap.parse_args()
    import pandas as pd
    from transformers import AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    max_len = {"banking": 64, "pubmed": 128, "medabs": 256}[args.task]
    tr_text_all, te_text, te_y, names = load_task(args.task, args.data_root)
    K = len(names)
    df = pd.read_csv(args.pseudo); df = df[df["pseudo"] >= 0].reset_index(drop=True)
    pool_text = [tr_text_all[int(i)] for i in df["idx"]]
    pool_ps = df["pseudo"].to_numpy(); pool_gold = df["real"].to_numpy()
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    te_enc = tok(te_text, truncation=True, max_length=max_len, padding=True, return_tensors="pt")

    # fixed val split from the pool (test untouched)
    rng = np.random.default_rng(20240619); perm = rng.permutation(len(pool_text))
    nval = int(len(pool_text) * args.val_frac); vidx, pidx = perm[:nval], perm[nval:]
    ptxt = [pool_text[i] for i in pidx]; vtxt = [pool_text[i] for i in vidx]
    print(f"[{args.task}] pool {len(pool_text)} (train {len(pidx)}/val {len(vidx)}) | test {len(te_y)} | "
          f"{K} classes | lr {args.lr} | teacher acc(train) {accuracy_score(pool_gold, pool_ps):.3f}", flush=True)

    # zero-label student: train on pseudo, model-select on PSEUDO val
    k_acc, k_f1 = finetune(ptxt, pool_ps[pidx], vtxt, pool_ps[vidx], te_enc, te_y, tok, K, dev, args.lr, max_len)
    # supervised ceiling: train on gold, model-select on GOLD val
    c_acc, c_f1 = finetune(ptxt, pool_gold[pidx], vtxt, pool_gold[vidx], te_enc, te_y, tok, K, dev, args.lr, max_len)
    print(f"[{args.task}] DistilBERT  zero-label acc={k_acc:.3f} f1={k_f1:.3f} | ceiling acc={c_acc:.3f} f1={c_f1:.3f} "
          f"| %ceil(acc)={100*k_acc/c_acc:.0f}", flush=True)

    seeds = [int(x) for x in args.seeds.split(",")]
    print(f"\n  N | baseline acc(f1) | ours acc(f1)   [mean over {len(seeds)} seeds]")
    for N in [int(x) for x in args.Ns.split(",")]:
        if N == 0:
            continue
        ba, oa = [], []
        for sd in seeds:
            r = np.random.default_rng(sd); pick = r.choice(len(pidx), min(N, len(pidx)), replace=False)
            gtxt = [ptxt[i] for i in pick]; gy = pool_gold[pidx][pick]
            b = finetune(gtxt, gy, vtxt, pool_gold[vidx], te_enc, te_y, tok, K, dev, args.lr, max_len, epochs=20)
            # ours: pseudo pool + N gold (gold upsampled 5x), select on pseudo val
            oy = np.concatenate([pool_ps[pidx], np.repeat(gy, 5)])
            otxt = ptxt + [t for t in gtxt for _ in range(5)]
            o = finetune(otxt, oy, vtxt, pool_ps[vidx], te_enc, te_y, tok, K, dev, args.lr, max_len)
            ba.append(b); oa.append(o)
        ba = np.array(ba); oa = np.array(oa)
        print(f"  {N:>4d} | {ba[:,0].mean():.3f}({ba[:,1].mean():.3f}) | {oa[:,0].mean():.3f}({oa[:,1].mean():.3f})", flush=True)


if __name__ == "__main__":
    main()
