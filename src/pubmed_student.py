"""
pubmed_student.py - text arm #2 student (TF-IDF + logistic regression). Same recipe as text_student
but labels are mapped to the fixed ROLES order the teacher used, so train pseudo/real and test labels
are consistent. Zero-label + label-efficiency (baseline vs ours) + supervised ceiling. CPU, login node.
"""
import argparse
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROLES = ["BACKGROUND", "OBJECTIVE", "METHODS", "RESULTS", "CONCLUSIONS"]


def roles_labels(ds, split):
    cols = ds[split].column_names
    tcol = next(c for c in ["text", "sentence"] if c in cols)
    lcol = next(c for c in ["label", "target", "labels"] if c in cols)
    feat = ds[split].features[lcol]
    if hasattr(feat, "names"):
        nm = feat.names
        m = {i: next((k for k, r in enumerate(ROLES)
                      if r.startswith(nm[i].upper()[:4]) or nm[i].upper().startswith(r[:4])), -1)
             for i in range(len(nm))}
        y = np.array([m[int(x)] for x in ds[split][lcol]])
    else:
        y = np.array([next((k for k, r in enumerate(ROLES) if str(x).upper().startswith(r[:4])), -1)
                      for x in ds[split][lcol]])
    return list(ds[split][tcol]), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pietrolesci/pubmed-200k-rct")
    ap.add_argument("--pseudo", default="runs/text/pubmed_llm72b_pseudo.csv")
    ap.add_argument("--Ns", default="0,50,200,1000")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    import pandas as pd
    from datasets import load_dataset

    ds = load_dataset(args.dataset)
    tr_text_all, _ = roles_labels(ds, "train")
    te_text, te_real = roles_labels(ds, "test")
    keep = te_real >= 0
    te_text = [t for t, k in zip(te_text, keep) if k]; te_real = te_real[keep]

    df = pd.read_csv(args.pseudo); df = df[df["pseudo"] >= 0].reset_index(drop=True)
    tr_text = [tr_text_all[int(i)] for i in df["idx"]]
    tr_pseudo = df["pseudo"].to_numpy(); tr_real = df["real"].to_numpy()

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True).fit(tr_text + te_text)
    Xtr = vec.transform(tr_text); Xte = vec.transform(te_text)

    def LR():
        return LogisticRegression(max_iter=2000, C=10.0)

    print(f"[pubmed] train pool {len(tr_text)} / test {len(te_text)} | teacher acc(train) "
          f"{accuracy_score(tr_real, tr_pseudo):.3f}", flush=True)
    ceil = accuracy_score(te_real, LR().fit(Xtr, tr_real).predict(Xte))
    k0 = accuracy_score(te_real, LR().fit(Xtr, tr_pseudo).predict(Xte))
    print(f"[ref] supervised ceiling {ceil:.3f} | zero-label student {k0:.3f}", flush=True)

    seeds = [int(x) for x in args.seeds.split(",")]
    print(f"\n  N_labels | baseline(labels only) | ours(pseudo + N real)   [mean+/-std over {len(seeds)} seeds]")
    print(f"    {0:>5d}   |          n/a          |   {k0:.3f}            (pure teacher, seed-free)", flush=True)
    for N in [int(x) for x in args.Ns.split(",")]:
        if N == 0:
            continue
        bl, ou = [], []
        for sd in seeds:
            r = np.random.default_rng(sd)
            pick = r.choice(len(tr_text), min(N, len(tr_text)), replace=False)
            b = accuracy_score(te_real, LR().fit(Xtr[pick], tr_real[pick]).predict(Xte))
            Xo = sp.vstack([Xtr, Xtr[pick]]); yo = np.concatenate([tr_pseudo, tr_real[pick]])
            w = np.concatenate([np.ones(len(tr_pseudo)), np.full(len(pick), 10.0)])
            o = accuracy_score(te_real, LR().fit(Xo, yo, sample_weight=w).predict(Xte))
            bl.append(b); ou.append(o)
        bl, ou = np.array(bl), np.array(ou)
        print(f"    {N:>5d}   |     {bl.mean():.3f} +/- {bl.std():.3f}     |   {ou.mean():.3f} +/- {ou.std():.3f}", flush=True)


if __name__ == "__main__":
    main()
