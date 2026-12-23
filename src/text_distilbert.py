"""DistilBERT student for the text tasks.

A tenth of the training pool is set aside for validation, and the epoch with the best validation macro-F1 is kept. The
zero-label student is validated on teacher labels, the supervised reference on reference labels. The test split is used
once, for scoring."""
from __future__ import annotations
import os
import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

BASE = os.environ.get("TEXT_STUDENT", "distilbert/distilbert-base-uncased")


class DS(torch.utils.data.Dataset):
    def __init__(self, enc, y): self.enc, self.y = enc, y
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        d = {k: v[i] for k, v in self.enc.items()}; d["labels"] = int(self.y[i]); return d


def finetune(train_texts, train_y, val_texts, val_y, te_enc, te_y, tok, K, dev, lr, max_len, epochs=15, bs=32, patience=3,
             seed=None, return_pred=False):
    from transformers import AutoModelForSequenceClassification
    if seed is not None:
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)      # head init, shuffling and dropout
    m = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=K).to(dev)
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
        vf1 = f1_score(val_y, predict(va_enc), average="macro")   # epoch with the best validation score
        if vf1 > best_f1 + 1e-4:
            best_f1, best_state, bad = vf1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state)
    p = predict(te_enc)
    if return_pred:
        return p
    return accuracy_score(te_y, p), f1_score(te_y, p, average="macro")
