"""bench_common.py - shared pieces of the signal benchmark (docs/bench_plan.md).

Metrics, grouped bootstrap, label-budget sampling, the three student backbones and ONE fixed-budget
trainer used identically by every arm (no label-based model selection; EMA weights evaluated at the end).
Pure-numpy parts are unit-tested in bench_tests.py.
"""
from __future__ import annotations
import os, math, json
import numpy as np

K = 5
ECG_BASE_RATE = [0.45, 0.12, 0.18, 0.15, 0.10]          # NORM MI STTC CD HYP (manual/epidemiology prior)
SLEEP_BASE_RATE = [0.30, 0.07, 0.45, 0.13, 0.20]        # W N1 N2 N3 REM (normalized where used)

# protocol constants (fixed a priori, identical for all arms) --------------------------------------------
PROTO = {
    "ecg":   dict(bs=64,  E=20, min_steps=300, max_steps=6000, Ns=[50, 200, 1000, 0], ours_Ns=[50, 200, 1000]),
    "sleep": dict(bs=256, E=10, min_steps=300, max_steps=6000, Ns=[2, 8, 30, 0],      ours_Ns=[2, 8, 30]),
    "dr":    dict(bs=32,  E=15, min_steps=300, max_steps=4000, Ns=[20, 100, 0],       ours_Ns=[20, 100]),
    "skin":  dict(bs=32,  E=15, min_steps=300, max_steps=4000, Ns=[50, 200, 0],       ours_Ns=[50, 200]),
}
PROTO["sleepmm"] = dict(PROTO["sleep"])                    # bench3: EEG + EOG-L + EOG-R + chin EMG, same protocol
NUM_CLASSES = {"ecg": 5, "sleep": 5, "dr": 5, "skin": 7, "sleepmm": 5}
LR = {"cnn": 1e-3, "po_probe": 1e-3, "po_ft_enc": 5e-5, "po_ft_head": 1e-3, "r18": 3e-4, "cnx": 1e-4}
IMG_WD = 0.05
EMA_DECAY, LABEL_SMOOTH, WD, WARMUP_FRAC, STAGE2_LR_MULT = 0.995, 0.05, 0.01, 0.03, 0.3


def bench_dir():
    return os.environ.get("BENCH_DIR") or os.path.join("/scratch-shared", os.environ.get("USER", "user"), "bench")


def results_dir():
    return os.environ.get("BENCH_RESULTS") or os.path.expanduser("~/handbook/runs/bench")


def n_steps(n, task, stage2=False):
    p = PROTO[task]
    s = p["E"] * math.ceil(max(n, 1) / p["bs"])
    return int(min(max(s, p["min_steps"]), p["max_steps"] // (2 if stage2 else 1)))


# ----------------------------------------------------------------- metrics
def confusion(y, p, k=K):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def macro_f1(y, p, k=K):
    cm = confusion(y, p, k)
    tp = np.diag(cm).astype(float); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    d = 2 * tp + fp + fn
    return float(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0).mean())


def cohen_kappa(y, p, k=K):
    cm = confusion(y, p, k).astype(float); n = cm.sum()
    if n == 0:
        return 0.0
    po = np.trace(cm) / n
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def qwk(y, p, k=K):
    """Quadratic-weighted kappa (ordinal; DR)."""
    cm = confusion(y, p, k).astype(float); n = cm.sum()
    if n == 0:
        return 0.0
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    w = (i - j) ** 2 / (k - 1) ** 2
    E = np.outer(cm.sum(1), cm.sum(0)) / n
    d = (w * E).sum()
    return float(1 - (w * cm).sum() / d) if d > 0 else 0.0


def bal_acc(y, p, k=2):
    """Balanced accuracy = mean per-class recall over classes present in y."""
    cm = confusion(y, p, k).astype(float); n = cm.sum(1)
    return float(np.mean(np.diag(cm)[n > 0] / n[n > 0])) if (n > 0).any() else 0.0


def all_metrics(y, p, k=K):
    return {"macro_f1": macro_f1(y, p, k), "kappa": cohen_kappa(y, p, k), "qwk": qwk(y, p, k),
            "acc": float((np.asarray(y) == np.asarray(p)).mean())}


IS_IMAGE = lambda task: task in ("dr", "skin")
PRIMARY = {"ecg": "macro_f1", "sleep": "kappa", "dr": "qwk", "skin": "macro_f1", "sleepmm": "kappa"}


# ----------------------------------------------------------------- grouped bootstrap
def _group_index(groups):
    g = np.asarray(groups)
    order = np.argsort(g, kind="stable")
    uniq, start = np.unique(g[order], return_index=True)
    bounds = list(start) + [len(g)]
    return [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]


def boot_ci_diff(y, groups, preds_a, preds_b, metric, nboot=1000, seed=0, k=K):
    """95% CI of [mean_s metric(a_s) - mean_s metric(b_s)], resampling GROUPS (patients / subjects) with
    replacement. preds_a/preds_b: lists of prediction vectors (one per seed) on the same test records."""
    f0 = {"macro_f1": macro_f1, "kappa": cohen_kappa, "qwk": qwk, "bal_acc": bal_acc}[metric]
    f = lambda a, b: f0(a, b, k)
    idx_g = _group_index(groups)
    rng = np.random.default_rng(seed)
    y = np.asarray(y); diffs = np.empty(nboot)
    for b in range(nboot):
        pick = rng.integers(0, len(idx_g), len(idx_g))
        i = np.concatenate([idx_g[j] for j in pick])
        diffs[b] = np.mean([f(y[i], p[i]) for p in preds_a]) - np.mean([f(y[i], p[i]) for p in preds_b])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ----------------------------------------------------------------- label-budget sampling
def sample_gold(task, y, groups, N, seed, k=None):
    """Indices (into the pool) of the N-label budget. ECG: class-stratified N records (>=1 per class).
    Sleep: N whole nights (subjects). N <= 0 -> the whole pool."""
    y = np.asarray(y); n = len(y)
    if N <= 0:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    if task in ("sleep", "sleepmm"):
        subs = np.unique(groups)
        pick = rng.choice(subs, min(N, len(subs)), replace=False)
        return np.where(np.isin(groups, pick))[0]
    if N >= n:
        return np.arange(n)
    k = k or NUM_CLASSES.get(task, K)
    prev = np.bincount(y, minlength=k)[:k] / n
    n_c = np.maximum(1, np.round(prev * N).astype(int))
    n_c[prev == 0] = 0
    while n_c.sum() > N:
        n_c[np.argmax(n_c)] -= 1
    out = []
    for c in range(k):
        pool = np.where(y == c)[0]
        if n_c[c] and len(pool):
            out.append(rng.choice(pool, min(n_c[c], len(pool)), replace=False))
    return np.sort(np.concatenate(out))


def class_weights(y, floor=0.15, k=K):
    cnt = np.bincount(np.asarray(y), minlength=k).astype(float)[:k]
    cnt = np.maximum(cnt, floor * max(1.0, cnt.sum()) / k)
    w = (1.0 / cnt); return w / w.sum() * k


# ----------------------------------------------------------------- models (torch imported lazily)
def image_res(arm):
    return int(arm.split("_")[1])                          # "cnx_512" -> 512


def build_model(task, arm, feat_dim=None, device="cpu", ckpt_dir=""):
    import torch.nn as nn
    if task in ("dr", "skin"):                             # ImageNet-pretrained backbones (generic transfer)
        import torchvision.models as tvm
        nc = NUM_CLASSES[task]; pre = arm.split("_")[0]
        w = None if ckpt_dir == "random" else "IMAGENET1K_V1"
        if pre == "r18":
            m = tvm.resnet18(weights=w); m.fc = nn.Linear(m.fc.in_features, nc)
        elif pre == "cnx":
            m = tvm.convnext_tiny(weights=w); m.classifier[2] = nn.Linear(m.classifier[2].in_features, nc)
        else:
            raise ValueError(arm)
        return m.to(device)
    if arm == "cnn":
        cfg = dict(ecg=dict(cin=12, k=5, pool=2), sleep=dict(cin=1, k=7, pool=4), sleepmm=dict(cin=4, k=7, pool=4))[task]
        layers, cin = [], cfg["cin"]
        for c in (32, 64, 128, 256):
            layers += [nn.Conv1d(cin, c, cfg["k"], padding=cfg["k"] // 2), nn.BatchNorm1d(c), nn.ReLU(),
                       nn.Conv1d(c, c, cfg["k"], padding=cfg["k"] // 2), nn.BatchNorm1d(c), nn.ReLU(),
                       nn.MaxPool1d(cfg["pool"])]
            cin = c
        return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(cin, K)).to(device)
    if arm == "po_probe":
        return nn.Sequential(nn.Dropout(0.1), nn.Linear(feat_dim, K)).to(device)
    if arm == "po_ft":
        from physioomni_perceiver import PhysioOmniEncoder, ECG_LEADS
        mod = "ecg" if task == "ecg" else "eeg_sleep"
        enc = PhysioOmniEncoder(mod, ckpt_dir=ckpt_dir, device=device,
                                leads=ECG_LEADS if task == "ecg" else ("EEG",))
        return POClassifier(enc.model, enc.n_embd, len(enc.leads), enc.ch_idx).to(device)
    raise ValueError(arm)


def _po_classifier_cls():
    import torch, torch.nn as nn

    class _POClassifier(nn.Module):
        """PhysioOmni encoder (trainable) on per-lead patch sequences -> concat CLS -> linear head."""
        def __init__(self, enc, n_embd, n_leads, ch_idx):
            super().__init__()
            self.enc, self.ch_idx = enc, ch_idx
            for p in self.enc.parameters():
                p.requires_grad_(True)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_embd * n_leads, K))

        def forward(self, x):                              # x [B, L, n_patch, patch]
            B, L, n, P = x.shape
            xx = x.reshape(B * L, n, P)
            T = torch.arange(n, device=x.device).expand(B * L, n)
            C = torch.full((B * L, n), self.ch_idx, device=x.device, dtype=torch.long)
            z = self.enc.forward_features(xx, input_chans=C, input_times=T)
            return self.head(z.reshape(B, -1))
    return _POClassifier


def POClassifier(enc, n_embd, n_leads, ch_idx):
    return _po_classifier_cls()(enc, n_embd, n_leads, ch_idx)


def param_groups(model, arm, lr_mult=1.0):
    pre = arm.split("_")[0]
    if pre in ("r18", "cnx"):
        return [{"params": model.parameters(), "lr": LR[pre] * lr_mult, "weight_decay": IMG_WD}]
    if arm == "po_ft":
        return [{"params": model.enc.parameters(), "lr": LR["po_ft_enc"] * lr_mult},
                {"params": model.head.parameters(), "lr": LR["po_ft_head"] * lr_mult}]
    return [{"params": model.parameters(), "lr": LR[arm] * lr_mult}]


_IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_input(task, arm, xb, device, train=False):
    """numpy batch -> float32 tensor in the shape each backbone expects.
    Images: uint8 [B,H,W,3] cached at 512 -> resized on device to the arm's resolution, ImageNet-normalized;
    train=True adds random horizontal+vertical flips (fundus/dermoscopy are orientation-free)."""
    import torch
    if task in ("dr", "skin"):
        import torch.nn.functional as Fn
        t = torch.from_numpy(np.ascontiguousarray(xb)).to(device).permute(0, 3, 1, 2).float() / 255.0
        r = image_res(arm)
        if train:                                          # light random crop (90-100% side) + flips
            H = t.shape[-1]; c = int(H * np.random.uniform(0.9, 1.0)); o = np.random.randint(0, H - c + 1, 2)
            t = t[:, :, o[0]:o[0] + c, o[1]:o[1] + c]
        if t.shape[-1] != r or t.shape[-2] != r:
            t = Fn.interpolate(t, size=(r, r), mode="bilinear", antialias=True, align_corners=False)
        if train:
            if np.random.rand() < 0.5: t = t.flip(3)
            if np.random.rand() < 0.5: t = t.flip(2)
        mean = torch.from_numpy(_IMNET_MEAN).to(device)[None, :, None, None]
        std = torch.from_numpy(_IMNET_STD).to(device)[None, :, None, None]
        return (t - mean) / std
    t = torch.from_numpy(np.ascontiguousarray(xb)).to(device).float()
    if arm == "cnn" and task == "sleep":
        t = t.unsqueeze(1)                                 # [B,6000] -> [B,1,6000]
    if arm == "po_ft" and task == "sleep":
        t = t.unsqueeze(1)                                 # [B,30,200] -> [B,1,30,200]
    return t


def gce_loss(logits, y, weight=None, q=0.7):
    """Generalized cross-entropy (Zhang & Sabuncu 2018): (1 - p_y^q)/q, robust to label noise; class-weighted."""
    import torch
    p = torch.softmax(logits, 1).gather(1, y[:, None]).squeeze(1).clamp_min(1e-6)
    l = (1.0 - p ** q) / q
    if weight is not None:
        w = weight[y]; return (l * w).sum() / w.sum()
    return l.mean()


def fit(model, arm, task, X, y, steps, seed, device, lr_mult=1.0, log_every=0, tag="", loss="ce"):
    """Fixed-budget training, identical for every arm: AdamW + 3% warmup + cosine, class-weighted CE with
    label smoothing (or GCE), bf16 autocast on GPU, EMA weights copied in at the end (no validation, no selection)."""
    import torch, torch.nn as nn
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    bs = int(os.environ.get("BENCH_BS_OVERRIDE", 0)) or PROTO[task]["bs"]   # override = smoke/CPU tests only
    opt = torch.optim.AdamW(param_groups(model, arm, lr_mult), weight_decay=WD)
    warm = max(1, int(WARMUP_FRAC * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    cw = torch.tensor(class_weights(y, k=NUM_CLASSES[task]), dtype=torch.float32, device=device)
    ema = {k: v.detach().clone() for k, v in model.named_parameters()}
    use_amp = device.startswith("cuda")
    model.train()
    for s in range(steps):
        idx = rng.integers(0, len(y), min(bs, len(y)))       # minibatch sampled with replacement
        if IS_IMAGE(task): idx = np.sort(idx)               # sorted reads from the memory-mapped image cache
        xb = to_input(task, arm, X[idx], device, train=True)
        yb = torch.from_numpy(np.asarray(y)[idx]).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(xb)
        if loss == "gce":
            L = gce_loss(logits.float(), yb, weight=cw)
        else:
            L = nn.functional.cross_entropy(logits.float(), yb, weight=cw, label_smoothing=LABEL_SMOOTH)
        opt.zero_grad(set_to_none=True); L.backward(); opt.step(); sched.step()
        with torch.no_grad():
            for k, v in model.named_parameters():
                ema[k].mul_(EMA_DECAY).add_(v.detach(), alpha=1 - EMA_DECAY)
        if log_every and (s % log_every == 0 or s == steps - 1):
            print(f"    [{tag}] step {s}/{steps} loss {L.item():.3f}", flush=True)
    with torch.no_grad():
        for k, v in model.named_parameters():
            v.copy_(ema[k])
    return model


def predict(model, arm, task, X, device, bs=None):
    return predict_proba(model, arm, task, X, device, bs).argmax(1).astype(np.int8)


def predict_proba(model, arm, task, X, device, bs=None):
    """Softmax probabilities [N, K] (float32) - kept so the collector can compute AUROC-type endpoints."""
    import torch
    bs = bs or int(os.environ.get("BENCH_PRED_BS", 0)) or (64 if IS_IMAGE(task) else 1024)   # env = CPU tests only
    model.eval(); out = []
    use_amp = device.startswith("cuda")
    with torch.no_grad():
        for i in range(0, len(X), bs):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out.append(torch.softmax(model(to_input(task, arm, X[i:i + bs], device)).float(), 1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=2); os.replace(tmp, path)
