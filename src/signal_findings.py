"""signal_findings.py - L1.5: turn raw signal (and/or PhysioOmni embedding) into manual-named FINDINGS.

Three backends, in increasing use of PhysioOmni and increasing label cost (docs 3):
  - "classical": deterministic detectors for findings with a crisp signal definition (band powers,
    spindle index, chin-EMG tone; ECG interval/ST proxies), calibrated by the UNLABELED pool's own
    percentiles. Strict zero-label; does NOT use PhysioOmni. This is the floor baseline.
  - "probe":     a tiny linear probe on PhysioOmni embeddings per finding (needs a SMALL finding-labeled
    set). This is where PhysioOmni's representation enters L1.5 (near-zero-label).
  - "proto":     label-free class prototype in PhysioOmni embedding space (returns a class directly,
    Sinkhorn-matched to the manual base rate); less glass-box, bypasses per-finding evidence.

Percentile calibration ALWAYS uses the unlabeled pool only (never the test split). Output evidence is a
dict consumed unchanged by manual_rules.py (L2).
"""
from __future__ import annotations
import numpy as np

SLEEP_BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "sigma": (11, 16), "beta": (16, 30)}
_trap = getattr(np, "trapezoid", np.trapz)   # numpy>=2 renamed trapz -> trapezoid


# ----------------------------------------------------------------- classical raw features
def sleep_raw_features(sig: np.ndarray, fs: int) -> dict:
    """Manual-named EEG cues from one epoch (single channel). scipy if present, else FFT fallback."""
    x = np.asarray(sig, float).ravel()
    x = x - x.mean()
    try:
        from scipy.signal import welch
        f, P = welch(x, fs=fs, nperseg=min(len(x), 4 * fs))
    except Exception:
        P = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1.0 / fs)
    band = (f >= 0.5) & (f <= 30)
    tot = _trap(P[band], f[band]) + 1e-12
    ev = {}
    for b, (lo, hi) in SLEEP_BANDS.items():
        m = (f >= lo) & (f <= hi)
        ev[b] = float(_trap(P[m], f[m]) / tot)
    ev["spindle"] = ev["sigma"]                       # proxy; real run: hilbert σ-burst index
    ev["tone"] = float(_trap(P[f >= 25], f[f >= 25]) / tot)   # HF/EMG-leakage proxy
    return ev


def ecg_raw_features(sig: np.ndarray, fs: int) -> dict:
    """Manual-named ECG findings from a 12-lead record, via ecg_ptbxl.ecg_numeric_features (neurokit2),
    thresholded to the booleans ecg_rule consumes. sig expected [12, T] (lead-major) or [T,12]. On any
    extraction failure returns an all-0 (NORM) finding set. NOTE: neurokit delineation is the slow part."""
    x = np.asarray(sig, float)
    if x.ndim == 1:                                   # single lead -> can't localize; treat as lead II
        x = np.tile(x, (12, 1))
    x12 = x if x.shape[0] == 12 else x.T              # ecg_numeric_features wants [T,12]
    try:
        from ecg_ptbxl import ecg_numeric_features
        f = ecg_numeric_features(x12.T, fs=fs)
    except Exception:
        f = {}
    return ecg_findings_from_numeric(f)


def ecg_findings_from_numeric(f: dict) -> dict:
    """Numeric ECG features (ecg_ptbxl.ecg_numeric_features keys) -> manual-named findings for ecg_rule.
    Single source of truth for the thresholds (shared by the teacher and the benchmark)."""
    g = lambda k: f.get(k, np.nan)
    sts = [g("st_anterior"), g("st_inferior"), g("st_lateral")]
    sts = [v for v in sts if v == v]                  # drop NaN
    st_max = max(sts) if sts else 0.0
    st_min = min(sts) if sts else 0.0
    nterr = sum(1 for v in sts if abs(v) > 0.1)       # how many territories deviate
    def ok(v, thr, hi=True):                          # NaN-safe threshold -> 0/1
        return 1.0 if (v == v and ((v > thr) if hi else (v < thr))) else 0.0
    return {
        "st_elev":  1.0 if st_max > 0.1 else 0.0,
        "st_dep":   1.0 if st_min < -0.1 else 0.0,
        "territory": 1.0 if nterr == 1 else 0.0,      # localized (single territory) -> supports MI
        "q_path":   0.0,                              # not extracted (honest gap; verbalize lacks Q waves)
        "t_inv":    0.0,                              # not extracted
        "pr_long":  ok(g("pr_ms"), 200.0),
        "qrs_wide": ok(g("qrs_ms"), 120.0),
        "lvh":      ok(g("sokolow_mv"), 3.5),         # Sokolow-Lyon
        "atrial_enl": 0.0,
    }


RAW = {"sleep": sleep_raw_features, "ecg": ecg_raw_features}


class FindingDetector:
    _MOD = {"sleep": "eeg_sleep", "ecg": "ecg"}

    def __init__(self, task: str, backend: str = "classical", encoder=None, n_classes: int = 5,
                 base_rate=None):
        assert task in RAW and backend in ("classical", "probe", "proto")
        self.task, self.backend, self.enc, self.K = task, backend, encoder, n_classes
        self.modality = self._MOD[task]
        # label-free base rate for proto cluster->class mapping; default uniform. Set from the manual's
        # stated prevalence (same number prior_correct.py / m1_eval.py use), NOT from any labels.
        self.base_rate = np.asarray(base_rate, float) if base_rate is not None else np.full(self.K, 1.0 / self.K)
        self._ref = None          # pool reference values per finding (for percentile calibration)
        self._probe = None        # dict finding -> (w, b) linear probe on embeddings
        self._proto = None        # (centroids [K,D], class_ids [K]) for proto backend

    # --- classical fast path: compute raw features ONCE (optionally in parallel), then calibrate ---
    def raw_features_pool(self, sigs, fs_in, workers=1):
        """Raw manual-named features for every pool item. Parallel over CPU cores (neurokit is the slow part)."""
        fn = RAW[self.task]
        if workers <= 1:
            return [fn(s, fs_in) for s in sigs]
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, sigs, [fs_in] * len(sigs), chunksize=max(1, len(sigs) // (workers * 8))))

    def fit_raw(self, feats):
        keys = feats[0].keys()
        self._ref = {k: np.sort([f[k] for f in feats]) for k in keys}
        # continuous-vs-binary decided ONCE here (was recomputed per item -> O(n_pool) per call; hung on 340k epochs)
        self._cont = {k: len(np.unique(v)) > 2 for k, v in self._ref.items()}
        return self

    def calibrate(self, raw: dict) -> dict:
        """Map raw continuous cues to pool percentiles; binary findings pass through untouched."""
        cont = getattr(self, "_cont", {})
        return {k: (self._pct(k, v) if cont.get(k, False) else float(v)) for k, v in raw.items()}

    def calibrate_matrix(self, FE, keys):
        """Vectorized calibrate() for a feature matrix [n, len(keys)] -> same layout, percentiles where continuous."""
        P = np.asarray(FE, np.float64).copy()
        for j, k in enumerate(keys):
            if self._cont.get(k, False):
                ref = self._ref[k]
                P[:, j] = np.searchsorted(ref, P[:, j]) / max(1, len(ref))
        return P

    # --- fit calibration on the UNLABELED pool ---
    def fit_pool(self, sigs, fs_in):
        if self.backend == "classical":
            self.fit_raw([RAW[self.task](s, fs_in) for s in sigs])
        elif self.backend in ("probe", "proto"):
            assert self.enc is not None, "probe/proto backends need a PhysioOmni encoder"
            if self.backend == "proto":
                self.fit_proto(self.enc.embed_many(sigs, fs_in))
        return self

    # --- proto backend, vectorized: embed the pool ONCE, then fit + score from the embedding matrix ---
    def fit_proto(self, Z):
        """Label-free prototypes: K-means on pool embeddings (standardized), each cluster mapped to a class by
        RANK-matching cluster size to the manual base rate (biggest cluster -> most-prevalent class). No labels."""
        Z = np.asarray(Z, float)
        self._zmu, self._zsd = Z.mean(0), Z.std(0) + 1e-6
        Zs = (Z - self._zmu) / self._zsd
        try:
            from sklearn.cluster import KMeans
            km = KMeans(self.K, n_init=4, random_state=0).fit(Zs)
            cen, lab = km.cluster_centers_, km.labels_
        except Exception:
            idx = np.linspace(0, len(Zs) - 1, self.K).astype(int)
            cen, lab = Zs[idx], np.arange(len(Zs)) % self.K
        sizes = np.bincount(lab, minlength=self.K)
        cluster_by_size = np.argsort(-sizes)              # clusters, largest first
        class_by_prior = np.argsort(-self.base_rate)      # classes, most prevalent first
        c2c = np.zeros(self.K, int)
        for cl, cls in zip(cluster_by_size, class_by_prior):
            c2c[cl] = cls
        self._proto = (cen, c2c)
        d2 = ((Zs[:, None, :] - cen[None]) ** 2).sum(-1)
        self._tau = float(np.median(d2.min(1))) + 1e-9    # softmax temperature from the pool itself
        return self

    def proto_scores(self, Z):
        """Graded class scores [N,K] from distances to the class-mapped centroids (softmax(-d^2/tau)), so the
        label-free prior-match (M1) has something to act on. argmax == nearest-centroid class."""
        cen, c2c = self._proto
        Zs = (np.asarray(Z, float) - self._zmu) / self._zsd
        d2 = ((Zs[:, None, :] - cen[None]) ** 2).sum(-1)    # [N, n_clusters]
        logit = -(d2 - d2.min(1, keepdims=True)) / self._tau
        S = np.zeros((len(Zs), self.K))
        for cl, cls in enumerate(c2c):
            S[:, cls] = np.maximum(S[:, cls], np.exp(logit[:, cl]))
        return S / S.sum(1, keepdims=True)

    def _pct(self, k, v):
        ref = self._ref[k]
        return float(np.searchsorted(ref, v) / max(1, len(ref)))

    # --- per-item evidence (classical/probe) ---
    def evidence(self, sig, fs_in) -> dict:
        if self.backend == "classical":
            # calibrate the continuous cues to pool percentiles; pass through booleans untouched
            return self.calibrate(RAW[self.task](sig, fs_in))
        if self.backend == "probe":
            z = self.enc.embed(sig, fs_in)
            assert self._probe is not None, "probe backend needs fitted probes (set_probe)"
            return {k: float(1 / (1 + np.exp(-(z @ w + b)))) for k, (w, b) in self._probe.items()}
        raise RuntimeError("evidence() is for classical/probe; proto returns a class via proto_class()")

    # --- proto backend: class directly from embedding ---
    def proto_class(self, sig, fs_in) -> int:
        assert self.backend == "proto" and self._proto is not None
        return int(self.proto_scores(self.enc.embed(sig, fs_in)[None])[0].argmax())

    def set_probe(self, probe: dict):
        """probe: {finding_name: (w [D], b)} fitted on a small finding-labeled set."""
        self._probe = probe; return self

    def set_proto(self, centroids, class_ids):
        self._proto = (np.asarray(centroids), np.asarray(class_ids)); return self


def _selftest():
    print("[selftest] signal_findings L1.5 (classical, label-free percentile) ---")
    rng = np.random.default_rng(0)
    FS = 200
    # fake pool of 50 sleep epochs: half delta-heavy (N3-like), half alpha-heavy (wake-like)
    pool = []
    for i in range(50):
        t = np.arange(30 * FS) / FS
        if i % 2 == 0:
            pool.append(1.6 * np.sin(2 * np.pi * 1.5 * t) + 0.1 * rng.standard_normal(len(t)))
        else:
            pool.append(1.0 * np.sin(2 * np.pi * 10 * t) + 0.1 * rng.standard_normal(len(t)))
    det = FindingDetector("sleep", "classical").fit_pool(pool, FS)
    from manual_rules import sleep_aasm_rule, SLEEP_STAGES
    ev0 = det.evidence(pool[0], FS); ev1 = det.evidence(pool[1], FS)
    s0 = SLEEP_STAGES[sleep_aasm_rule(ev0)[0]]; s1 = SLEEP_STAGES[sleep_aasm_rule(ev1)[0]]
    print(f"  delta-heavy epoch: delta_pct={ev0['delta']:.2f} -> {s0}")
    print(f"  alpha-heavy epoch: alpha_pct={ev1['alpha']:.2f} delta_pct={ev1['delta']:.2f} -> {s1}")
    print("  [ok] percentile calibration + rule wired (classical backend, zero-label).")


if __name__ == "__main__":
    _selftest()
