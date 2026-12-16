"""fix_gold_presence.py - one-off repair of the EVALUATION-ONLY rare/rhythm gold labels in the bench caches.
PTB-XL rhythm (and some form) statements are present in scp_codes with likelihood 0; bench2/bench3 prep had counted
'likelihood > 0' as present, which dropped e.g. almost all AFIB/SBRAD/STACH positives. Teachers and students are
unaffected (no label is used by them); only rare_y (ecg2_meta) and rhythm_y (ecg3_meta) are rewritten here."""
import os, ast, numpy as np
from bench_common import bench_dir
from ecg_ptbxl import load_meta

d = os.path.join(bench_dir(), "full")
M = dict(np.load(os.path.join(d, "ecg_meta.npz"), allow_pickle=True))
meta = load_meta(os.environ.get("PTBXL", os.path.expanduser("~/data/ptbxl"))).set_index("ecg_id").loc[M["ecg_id"]]
codes = [ast.literal_eval(s) for s in meta.scp_codes]
for fn, key, names in (("ecg2_meta.npz", "rare_y", "rare_codes"), ("ecg3_meta.npz", "rhythm_y", "rhythm_codes")):
    Z = dict(np.load(os.path.join(d, fn), allow_pickle=True))
    old = Z[key]; new = np.array([[str(c) in s for c in Z[names]] for s in codes], bool)
    for j, c in enumerate(Z[names]):
        print(f"{fn} {c}: positives {int(old[:, j].sum())} -> {int(new[:, j].sum())} "
              f"(test {int(old[M['split'] == 1, j].sum())} -> {int(new[M['split'] == 1, j].sum())})")
    Z[key] = new
    np.savez(os.path.join(d, fn), **Z)
