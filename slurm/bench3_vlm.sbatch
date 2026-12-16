#!/bin/bash
# bench3 teachers (vlm2 env): (1) dermoscopy re-run with the strict parser + audit of the paper's parser,
# (2) Qwen3-VL (+ MedGemma contrast) on the external fundus / dermoscopy cohorts and on rendered 12-lead ECG images.
#SBATCH -J b3-vlm
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -A <your_account>
source $HOME/handbook/src/deep/bench3_env.sh
cd $HOME/handbook/src/deep
TAG=${TAG:-full}
conda activate $VLM2_ENV || { echo "vlm2 env missing"; exit 1; }
export PYTHONPATH=$HOME/handbook/src/deep HF_HUB_CACHE=$HF_BIG HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$BENCH_RESULTS2/$TAG/vlm2; mkdir -p $O
DRY=""; [ "$TAG" = "smoke" ] && DRY="--dry_run"
step() {  # name task model px
  [ -s $O/$2_$1.csv ] && { echo "[skip] $2_$1"; return; }
  python vlm2_teacher.py --task $2 --model $3 --img_px $4 --tag $TAG --out $O/$2_$1.csv $DRY \
    && echo "[ok] $2_$1" || echo "[FAILED] $2_$1 (other steps continue)"
}
if [ "$TAG" = "full" ]; then
  for n in qwen3vl medgemma; do [ -f $O/skin_$n.csv ] && [ ! -f $O/skin_$n.v1.csv ] && mv $O/skin_$n.csv $O/skin_$n.v1.csv; done
fi
step qwen3vl  skin     $QWEN3VL  450
step medgemma skin     $MEDGEMMA 450
for t in messidor idrid; do step qwen3vl $t $QWEN3VL 768; step medgemma $t $MEDGEMMA 768; done
step qwen3vl  isic     $QWEN3VL  450
step medgemma isic     $MEDGEMMA 450
step qwen3vl  ecgimg   $QWEN3VL  1024
step medgemma ecgimg   $MEDGEMMA 1024
if [ "$TAG" = "full" ]; then
  for C in $HF_BIG $HF_BIG/hub; do
    if ls $C/models--Qwen--Qwen2.5-VL-72B-Instruct-AWQ/snapshots/*/config.json > /dev/null 2>&1; then
      [ -s $O/skin_vlm72b_audit.csv ] || HF_HUB_CACHE=$C python vlm2_teacher.py --task skin \
        --model Qwen/Qwen2.5-VL-72B-Instruct-AWQ --img_px 450 --tag full --max_items 600 --out $O/skin_vlm72b_audit.csv
      break
    fi
  done
fi
python - <<'PY'
import os, glob, shutil, json, numpy as np, pandas as pd
from skin_vlm_teacher import parse_cls
from bench_common import macro_f1, write_json
tag = os.environ.get("TAG", "full"); R = os.path.join(os.environ["BENCH_RESULTS2"], tag); O = os.path.join(R, "vlm2")
audit = {}
for n in ("qwen3vl", "medgemma", "vlm72b_audit"):
    f = os.path.join(O, f"skin_{n}.csv")
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f).fillna({"raw": ""}); paper = np.array([parse_cls("CLASS: " + str(r)) for r in d.raw])
    strict = d.pseudo.to_numpy(); y = d.real.to_numpy()
    f1 = lambda p: macro_f1(y[p >= 0], p[p >= 0], 7) if (p >= 0).any() else float("nan")
    audit[n] = dict(n=int(len(d)), unparsed_strict=float(np.mean(strict < 0)), unparsed_paper=float(np.mean(paper < 0)),
                    agree=float(np.mean(paper == strict)), f1_strict=float(f1(strict)), f1_paper=float(f1(paper)),
                    differing_answers=d[paper != strict].raw.astype(str).value_counts().head(10).to_dict())
    print(n, {k: v for k, v in audit[n].items() if k != "differing_answers"})
old, new = os.path.join(O, "skin_qwen3vl.v1.csv"), os.path.join(O, "skin_qwen3vl.csv")
if os.path.exists(old) and os.path.exists(new):
    a, b = pd.read_csv(old).set_index("image_id").pseudo, pd.read_csv(new).set_index("image_id").pseudo
    ch = float((a != b.reindex(a.index)).mean()); audit["qwen3vl_labels_changed_fraction"] = ch
    if ch > 0:
        bak = os.path.join(R, "bak_qwen3vl_skin"); os.makedirs(bak, exist_ok=True)
        for p in glob.glob(os.path.join(R, "runs", "skin__cnx_512__pseudo__qwen3vl__*.jsonl")) + \
                 glob.glob(os.path.join(R, "preds", "skin__cnx_512__*__qwen3vl__*.npy")):
            shutil.move(p, bak)
        print(f"[qwen3vl skin] {ch:.4f} of labels changed -> old student results moved to {bak} (re-run in array B)")
write_json(os.path.join(O, "skin_parser_audit.json"), audit)
PY
echo "=== b3-vlm done ==="; ls -la $O
