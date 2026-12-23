#!/bin/bash
# Stage 3, vision-language teachers on the external cohorts and on ECG chart images.
#SBATCH -J b3-vlm
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 12:00:00
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench3_env.sh
cd $REPO/src
TAG=${TAG:-full}
conda activate $VLM2_ENV || { echo "vlm2 env missing"; exit 1; }
export PYTHONPATH=$REPO/src HF_HUB_CACHE=$HF_BIG HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$BENCH_RESULTS2/$TAG/vlm2; mkdir -p $O
DRY=""; [ "$TAG" = "smoke" ] && DRY="--dry_run"
step() {  # name task model px
  [ -s $O/$2_$1.csv ] && { echo "[skip] $2_$1"; return; }
  python vlm2_teacher.py --task $2 --model $3 --img_px $4 --tag $TAG --out $O/$2_$1.csv $DRY \
    && echo "[ok] $2_$1" || echo "[FAILED] $2_$1 (other steps continue)"
}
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
import os, numpy as np, pandas as pd
# share of dermoscopy answers read with whole-word matching and with substring matching
from skin_vlm_teacher import parse_cls
from bench_common import macro_f1, write_json
tag = os.environ.get("TAG", "full"); R = os.path.join(os.environ["BENCH_RESULTS2"], tag); O = os.path.join(R, "vlm2")
audit = {}
for n in ("qwen3vl", "medgemma", "vlm72b_audit"):
    f = os.path.join(O, f"skin_{n}.csv")
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f).fillna({"raw": ""}); loose = np.array([parse_cls("CLASS: " + str(r)) for r in d.raw])
    strict = d.pseudo.to_numpy(); y = d.real.to_numpy()
    f1 = lambda p: macro_f1(y[p >= 0], p[p >= 0], 7) if (p >= 0).any() else float("nan")
    audit[n] = dict(n=int(len(d)), unparsed_strict=float(np.mean(strict < 0)), unparsed_substring=float(np.mean(loose < 0)),
                    agree=float(np.mean(loose == strict)), f1_strict=float(f1(strict)), f1_substring=float(f1(loose)),
                    differing_answers=d[loose != strict].raw.astype(str).value_counts().head(10).to_dict())
    print(n, {k: v for k, v in audit[n].items() if k != "differing_answers"})
write_json(os.path.join(O, "skin_parser_audit.json"), audit)
PY
echo "=== b3-vlm done ==="; ls -la $O
