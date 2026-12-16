#!/bin/bash
# Redo the dermoscopy new-teacher runs with the strict parser + raw answers saved, audit the paper's headline skin
# parser on a 600-image subset (only if the Qwen2.5-VL-72B-AWQ weights are still cached), and invalidate the
# Qwen3-VL-teacher skin students if that teacher's labels changed (they are then re-run by array B, lines 2-3).
#SBATCH -J b2-redo
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 04:00:00
#SBATCH -A <your_account>
source $HOME/handbook/src/deep/bench2_env.sh
cd $HOME/handbook/src/deep
conda activate $VLM2_ENV || exit 1
export PYTHONPATH=$HOME/handbook/src/deep HF_HUB_CACHE=$HF_BIG HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
O=$BENCH_RESULTS2/full/vlm2; R=$BENCH_RESULTS2/full
for n in qwen3vl medgemma; do [ -f $O/skin_$n.csv ] && [ ! -f $O/skin_$n.v1.csv ] && mv $O/skin_$n.csv $O/skin_$n.v1.csv; done
[ -s $O/skin_qwen3vl.csv ]  || python vlm2_teacher.py --task skin --model $QWEN3VL  --img_px 450 --tag full --out $O/skin_qwen3vl.csv
[ -s $O/skin_medgemma.csv ] || python vlm2_teacher.py --task skin --model $MEDGEMMA --img_px 450 --tag full --out $O/skin_medgemma.csv
for C in $HF_BIG $HF_BIG/hub; do
  if ls $C/models--Qwen--Qwen2.5-VL-72B-Instruct-AWQ/snapshots/*/config.json > /dev/null 2>&1; then
    [ -s $O/skin_vlm72b_audit.csv ] || HF_HUB_CACHE=$C python vlm2_teacher.py --task skin --model Qwen/Qwen2.5-VL-72B-Instruct-AWQ \
      --img_px 450 --tag full --max_items 600 --out $O/skin_vlm72b_audit.csv
    break
  fi
done
[ -s $O/skin_vlm72b_audit.csv ] || echo "[audit] Qwen2.5-VL-72B-AWQ weights not cached -> headline-parser audit skipped"
python - <<'PY'
import os, glob, shutil, numpy as np, pandas as pd
from skin_vlm_teacher import parse_cls
from vlm2_teacher import parse_skin_strict
from bench_common import macro_f1
R = os.path.join(os.environ["BENCH_RESULTS2"], "full"); O = os.path.join(R, "vlm2")
for n in ("qwen3vl", "medgemma", "vlm72b_audit"):
    f = os.path.join(O, f"skin_{n}.csv")
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f).fillna({"raw": ""})
    paper = np.array([parse_cls("CLASS: " + r) for r in d.raw]); strict = d.pseudo.to_numpy()
    y = d.real.to_numpy(); ok = lambda p: p >= 0
    print(f"[{n}] n {len(d)} | unparsed strict {np.mean(strict < 0):.3f} paper {np.mean(paper < 0):.3f} | "
          f"paper==strict {np.mean(paper == strict):.3f} | macro-F1 strict {macro_f1(y[ok(strict)], strict[ok(strict)], 7):.3f} "
          f"paper {macro_f1(y[ok(paper)], paper[ok(paper)], 7):.3f}")
    dis = d[paper != strict].raw.value_counts().head(8)
    if len(dis):
        print("   answers parsed differently:", dis.to_dict())
    print("   most common raw answers:", d.raw.value_counts().head(8).to_dict())
old, new = os.path.join(O, "skin_qwen3vl.v1.csv"), os.path.join(O, "skin_qwen3vl.csv")
if os.path.exists(old) and os.path.exists(new):
    a, b = pd.read_csv(old), pd.read_csv(new)
    ch = float((a.set_index("image_id").pseudo != b.set_index("image_id").pseudo).mean())
    print(f"[qwen3vl skin] labels changed vs first run: {ch:.4f}")
    if ch > 0:
        bak = os.path.join(R, "bak_qwen3vl_skin"); os.makedirs(bak, exist_ok=True)
        for p in glob.glob(os.path.join(R, "runs", "skin__cnx_512__pseudo__qwen3vl__*.jsonl")) + \
                 glob.glob(os.path.join(R, "preds", "skin__cnx_512__*__qwen3vl__*.npy")):
            shutil.move(p, bak)
        print("   -> Qwen3-VL-teacher skin student results moved to", bak, "(array B lines 2-3 re-run them)")
PY
echo "=== redo done ==="
