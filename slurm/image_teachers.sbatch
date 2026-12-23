#!/bin/bash
# Qwen2.5-VL-72B teachers for retinopathy and dermoscopy, with the image-resolution experiment. Run before stage 2.
#SBATCH -J image-teachers
#SBATCH -p gpu_h100
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH -t 08:00:00
set -e
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_env.sh
export HF_HOME=$BIG/hf
cd $REPO/src
MODEL=Qwen/Qwen2.5-VL-72B-Instruct-AWQ
python -u dr_vlm_teacher.py --model $MODEL --img_px 768 --bs 8 --prompt_id 3 --out $DR_PSEUDO
python -u dr_vlm_teacher.py --model $MODEL --img_px 256 --bs 16 --prompt_id 3 --out $WORK/runs/dr/resolution_256.csv
python -u dr_vlm_teacher.py --model $MODEL --img_px 64 --bs 32 --prompt_id 3 --out $WORK/runs/dr/resolution_64.csv
python -u skin_vlm_teacher.py --root $BIG/ham10000 --model $MODEL --img_px 450 --out $SKIN_PSEUDO
