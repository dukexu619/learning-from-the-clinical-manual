# Paths and environment of the text tasks.
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_env.sh
export BENCH5_OUT=$WORK/runs/bench5/full TEXT_DATA=$BIG/text
export PUBMED_PSEUDO=$BENCH5_OUT/pool_pubmed.csv MEDABS_PSEUDO=$BENCH5_OUT/pool_medabs.csv
export TEXT_TEACHER=Qwen/Qwen2.5-72B-Instruct-AWQ TEXT_STUDENT=distilbert/distilbert-base-uncased
export HF_HOME=$BIG/hf PYTHONPATH=$REPO/src PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
