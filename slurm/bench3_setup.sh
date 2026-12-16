#!/bin/bash
# bench3_setup.sh - needs INTERNET (staging partition). Repairs the handbook env if packages went missing, downloads
# the external cohorts into $EXT and the HF fundus cohorts into $HF_BIG. Idempotent. Writes $BENCH_RESULTS2/setup3_status.txt
set -o pipefail
source $HOME/handbook/src/deep/bench3_env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
mkdir -p $EXT/chapman $ISIC_DIR $BENCH_RESULTS2
S=$BENCH_RESULTS2/setup3_status.txt; : > $S
note() { echo "$1" | tee -a $S; }
curl -sI --max-time 20 https://physionet.org > /dev/null && note "internet: ok" || { note "internet: NONE -> stop"; exit 1; }

# 1) handbook env: certifi/requests (huggingface_hub, neurokit2), matplotlib (ECG renderer), pyarrow (parquet)
MISS=$(python - <<'PY'
import importlib
mods = {"certifi": "certifi", "requests": "requests", "matplotlib": "matplotlib", "pyarrow": "pyarrow",
        "neurokit2": "neurokit2==0.2.7", "wfdb": "wfdb", "huggingface_hub": "huggingface_hub", "sklearn": "scikit-learn"}
miss = []
for m, pkg in mods.items():
    try:
        importlib.import_module(m)
    except Exception:
        miss.append(pkg)
print(" ".join(miss))
PY
)
if [ -n "$MISS" ]; then
  pip install -q --force-reinstall --no-deps certifi 2>/dev/null
  pip install -q $MISS && note "handbook env repaired: $MISS" || note "handbook env repair FAILED: $MISS"
else
  note "handbook env: ok"
fi
python -c "import neurokit2, certifi, requests, huggingface_hub, matplotlib, pyarrow" && note "handbook env imports: ok" \
  || note "handbook env imports: STILL BROKEN"

# 2) Chapman-Shaoxing + Ningbo (PhysioNet open, CC BY 4.0): one 2.5 GB zip from PhysioNet's open S3 bucket
if ! ls -d $EXT/chapman/*/WFDBRecords > /dev/null 2>&1; then
  curl -sSL --retry 5 -C - -o $EXT/chapman/ecg-arrhythmia.zip \
       https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip
  ls -la $EXT/chapman/ecg-arrhythmia.zip
  python -c "import zipfile, sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
       $EXT/chapman/ecg-arrhythmia.zip $EXT/chapman && rm -f $EXT/chapman/ecg-arrhythmia.zip
fi
# count with find, not ls: 45k paths exceed ARG_MAX
N=$(find $EXT/chapman -name "*.hea" 2>/dev/null | wc -l); note "Chapman/Ningbo records: $N (expect 45152)"

# 3) ISIC 2019 training set (CC BY-NC). The challenge bucket moved to isic-archive/challenges/2019
for f in ISIC_2019_Training_Input.zip ISIC_2019_Training_GroundTruth.csv ISIC_2019_Training_Metadata.csv; do
  SZ=$(stat -c %s $ISIC_DIR/$f 2>/dev/null || echo 0)
  if [ "$SZ" -lt 100000 ]; then
    rm -f $ISIC_DIR/$f
    curl -sSL --retry 5 -o $ISIC_DIR/$f https://isic-archive.s3.amazonaws.com/challenges/2019/$f
  fi
done
SZ=$(stat -c %s $ISIC_DIR/ISIC_2019_Training_Input.zip 2>/dev/null || echo 0)
[ "$SZ" -gt 9000000000 ] && note "ISIC-2019: ok ($(du -sh $ISIC_DIR | cut -f1))" || note "ISIC-2019: FAILED (zip $SZ bytes)"

# 4) external fundus cohorts (Hugging Face mirrors with ICDR 0-4 grades)
for r in sngsfydy/Messidor2 amin-nejad/idrid-disease-grading; do
  python -c "import os; from huggingface_hub import snapshot_download as s; print(s('$r', repo_type='dataset', cache_dir=os.environ['HF_BIG']))" \
    && note "$r: ok" || note "$r: FAILED"
done

[ -f $MIMIC/record_list.csv ] && note "MIMIC-IV-ECG: present at $MIMIC" || note "MIMIC-IV-ECG: not on disk (optional; skipped)"
N=$(ls $MESA_MM/*.npz 2>/dev/null | wc -l); note "MESA multichannel nights: $N (expect 270)"
echo "=== setup3 done ==="; cat $S
