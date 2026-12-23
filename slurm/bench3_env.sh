# Paths and environment of the third stage. Builds on bench2_env.sh.
source ${REPO:-$HOME/learning-from-the-clinical-manual}/slurm/bench2_env.sh
export EXT=$BIG/ext ISIC_DIR=$BIG/ext/isic2019                    # external cohorts
export CHAPMAN=$(dirname "$(ls -d $EXT/chapman/*/WFDBRecords 2>/dev/null | head -1)" 2>/dev/null)
export MESA_MM=$WORK/data/raweeg_mesa_mm                          # extract_raw_eeg.py with EEG, EOG and EMG
