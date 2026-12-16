# bench3_env.sh - environment for the bench3 jobs (sourced). Builds on bench2_env.sh.
source $HOME/handbook/src/deep/bench2_env.sh
export EXT=/scratch-shared/$USER/ext                                   # external cohorts (re-downloadable)
export CHAPMAN=$(dirname "$(ls -d $EXT/chapman/*/WFDBRecords 2>/dev/null | head -1)" 2>/dev/null)
export ISIC_DIR=$EXT/isic2019
export MIMIC=/scratch-shared/$USER/mimic-iv-ecg                         # optional (used only if still on disk)
export MESA_MM=$HOME/handbook/results/raweeg_mesa_mm                    # EEG+EOG-L+EOG-R+EMG, uploaded from the laptop
