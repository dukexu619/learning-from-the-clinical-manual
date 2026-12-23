# Learning from the clinical manual

Code for "Learning from the clinical manual: perceivable criteria enable label-free medical AI" by Mengzhu Xu and Xi Long,
Eindhoven University of Technology.

A teacher labels unlabelled data by following a written clinical manual. The teacher is either a language or
vision-language model that reads the manual, or a program that applies the manual's criteria to measured signals. A small
student model is then trained on these labels. Reference labels are used for evaluation and for the supervised
comparisons.

## Contents

| Files | Purpose |
|---|---|
| `src/ecg_v2.py` | Executable ECG manual |
| `src/sleep_mm.py`, `src/sleep_hmm.py` | Executable AASM sleep manual and stage-transition model |
| `src/manual_rules.py`, `src/signal_findings.py` | First ECG and sleep rules, used for comparison |
| `src/dr_vlm_teacher.py`, `src/skin_vlm_teacher.py`, `src/vlm2_teacher.py` | Vision-language teachers |
| `src/pubmed_rct_teacher.py`, `src/medabs_teacher.py`, `src/ecg_teacher.py` | Language-model teachers |
| `src/bench_common.py` | Student networks, training, metrics and bootstrap |
| `src/text_distilbert.py`, `src/bench5_text.py` | Text students and evaluation |
| `src/bench*.py` | Data preparation, training and result tables for each stage |
| `slurm/` | Job scripts and paths |
| `results/` | Result tables behind the paper |

## Stages

| Stage | Command | Result |
|---|---|---|
| 1. ECG and sleep, first rules | `bash slurm/submit_bench.sh` | `SUMMARY.md` |
| Image teachers | `sbatch slurm/image_teachers.sbatch` | teacher labels for stage 2 |
| 2. All image and signal tasks | `bash slurm/submit_bench2.sh` | `SUMMARY2.md` |
| 3. Criteria, channels, external cohorts | `bash slurm/submit_bench3.sh` | `SUMMARY3.md` |
| 4. Matched comparisons | `bash slurm/submit_bench4.sh all` | `SUMMARY4.md` |
| 5. Text tasks | `bash slurm/submit_bench5.sh all` | `SUMMARY5.md` |

## Setup

1. Create a Python 3.11 environment called `manual` and run `pip install -r requirements.txt`.
2. Set the paths in `slurm/bench_env.sh`, and set the environment variable `SBATCH_ACCOUNT` to your SLURM account.
3. Run the unit tests, which need no data: `cd src && python bench_tests.py`, and the same for `bench2_tests.py` to
   `bench5_tests.py`.

The experiments ran on NVIDIA H100 GPUs.

## Data

The repository contains no data. All datasets are public: PubMed 200k RCT, Medical-Abstracts, APTOS 2019, HAM10000,
ISIC 2019, Messidor-2, IDRiD, PTB-XL v1.0.3, Chapman-Shaoxing/Ningbo v1.0.0 and MESA. MESA requires a data use agreement
with the National Sleep Research Resource. The job scripts download the text and external image and ECG cohorts;
PTB-XL, HAM10000 and MESA have to be downloaded first. `src/extract_raw_eeg.py` converts the MESA recordings.

## Licence

MIT
