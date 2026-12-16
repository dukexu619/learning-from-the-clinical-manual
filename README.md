# Learning from the clinical manual

Code for **"Learning from the clinical manual: perceivable criteria enable label-free medical AI"**
(Mengzhu Xu and Xi Long, Eindhoven University of Technology).

A teacher reads a written clinical manual — a frozen open-weight (vision–)language model given the manual
verbatim, or the manual's criteria executed as code on measured signal features — and labels an unlabelled
training pool once. A small student is trained on these labels with a fixed budget and no label-based model
selection. Reference labels are used only for evaluation.

```
manual + unlabelled data → teacher (VLM/LLM or executable rule) → pseudo-labels → small student → deploy
```

## Repository layout

| Path | Content |
|---|---|
| `src/manual_rules.py`, `src/ecg_v2.py`, `src/signal_findings.py` | Executable ECG manual: median-beat measurements and guideline criteria (UDMI, Sokolow–Lyon, Cornell, rhythm rules) |
| `src/sleep_mm.py`, `src/sleep_hmm.py` | Executable AASM sleep rule with EEG/EOG/EMG channel switches and stage-transition model |
| `src/dr_vlm_teacher.py`, `src/skin_vlm_teacher.py`, `src/vlm2_teacher.py` | Vision–language teachers (retinopathy, dermoscopy) |
| `src/pubmed_rct_teacher.py`, `src/medabs_teacher.py` | Clinical-text teachers (PubMed 20k RCT sentence role, Medical-Abstracts disease category) |
| `src/text_distilbert.py`, `src/pubmed_student.py`, `src/distill_student.py` | DistilBERT text students |
| `src/llm_teacher.py` | Language-model sleep teacher on verbalised polysomnography cues |
| `src/bench_common.py` | Shared students, training protocol (fixed budget, EMA), metrics and grouped bootstrap |
| `src/bench*_prep.py`, `src/bench*_run.py`, `src/bench3_ext.py`, `src/bench*_rare.py`, `src/bench4.py` | Benchmark stages 1–4: caches and teachers, students, external cohorts, rare/rhythm codes, matched follow-up comparisons |
| `src/bench*_collect.py` | Collectors producing the result tables in `results/` |
| `src/bench*_tests.py`, `src/bench*_fake_data.py` | Unit tests and synthetic end-to-end checks (no data needed) |
| `slurm/` | SLURM job scripts and environment files used on the Snellius supercomputer |
| `results/` | Aggregated results (`SUMMARY2.md`, `SUMMARY3.md`, `bench4/SUMMARY4.md` and JSON) — the source of every number in the paper |
| `figures/` | Scripts that regenerate Figs. 2–6 and Supplementary Fig. 1 and the Source Data file from `results/` |

## Reproducing the figures (CPU, no data needed)

```bash
pip install numpy matplotlib openpyxl
cd figures
python gen_nc_figs.py        # Figs. 2–6 and Supplementary Fig. 1 from results/
python update_figures.py     # Bench4 updates and final versions
python make_source_data.py   # Source_Data.xlsx
```

Fig. 1 is a vector schematic: run `python make_waveforms.py` (downloads PTB-XL records 00001/00005 and one Sleep-EDF
recording; needs `wfdb`, `mne`) and then `python fig1_overview.py` (needs `cairosvg`).

## Running the benchmark

The benchmark was run on NVIDIA H100 GPUs. Edit the paths in `slurm/bench*_env.sh` and replace
`<your_account>` with your SLURM account, then submit the stages in order (`slurm/submit_bench.sh` …
`slurm/submit_bench4.sh`). `python src/bench_tests.py` (and `bench2/3/4_tests.py`) run the unit tests on
synthetic data.

## Data

No data are included. All datasets are public: PubMed 20k RCT, Medical-Abstracts, APTOS 2019, HAM10000,
ISIC 2019, Messidor-2, IDRiD, PTB-XL v1.0.3 and Chapman-Shaoxing/Ningbo v1.0.0 (PhysioNet), and MESA
polysomnography (National Sleep Research Resource, under a data use agreement). Teachers are open-weight
models (Qwen2.5-72B, Qwen2.5-VL-72B, Qwen3-VL-32B, MedGemma-27B) run locally; no data leave the compute
environment.

## Licence

MIT (see `LICENSE`).
