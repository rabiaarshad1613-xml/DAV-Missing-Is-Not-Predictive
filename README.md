# Missing Is Not Predictive, but It Is Not Neutral

**AI-854 Data Analysis & Visualization: semester project (PNEC, NUST, Fall 2026)**
Rabia Arshad · Sadia Amin · Lt Cdr Farhan Touqeer

This project audits missing data, leakage, and decision costs in a 30-day diabetic readmission model. It then replicates the same protocol on a second, independent dataset (ICU in-hospital mortality) and compares the protocol step by step with a naive pipeline on the same held-out test sets.

---

## 1. Data sources (not included in this repository)

The raw data are **not committed**. Download them yourself from the official sources below and place the files exactly as shown in Section 2.

| Dataset | Source | Licence | Files you need |
|---|---|---|---|
| Diabetes 130-US Hospitals for Years 1999–2008 | UCI ML Repository, id 296: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 | CC BY 4.0 | `diabetic_data.csv`, `IDS_mapping.csv` |
| Predicting Mortality of ICU Patients: PhysioNet/CinC Challenge 2012 (v1.0.0) | PhysioNet: https://physionet.org/content/challenge-2012/1.0.0/ | Open Data Commons Attribution v1.0 | `set-a.tar.gz`, `set-b.tar.gz`, `set-c.tar.gz`, `Outcomes-a.txt`, `Outcomes-b.txt`, `Outcomes-c.txt` |

Citations:
- B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates," *BioMed Res. Int.*, 2014, Art. 781670, doi:10.1155/2014/781670.
- I. Silva et al., "Predicting in-hospital mortality of ICU patients: The PhysioNet/Computing in Cardiology Challenge 2012," *Computing in Cardiology*, vol. 39, pp. 245–248, 2012.
- A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, 101(23):e215–e220, 2000.

Download steps, SHA-256 checksums and a side-by-side collection summary of both datasets are in [`DATA.md`](DATA.md). The full diabetes forensics are in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).

## 2. Folder layout

```
DAV_Rabia_Sadia_Farhan/
├── data/                      <- create this; not in the repo
│   ├── diabetic_data.csv
│   ├── IDS_mapping.csv
│   └── physionet2012/
│       ├── set-a.tar.gz       (the .tar.gz files or the extracted set-a/ set-b/ set-c/ folders both work)
│       ├── set-b.tar.gz
│       ├── set-c.tar.gz
│       ├── Outcomes-a.txt
│       ├── Outcomes-b.txt
│       └── Outcomes-c.txt
├── src/                       <- all code
├── figures/                   <- generated figures (PNG + PDF)
├── results/                   <- generated tables (CSV / JSON)
├── requirements.txt
├── DATA_PROVENANCE.md
└── README.md
```

## 3. How to run it

Requires Python 3.10 or newer (tested with 3.13). From the project folder:

**Windows (PowerShell / VS Code terminal)**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/run_all.py
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py
```

`run_all.py` always runs steps 1–3 (diabetes). Step 7 (Round-2 diabetes experiments) also always runs. Steps 4–6, 8 and 9 (ICU replication, protocol comparison and timing) run only if `data/physionet2012/` exists.

- **Runtime:** about 15–20 minutes for all nine steps on a 4-core laptop with the default 1,000 bootstrap resamples. Seconds per step are saved to `results/runtime.csv`.
- **Quick test run** with 100 resamples:
  - PowerShell: `$env:N_BOOT=100; python src/run_all.py`
  - bash: `N_BOOT=100 python src/run_all.py`
- You can also run any single script, for example `python src/05_icu_model.py`. Run them in order the first time, because 05 and 06 read the cleaned file that 04 writes.
- Seed = 42 (`src/common.py`). All paths are relative to the project folder.

## 4. What each script produces

| Script | Dataset | Produces |
|---|---|---|
| `src/01_audit.py` | Diabetes | Fig. 1 (missingness audit); audit_summary, missingness_table, cleaning_log, cleaning_by_race, missing_by_race |
| `src/02_eda.py` | Diabetes | Fig. 2 / Fig. S1 (readmission by age, prior admissions, HbA1c × diagnosis with Simpson check) |
| `src/03_model.py` | Diabetes | Figs. 3–5 (models, decision/calibration = Fig. S2, subgroup audit); split_info, ablation_metrics, leakage_random_vs_grouped, split_stability, cost_sensitivity, decision_at_cost_ratio, subgroup_audit, key_numbers.json |
| `src/04_icu_prepare.py` | ICU | Fig. 7 (ICU audit); icu_audit_summary, icu_missingness, icu_measured_by_unit, icu_cleaning_log, icu_clean.pkl |
| `src/05_icu_model.py` | ICU | Fig. 8 (ICU results); ablation, SAPS-I baseline, stability, cost sensitivity, subgroup audit, leave-one-ICU-type-out transport check |
| `src/06_protocol_comparison.py` | Both | Fig. 9 (protocol ladder, Fig. 5 in the paper); protocol_ladder, protocol_paired_cost, protocol_notes |
| `src/07_round2_diabetes.py` | Diabetes | r2_ablation_*, r2_split_stability_decisions, r2_subgroup_holm, r2_subgroup_calibration, r2_hba1c_thresholds |
| `src/08_round2_icu.py` | ICU | r2_icu_* (paired ablation, recalibration, Holm, subgroup calibration, threshold transport) |
| `src/09_round2_protocol_timing.py` | Both | r2_protocol_*, r2_race_ablation_recall, r2_latency |
| `src/evaluation.py`, `src/common.py` | — | Shared settings (paths, seed, cost ratio), metrics, cluster bootstrap, threshold search |

## 5. Key design decisions

- **Leakage control.** The diabetes data use a patient-grouped split (train 64 / validation 16 / test 20). ICU sets A+B are used for development and set C is the held-out test. The validation set is used only to choose thresholds. All imputers, scalers and encoders sit inside scikit-learn Pipelines, so they are fitted on training rows only.
- **Forensic decoding of missing values.**
  - Diabetes: `?` means explicitly missing. `None` in the lab columns means the test was not performed, and is kept as its own category. ID codes meaning NULL / Not Available / Not Mapped are hidden missingness.
  - ICU: `-1` is a missing code. Values outside physiological ranges are removed. `TroponinI`/`TroponinT` are mapped to `TropI`/`TropT`. An absent MechVent value means "not ventilated". Rows with a blank variable name are ignored.
- **Exclusions.** Only rows whose target is undefined are removed: diabetes encounters that ended in death or hospice discharge, and gender Unknown/Invalid. No ICU stays are removed.
- **Cost assumption.** FN:FP = 5:1 (`COST_FN` in `src/common.py`), with a sensitivity analysis over ratios 1–10.
- **Uncertainty.** 95% CIs come from a patient-level cluster bootstrap. Paired bootstrap is used for the naive-vs-ours cost differences.
- **Naive pipeline (P0)** for the comparison: default parsing, columns with more than 30% missing dropped, median/mode imputation, random split, threshold 0.5.

## 6. Headline results (held-out test sets)

| | Diabetes readmission | ICU mortality |
|---|---|---|
| HGB AUPRC (prevalence) | 0.240 [0.218, 0.266] (0.113) | 0.580 [0.538, 0.622] (0.146) |
| Expected cost per 1,000, ours vs naive | 491 vs 564 | 322 vs 529 |
| Paired cost difference (ours − naive) | −73 [−91, −55] | −207 [−252, −164] |
| Recall gap on the missingness axis | HbA1c tested 0.23 vs not 0.34 | lactate not measured 0.73 vs measured 0.86 |

## 7. AI assistance

Claude (Anthropic) was used to generate the analysis code, an initial manuscript draft and figure styling, including for the revision. The authors ran all code, checked every number against the result files, and verified every reference.
