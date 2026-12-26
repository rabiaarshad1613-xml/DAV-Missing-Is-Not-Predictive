# Data Provenance and Collection Sheet

Project: *Missing Is Not Predictive, but It Is Not Neutral* (AI-854, Fall 2026)
Maintainers: Rabia Arshad, Sadia Amin, Farhan

## 1. Source

| Item | Value |
|---|---|
| Dataset | Diabetes 130-US Hospitals for Years 1999-2008 |
| Repository | UCI Machine Learning Repository, dataset id 296 |
| URL | https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 |
| Original paper | B. Strack et al., "Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records," *BioMed Res. Int.*, 2014, Art. 781670, doi:10.1155/2014/781670 |
| Dataset citation | J. Clore, K. Cios, J. DeShazo, B. Strack (2014), UCI Machine Learning Repository |
| Licence | CC BY 4.0 (attribution required; we cite both entries above) |
| Files used | `diabetic_data.csv` (18.3 MB), `IDS_mapping.csv` (2.5 KB) |
| Downloaded | 6 December 2026 |
| SHA-256 `diabetic_data.csv` | `0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97` |
| SHA-256 `IDS_mapping.csv` | `f1bb82b471cb34649352597572c9b1fb00bd27f77b9f5a22a03dc3eb1039749e` |

To record the checksums so others can confirm they have the same files, run in PowerShell from the project folder:

```powershell
Get-FileHash data\diabetic_data.csv -Algorithm SHA256
Get-FileHash data\IDS_mapping.csv -Algorithm SHA256
```

The raw CSVs are **not** committed (see `.gitignore`). Download them from the URL above into `data/`.

## 2. Collection

| Item | Value |
|---|---|
| Collection modality | **Secondary** data. De-identified records extracted by the original authors from a clinical database covering 130 US hospitals and integrated delivery networks. We collected nothing ourselves. |
| Time span | 1999-2008 (no encounter dates are released) |
| Unit of observation | One inpatient encounter (hospital admission) of a patient with a diabetes diagnosis |
| Identifiers | `encounter_id` (unique per row), `patient_nbr` (repeats across a patient's encounters) |
| Inclusion criteria (original extraction) | Inpatient stay of 1-14 days, diabetic encounter, laboratory tests performed, medications administered |
| Target variable | `readmitted` ∈ {`<30`, `>30`, `NO`}; we model `<30` (readmitted within 30 days) vs. the rest |

## 3. Target population vs. sampling frame

* **Target population:** adult diabetic inpatients in the United States.
* **Sampling frame:** encounters at the participating hospitals only, with stays of 1-14 days in which labs and medications were recorded.
* **Not covered:**
  * stays shorter than 1 day or longer than 14 days
  * hospitals outside the database network
  * readmissions to hospitals outside the network, so the outcome is under-ascertained
  * care after 2008
* **Under-represented** (share of the cleaned cohort, N = 99,340): Hispanic 2.0% (2,017), Other 1.5% (1,471), Asian 0.6% (628). Race is missing for 2.2% (2,232).
* **Not available:** hospital/site identifier and dates. This rules out site-grouped and chronological validation.

## 4. Forensic quality audit (raw file, N = 101,766)

Produced by `src/01_audit.py`: `results/missingness_table.csv`, `results/audit_summary.csv`, Fig. 1.

| Field | Missing form | Rate | Likely mechanism |
|---|---|---|---|
| weight | explicit `?` | 96.9% | structural (rarely recorded) |
| max_glu_serum | `None` = test not ordered | 94.7% | MNAR (clinician decision) |
| A1Cresult | `None` = test not ordered | 83.3% | MNAR (clinician decision) |
| medical_specialty | explicit `?` | 49.1% | MAR given hospital (not verifiable) |
| payer_code | explicit `?` | 39.6% | MAR given hospital (not verifiable) |
| admission_type_id | hidden code (5, 6, 8 = Not Available / NULL / Not Mapped) | 10.2% | administrative |
| admission_source_id | hidden code (9, 15, 17, 20, 21) | 6.9% | administrative |
| discharge_disposition_id | hidden code (18, 25, 26) | 4.6% | administrative |
| race | explicit `?` | 2.2% | administrative |
| diag_3 / diag_2 / diag_1 | explicit `?` | 1.4% / 0.4% / 0.02% | coding gaps |

Other checks:

* **Recording rates differ by race**, which rules out MCAR. HbA1c was tested in 16% of Caucasian, 19% of African American and 24% of Hispanic encounters (`results/missing_by_race.csv`).
* **Duplicates:** 0 duplicate `encounter_id`s and 0 fully duplicated rows.
* **Repeat patients:** 16,773 patients have more than one encounter, together accounting for 47,021 encounters. The most encounters for one patient is 40.
* **Sentinels and saturation:** no negative or -999 values. `time_in_hospital` is capped at 14 days by the extraction rule, and 1.0% of stays sit at that cap.
* **Encoding trap:** pandas reads the string `None` as NaN by default. We load with `keep_default_na=False, na_values=["?"]`.

## 5. Cleaning log

Produced by `src/01_audit.py`: `results/cleaning_log.csv` and `results/cleaning_by_race.csv`.

| Step | Encounters | Patients | Readmit <30 d | Removed |
|---|---|---|---|---|
| 0. Raw file | 101,766 | 71,518 | 11,357 | - |
| 1. Drop expired / hospice discharges (IDs 11, 13, 14, 19, 20, 21): target undefined | 99,343 | 69,990 | 11,314 | 2,423 |
| 2. Drop gender = Unknown/Invalid | 99,340 | 69,987 | 11,314 | 3 |
| 3. Drop duplicate `encounter_id` | 99,340 | 69,987 | 11,314 | 0 |

No rows are dropped for missing values. Missingness is encoded instead, as a "Missing" category plus 9 binary recording indicators. Every race group keeps between 97.5% and 99.0% of its encounters.

## 6. Split and leakage controls

Produced by `src/03_model.py`: `results/split_info.csv`.

* We use a patient-grouped split (`GroupShuffleSplit` on `patient_nbr`, seed 42). No patient appears in more than one set, and this is checked with `assert` statements in the code.

  | Set | Encounters | Patients | Prevalence |
  |---|---|---|---|
  | Train | 63,462 | 44,791 | 11.35% |
  | Validation | 16,105 | 11,198 | 11.57% |
  | Test | 19,773 | 13,998 | 11.35% |

* Imputers, scalers and encoders sit inside scikit-learn pipelines and are fitted on training rows only.
* The validation set is used only to choose decision thresholds.
* A random encounter-level split is built **only** for the leakage experiment and is never used for reported model performance.

## 7. Ethics and privacy

* The data are de-identified by the original authors, and we make no attempt at re-identification.
* Race, sex and age are used for the subgroup audit. Race is also a model input, which is discussed in the paper's Ethics section.
* Results are associational. The paper states an explicit refused causal claim about HbA1c testing.

## 8. Reproducing every figure and table

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py             # seed 42, 1000 bootstrap resamples
```

| Script | Outputs |
|---|---|
| `src/01_audit.py` | Fig. 1, audit_summary, missingness_table, missing_by_race, cleaning_log, cleaning_by_race, clean.pkl |
| `src/02_eda.py` | Fig. 2, eda_rate_by_age, eda_rate_by_prior_inpatient, eda_a1c_by_diag, eda_simpson_check, eda_simpson_strata |
| `src/03_model.py` | Figs. 4-6, split_info, ablation_metrics, leakage_random_vs_grouped, split_stability, cost_sensitivity, decision_at_cost_ratio, subgroup_audit, lr_full_coefficients, key_numbers.json |

Fig. 3, the cleaning flow diagram, is drawn in LaTeX (TikZ) from the numbers in `cleaning_log.csv`.
