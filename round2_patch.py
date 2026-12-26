"""One-time helper: applies the Round-2 figure, code and documentation fixes.

Run once from the project folder:   python round2_patch.py
Running it again is safe. Delete this file afterwards.
"""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, DATA = ROOT / "src", ROOT / "data"


def change(path, old, new, label):
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"already done  {label}")
    elif text.count(old) == 1:
        path.write_text(text.replace(old, new), encoding="utf-8")
        print(f"changed       {label}")
    else:
        print(f"PROBLEM       {label}: expected text not found in {path.name}")


# ------------------------------------------------------------------- figures
change(SRC / "06_protocol_comparison.py", 'sub["cost_per_1000"]), ref) * 1.32',
       'sub["cost_per_1000"]), ref) * 1.45', "Fig. 5 wider x-axis (R1-m3)")
change(SRC / "03_model.py",
       'ax.text(0.98, yte.mean() + 0.01, f"prevalence {yte.mean():.3f}", ha="right", fontsize=5.5)',
       'ax.text(0.98, yte.mean() - 0.02, f"prevalence {yte.mean():.3f}", ha="right", va="top",\n'
       '        fontsize=5.5)', "Fig. 3(a) prevalence label (R1-m3)")

# ----------------------------------------------------------- stay-ID assertion
split_line = ("tr, va = train_test_split(dev, test_size=0.2, stratify=y[dev], "
              "random_state=SEED)\n")
change(SRC / "05_icu_model.py", split_line + "split = pd.DataFrame(", split_line +
       '# every stay ID is unique, and no stay is shared by sets A, B, C or by the splits\n'
       'set_ids = {s: set(rid[(meta["set"] == s).to_numpy()]) for s in "abc"}\n'
       'assert len(set(rid)) == len(rid)\n'
       'assert not (set_ids["a"] & set_ids["b"]) and not (set_ids["a"] & set_ids["c"])\n'
       'assert not (set_ids["b"] & set_ids["c"])\n'
       'assert not (set(rid[tr]) & set(rid[va]))\n'
       'assert not (set(rid[tr]) & set(rid[te])) and not (set(rid[va]) & set(rid[te]))\n'
       "split = pd.DataFrame(", "stay-ID assertions in 05 (R1-M3)")

# -------------------------------------------------------------------- run_all
(SRC / "run_all.py").write_text('''"""Run the full pipeline end to end:  python src/run_all.py

Steps 1-3 and 7: diabetes. Steps 4-6, 8 and 9: PhysioNet 2012 ICU data, the
naive-vs-ours comparison and timing; skipped if data/physionet2012/ is missing.
Seconds per step are saved to results/runtime.csv.
"""
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ICU = HERE.parent / "data" / "physionet2012"
steps = ["01_audit.py", "02_eda.py", "03_model.py"]
if ICU.exists() and any(ICU.iterdir()):
    steps += ["04_icu_prepare.py", "05_icu_model.py", "06_protocol_comparison.py",
              "07_round2_diabetes.py", "08_round2_icu.py", "09_round2_protocol_timing.py"]
else:
    print("data/physionet2012/ not found: skipping the ICU steps.")
    steps += ["07_round2_diabetes.py"]
rows = ["step,seconds"]
start = time.time()
for step in steps:
    t = time.time()
    print(f"\\n========== {step} ==========")
    runpy.run_path(str(HERE / step), run_name="__main__")
    rows.append(f"{step},{time.time() - t:.0f}")
    print(f"({time.time() - t:.0f}s)")
rows.append(f"total,{time.time() - start:.0f}")
(HERE.parent / "results" / "runtime.csv").write_text("\\n".join(rows) + "\\n")
print(f"\\nAll steps finished in {(time.time() - start) / 60:.1f} minutes.")
''', encoding="utf-8")
print("written       src/run_all.py with steps 7-9 and runtime log (R2-m6)")


# ------------------------------------------------------------------ checksums
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


files = ["diabetic_data.csv", "IDS_mapping.csv"] + [
    f"physionet2012/{n}" for n in ("set-a.tar.gz", "set-b.tar.gz", "set-c.tar.gz",
                                   "Outcomes-a.txt", "Outcomes-b.txt", "Outcomes-c.txt")]
found = {f: sha(DATA / f) for f in files if (DATA / f).exists()}
for f in files:
    print(f"{'hashed ' if f in found else 'MISSING'}       {f}")
table = "\n".join(f"| `data/{f}` | {(DATA / f).stat().st_size:,} | `{h}` |"
                  for f, h in found.items())

(ROOT / "DATA.md").write_text(f"""# Data: download steps, checksums and collection summary

The raw data are not committed. Download them from the official sources and check the hashes.

## 1. Download

**UCI Diabetes 130-US Hospitals (CC BY 4.0)**

1. Open https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
2. Click **Download** and extract the zip.
3. Put `diabetic_data.csv` and `IDS_mapping.csv` in `data/`.

**PhysioNet/CinC Challenge 2012, v1.0.0 (Open Data Commons Attribution License v1.0)**

1. Open https://physionet.org/content/challenge-2012/1.0.0/ and scroll to **Files**.
2. Download `set-a.tar.gz`, `set-b.tar.gz`, `set-c.tar.gz`, `Outcomes-a.txt`,
   `Outcomes-b.txt` and `Outcomes-c.txt` into `data/physionet2012/`.
3. Do not extract the archives; the code reads them directly.

## 2. SHA-256 checksums

| File | Bytes | SHA-256 |
|---|---|---|
{table}

Check them in PowerShell:

```powershell
Get-ChildItem data -Recurse -File | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path
```

or on macOS / Linux: `find data -type f -exec sha256sum {{}} +`

## 3. Data-collection summary

| | UCI Diabetes 130-US | PhysioNet 2012 |
|---|---|---|
| Modality | Secondary, de-identified clinical database extract | Secondary, de-identified ICU records |
| Target population | Adult diabetic inpatients in the US | Adult ICU patients |
| Sampling frame | 130 participating US hospitals and networks, 1999-2008; stays of 1-14 days with laboratory tests and medications | ICU stays of at least 48 h in four unit types |
| Unit of observation | One inpatient encounter (patients repeat) | One ICU stay |
| Size | 101,766 encounters, 71,518 patients; 99,340 encounters after cleaning | 12,000 stays (three sets of 4,000) |
| Outcome | Readmission within 30 days, 11.4% | In-hospital death, 14.2% |
| Licence | CC BY 4.0 | Open Data Commons Attribution v1.0 |
| Missing-value forms | `?`, NULL / Not Mapped ID codes, tests not ordered (`None`) | `-1` code, variables never measured, ventilation recorded only as 1 |
| Main audit findings | Weight 96.9%, HbA1c 83.3%, specialty 49.1% absent; recording rates differ by race; 46.2% of rows come from repeat patients | Height hidden by `-1` in 47.7%; 5,725 implausible values; troponin names differ from the documentation (7,429 values); 2,403 rows without a variable name |
| Held-out test | 19,773 encounters, patients never in development | Set C, 4,000 stays |
| Cannot be checked | Hospital effects, time drift, readmission outside the network | Time drift, other hospitals |

More detail on the diabetes data is in [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).
""", encoding="utf-8")
print("written       DATA.md (R2-M3, R2-m6)")

prov = ROOT / "DATA_PROVENANCE.md"
if "diabetic_data.csv" in found:
    change(prov, "`<fill in: see command below>`", f"`{found['diabetic_data.csv']}`",
           "checksum placeholder 1")
if "IDS_mapping.csv" in found:
    change(prov, "`<fill in>`", f"`{found['IDS_mapping.csv']}`", "checksum placeholder 2")

# --------------------------------------------------------------------- README
readme = ROOT / "README.md"
change(readme, "Checksums, download dates and the full collection forensics are in "
       "[`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).",
       "Download steps, SHA-256 checksums and a side-by-side collection summary of both datasets "
       "are in [`DATA.md`](DATA.md). The full diabetes forensics are in "
       "[`DATA_PROVENANCE.md`](DATA_PROVENANCE.md).", "README data links")
change(readme, "It runs steps 4–6 (ICU replication and protocol comparison) only if "
       "`data/physionet2012/` exists.",
       "Step 7 (Round-2 diabetes experiments) also always runs. Steps 4–6, 8 and 9 (ICU "
       "replication, protocol comparison and timing) run only if `data/physionet2012/` exists.",
       "README step list")
change(readme, "about 10–20 minutes on a laptop with the default 1,000 bootstrap resamples.",
       "about 15–20 minutes for all nine steps on a 4-core laptop with the default 1,000 "
       "bootstrap resamples. Seconds per step are saved to `results/runtime.csv`.",
       "README runtime (R2-m6)")
row = "| `src/evaluation.py`, `src/common.py` |"
change(readme, row,
       "| `src/07_round2_diabetes.py` | Diabetes | r2_ablation_*, r2_split_stability_decisions, "
       "r2_subgroup_holm, r2_subgroup_calibration, r2_hba1c_thresholds |\n"
       "| `src/08_round2_icu.py` | ICU | r2_icu_* (paired ablation, recalibration, Holm, subgroup "
       "calibration, threshold transport) |\n"
       "| `src/09_round2_protocol_timing.py` | Both | r2_protocol_*, r2_race_ablation_recall, "
       "r2_latency |\n" + row, "README script table")
print("\nDone. If no line says PROBLEM or MISSING, continue with the full run.")