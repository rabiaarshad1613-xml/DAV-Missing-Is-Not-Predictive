"""Run the full pipeline end to end:  python src/run_all.py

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
    print(f"\n========== {step} ==========")
    runpy.run_path(str(HERE / step), run_name="__main__")
    rows.append(f"{step},{time.time() - t:.0f}")
    print(f"({time.time() - t:.0f}s)")
rows.append(f"total,{time.time() - start:.0f}")
(HERE.parent / "results" / "runtime.csv").write_text("\n".join(rows) + "\n")
print(f"\nAll steps finished in {(time.time() - start) / 60:.1f} minutes.")
