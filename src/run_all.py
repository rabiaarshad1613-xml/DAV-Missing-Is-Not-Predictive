"""Run the full pipeline end to end:  python src/run_all.py

Steps 1-3: diabetes paper.  Steps 4-6: second dataset (PhysioNet 2012 ICU) and the
naive-vs-ours protocol comparison; skipped with a message if data/physionet2012/ is missing.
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
    steps += ["04_icu_prepare.py", "05_icu_model.py", "06_protocol_comparison.py"]
else:
    print("data/physionet2012/ not found: skipping steps 4-6 (second dataset).")
for step in steps:
    t = time.time()
    print(f"\n========== {step} ==========")
    runpy.run_path(str(HERE / step), run_name="__main__")
    print(f"({time.time() - t:.0f}s)")