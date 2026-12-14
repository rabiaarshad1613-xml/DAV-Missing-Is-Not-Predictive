"""Step 2 - Diagnostic EDA (Fig. 2) incl. Simpson's-paradox check.

Outputs
  results/eda_rate_by_age.csv
  results/eda_a1c_by_diag.csv      HbA1c-tested vs not, stratified by primary diagnosis
  results/eda_simpson_check.csv    crude vs diagnosis-standardised difference
  figures/fig2_eda.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (C, IEEE_FULL, RES_DIR, load_id_mapping, build_features,
                    wilson_ci, set_style, savefig)

set_style()
d = pd.read_pickle(RES_DIR / "clean.pkl")
X, _ = build_features(d, load_id_mapping())
y = (d["readmitted"] == "<30").astype(int)
N = len(d)
print(f"Cleaned cohort: {N:,} encounters, 30-day readmission = {y.mean():.3%}")


def rate_table(key):
    g = pd.DataFrame({"k": key, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    p, lo, hi = wilson_ci(g["sum"], g["count"])
    g["rate"], g["lo"], g["hi"] = p, lo, hi
    return g


# (a) by age decade
age = rate_table(d["age"])
age.to_csv(RES_DIR / "eda_rate_by_age.csv")

# (b) prior inpatient visits
inp = d["number_inpatient"].clip(upper=4).map(lambda v: "4+" if v >= 4 else str(v))
inp_t = rate_table(inp).reindex(["0", "1", "2", "3", "4+"])
inp_t.to_csv(RES_DIR / "eda_rate_by_prior_inpatient.csv")

# (c) HbA1c tested vs not, stratified by primary diagnosis (Simpson check)
diag = X["diag_1_grp"].fillna("Missing")
top = diag.value_counts().index[:6]
rows = []
for g in list(top) + ["All"]:
    m = (diag == g) if g != "All" else np.ones(N, bool)
    for t in (0, 1):
        mm = m & (X["a1c_tested"] == t)
        k, n = y[mm].sum(), mm.sum()
        p, lo, hi = wilson_ci(k, n)
        rows.append({"diag": g, "a1c_tested": t, "k": k, "n": n,
                     "rate": float(p), "lo": float(lo), "hi": float(hi)})
a1c = pd.DataFrame(rows)
a1c.to_csv(RES_DIR / "eda_a1c_by_diag.csv", index=False)

# crude vs directly standardised (by primary diagnosis) difference
w = diag.value_counts(normalize=True)
strat = (pd.DataFrame({"diag": diag, "t": X["a1c_tested"], "y": y})
         .groupby(["diag", "t"])["y"].mean().unstack())
strat = strat.dropna()
std_diff = float(((strat[1] - strat[0]) * w.reindex(strat.index)).sum()
                 / w.reindex(strat.index).sum())
crude = float(y[X["a1c_tested"] == 1].mean() - y[X["a1c_tested"] == 0].mean())
strata_tab = pd.DataFrame({"not_tested": strat[0], "tested": strat[1],
                           "diff_tested_minus_not": strat[1] - strat[0],
                           "n": diag.value_counts().reindex(strat.index)})
strata_tab.sort_values("n", ascending=False).to_csv(RES_DIR / "eda_simpson_strata.csv")
print(strata_tab.round(4).to_string())
pd.Series({"crude_diff_tested_minus_not": crude,
           "diag_standardised_diff": std_diff,
           "n_strata_with_opposite_sign": int(((strat[1] - strat[0]) * np.sign(crude) < 0).sum())
           }).to_csv(RES_DIR / "eda_simpson_check.csv", header=["value"])
print(f"HbA1c tested - not tested: crude {crude:+.4f}, diagnosis-standardised {std_diff:+.4f}")

# =================================================================== FIG 2
fig, axes = plt.subplots(1, 3, figsize=(IEEE_FULL, 2.4),
                         gridspec_kw={"width_ratios": [1.1, 0.95, 1.3]})
base = y.mean() * 100

ax = axes[0]
xs = np.arange(len(age))
ax.errorbar(xs, age["rate"] * 100, yerr=[(age["rate"] - age["lo"]) * 100,
            (age["hi"] - age["rate"]) * 100], fmt="o", color=C["blue"],
            ms=4, capsize=2, lw=1)
ax.axhline(base, color=C["grey"], ls="--", lw=0.8)
ax.text(-0.3, base + 0.5, "cohort mean", fontsize=5.5, ha="left", color="#555")
ax.set_xticks(xs)
ax.set_xticklabels([a.strip("[)").split("-")[0] for a in age.index], fontsize=6)
ax.set_xlabel("Age band (lower bound, years)")
ax.set_ylabel("30-day readmission (%)")
ax.set_ylim(0, max(25, float(age["hi"].max() * 100) + 2))
top_y = ax.get_ylim()[1]
for xi, n in zip(xs, age["count"]):
    ax.text(xi, top_y * 0.97, f"{n/1000:.1f}k" if n >= 1000 else str(n), ha="center",
            va="top", fontsize=5, color="#555", rotation=90)
ax.set_title("(a) By age (95% Wilson CI, n per band)", loc="left")

ax = axes[1]
xs = np.arange(len(inp_t))
ax.bar(xs, inp_t["rate"] * 100, color=C["sky"], width=0.65)
ax.errorbar(xs, inp_t["rate"] * 100, yerr=[(inp_t["rate"] - inp_t["lo"]) * 100,
            (inp_t["hi"] - inp_t["rate"]) * 100], fmt="none", ecolor="#333", capsize=2, lw=0.8)
ax.set_xticks(xs)
ax.set_xticklabels([f"{i}\n" + (f"{n/1000:.0f}k" if n >= 10000 else
                    f"{n/1000:.1f}k" if n >= 1000 else str(int(n)))
                    for i, n in zip(inp_t.index, inp_t["count"])],
                   fontsize=5.5)
ax.set_ylim(0, None)
ax.set_xlabel("Inpatient visits in prior year (n below)")
ax.set_title("(b) By prior admissions", loc="left")

ax = axes[2]
order = list(top) + ["All"]
yy = np.arange(len(order))[::-1]
for t, col, lab, off in ((0, C["orange"], "HbA1c not tested", -0.15),
                         (1, C["blue"], "HbA1c tested", 0.15)):
    s = a1c[a1c["a1c_tested"] == t].set_index("diag").reindex(order)
    ax.errorbar(s["rate"] * 100, yy + off, xerr=[(s["rate"] - s["lo"]) * 100,
                (s["hi"] - s["rate"]) * 100], fmt="o", color=col, ms=3.5,
                capsize=1.5, lw=0.9, label=lab)
ax.set_yticks(yy)
ax.set_yticklabels([f"{g} (n={int((diag == g).sum()) if g != 'All' else N:,})" for g in order],
                   fontsize=6)
ax.set_xlim(0, None)
ax.set_xlabel("30-day readmission (%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=2)
ax.set_title("(c) HbA1c testing x primary diagnosis", loc="left")
fig.tight_layout()
savefig(fig, "fig2_eda")
print("Step 2 done.")
