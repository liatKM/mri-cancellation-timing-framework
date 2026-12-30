"""Simulation tables and figures of the paper.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [paper_tables]
from openpyxl.utils import get_column_letter
from scipy import stats

POLICIES = ["SF", "S1", "S2", "S2LT", "S3", "S4", "S5", "SLT"]
CURVE_SEEDS = [2026, 2027, 2028, 2029, 2030]

# ── Simulation runs ──────────────────────────────────────────────────────────────
final = pd.read_csv("final_simulation_runs.csv")
extra = pd.read_csv("extra_simulation_runs.csv")
step26 = pd.read_csv("step26_runs.csv")
nocap = pd.read_csv("step26_nocap.csv")
itt = pd.read_csv("step26_itt.csv")
s2lt = pd.read_csv("s2lt_runs.csv")
s2lt_itt = pd.read_csv("s2lt_itt.csv")


def add_measures(d, s0):
    """Paper measures. Changes are relative to the S0 run given in s0."""
    d = d.copy()
    d["moved"] = 100 * d["success_rate_eligible"]
    d["free"] = 100 * d["capacity_fill_reschedules"] / d["eligible_requests"]
    d["on_prediction"] = 100 * d["overbooking_reschedules"] / d["eligible_requests"]
    d["waiting"] = 100 * d["mean_LT_reduction_all_eligible"] / d["mean_original_LT_all_eligible"]
    d["lt_days"] = d["mean_LT_reduction_all_eligible"]
    d["exams"] = 100 * (d["simulated_arrivals"] / s0["simulated_arrivals"] - 1)
    d["utilization"] = 100 * d["capacity_utilization_rate"]
    d["overload"] = 100 * (d["actual_overload_slots"] / s0["actual_overload_slots"] - 1)
    d["excess"] = 100 * (d["excess_arrivals_beyond_capacity"] / s0["excess_arrivals_beyond_capacity"] - 1)
    by_prediction = ~d["scenario"].isin(["S0", "SF"])       # S0 and SF use no prediction
    d["predicted_risk"] = (100 * d["mean_predicted_overload"]).where(by_prediction)
    d["actual_risk"] = (100 * d["actual_overload_rate_policy_slots"]).where(by_prediction)
    return d


def mean_ci(v):
    """Mean over the seeds and the half-width of its 95% t interval."""
    v = pd.Series(v, dtype=float).dropna()
    if len(v) < 2:
        return v.mean(), np.nan
    return v.mean(), stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# Main set: 90-day window, central settings, all policies, thresholds and seeds
main = final[(final["window"] == 90) & (final["reserve_mode"] == "buffer")
             & (final["buffer_q"].astype(str) == "0.75") & (final["lt_effect"] == 1.0)
             & (final["window_min_days"] == 7)]
cols = [c for c in final.columns if c in step26.columns]
main = pd.concat([main[cols], step26.loc[step26["block"].isin(["C_slt_curve", "D_seeds"]), cols],
                  s2lt.loc[(s2lt["scenario"] == "S2LT") & ~s2lt["itt"].astype(bool), cols]])
main = main.drop_duplicates(["scenario", "threshold", "seed"])
s0_90 = main[main["scenario"] == "S0"].iloc[0]          # S0 is the same in every seed
main = add_measures(main, s0_90)
at15 = main[(main["threshold"] == 0.15) & main["scenario"].isin(POLICIES)]

# ── Table 12 ─────────────────────────────────────────────────────────────────────
MEASURES = [("Moved earlier (% of eligible)", "moved"), ("  into free minutes", "free"),
            ("  on prediction", "on_prediction"), ("Reduction in waiting days (%)", "waiting"),
            ("Mean LT reduction (days)", "lt_days"), ("Exams in the window, change vs S0 (%)", "exams"),
            ("Scanner utilization (%)", "utilization"),
            ("Overloaded scanner-hours, change vs S0 (%)", "overload"),
            ("Excess minutes, change vs S0 (%)", "excess"),
            ("Predicted overload risk (%)", "predicted_risk"), ("Hours actually overloaded (%)", "actual_risk")]
means = at15.groupby("scenario")[[c for _, c in MEASURES]].mean()
means.loc["S0"] = [0, 0, 0, 0, 0, 0, 100 * s0_90["capacity_utilization_rate"], 0, 0, np.nan, np.nan]
table12 = means.loc[["S0"] + POLICIES].T
table12.index = [n for n, _ in MEASURES]
rows = []
for sc in POLICIES:
    g = at15[at15["scenario"] == sc]
    r = {"Policy": sc, "Seeds": g["seed"].nunique()}
    for n, c in MEASURES:
        r[n.strip()] = mean_ci(g[c])[1]
    rows.append(r)
table12_ci = pd.DataFrame(rows).set_index("Policy")

# ── Table S14: Monte Carlo standard errors ───────────────────────────────────────
rows = []
for sc in POLICIES:
    g = at15[at15["scenario"] == sc]
    r = {"Policy": sc}
    for c, n in [("waiting", "Reduction in waiting days (%)"), ("overload", "Overloaded hours vs S0 (%)")]:
        for stat in ["mean", "sem"]:
            for k in [5, 10]:
                r[f"{n}, {'mean' if stat == 'mean' else 'SE'}, {k} seeds"] = \
                    getattr(g.loc[g["seed"] < 2026 + k, c], stat)()
    rows.append(r)
table_s14 = pd.DataFrame(rows).set_index("Policy")

# ── Table S15: fixed cohort ──────────────────────────────────────────────────────
ITT_ROWS = [("median_days_to_service_served", "Median days to service"),
            ("mean_days_to_service_served", "Mean days to service"),
            ("served_within_21d_pct", "Served within 21 days (%)"),
            ("served_within_60d_pct", "Served within 60 days (%)"),
            ("served_within_90d_pct", "Served within 90 days (%)"),
            ("served_by_end_pct", "Served by the end of the data (%)"),
            ("unserved_at_window_end_plus_0d_pct", "Not yet served, 0 days after the window (%)"),
            ("unserved_at_window_end_plus_30d_pct", "Not yet served, 30 days after the window (%)"),
            ("unserved_at_window_end_plus_60d_pct", "Not yet served, 60 days after the window (%)"),
            ("unserved_at_window_end_plus_90d_pct", "Not yet served, 90 days after the window (%)")]
table_s15 = (pd.concat([itt, s2lt_itt]).drop_duplicates("scenario").set_index("scenario")
             .loc[["S0"] + POLICIES, [c for c, _ in ITT_ROWS]].T)
table_s15.index = [n for _, n in ITT_ROWS]

# ── Table S4: sensitivity analyses ───────────────────────────────────────────────
P5 = ["SF", "S1", "S3", "S5", "SLT"]
f30, s30 = final[final["window"] == 30], step26[step26["window"] == 30]
s0_30 = f30[f30["scenario"] == "S0"].iloc[0]


def s4_row(name, parts, s0):
    d = pd.concat([p[[c for c in parts[0].columns if c in p.columns]] for p in parts])
    d = add_measures(d, s0).drop_duplicates("scenario").set_index("scenario").reindex(P5)
    return [name] + d["waiting"].tolist() + d["overload"].tolist()


rows = []
for name, a in [("Main configuration", "30-day reference"), ("Reserve at the mean", "Buffer at the mean"),
                ("Reserve at the 90th percentile", "Buffer at q90"),
                ("Perfect foresight, no reserve", "Reserve: preplaced (perfect foresight)"),
                ("No foresight, no reserve", "Reserve: realtime (no reserve)"),
                ("LT effect weight 0.5", "LT effect 0.5"), ("LT effect weight 0", "LT effect 0"),
                ("Earliest offered slot after 3 days", "Earliest offered slot 3 days"),
                ("Earliest offered slot after 1 day", "Earliest offered slot 1 day")]:
    g = f30[f30["sensitivity"] == a]
    ref = g[g["scenario"] == "S0"]
    rows.append(s4_row(name, [g, s30[s30["label"] == a]], ref.iloc[0] if len(ref) else s0_30))
for k in ["0.85", "1.15"]:
    g = extra[extra["block"] == "C_duration_" + k]
    rows.append(s4_row(f"Exam durations x {k}", [g, s30[s30["label"] == "Durations x" + k]],
                       g[g["scenario"] == "S0"].iloc[0]))
for a in ["Acceptance 75%", "Acceptance 50%", "Booking retained, no same-day shift",
          "Generator without Stage 1", "Generator recalibrated to 2023"]:
    rows.append(s4_row(a, [s30[s30["label"] == a]], s0_30))
one = main[(main["seed"] == 2026) & (main["threshold"] == 0.15)]
rows.append(s4_row("90 days: main configuration", [one], s0_90))
rows.append(s4_row("90 days: no rounding of the probabilities",
                   [extra[extra["block"] == "B_no_rounding"],
                    step26[step26["label"].str.startswith("No rounding")]], s0_90))
rows.append(s4_row("90 days: no limit on the prediction-based search", [nocap], s0_90))
table_s4 = pd.DataFrame(rows, columns=["Analysis"] + [f"Waiting (%), {p}" for p in P5]
                        + [f"Overload vs S0 (%), {p}" for p in P5]).set_index("Analysis")

# ── Values of Figures 7 and 8, and the comparison at equal overload ──────────────
curve = main[main["seed"].isin(CURVE_SEEDS) & main["scenario"].isin(POLICIES)]
by_threshold = curve.pivot_table(index="threshold", columns="scenario",
                                 values=["waiting", "overload"]).reindex(columns=POLICIES, level=1)


def first_crossing(d, target):
    """Waiting reduction where the curve of one seed first reaches the target overload change."""
    d = d.sort_values("threshold")
    x, y = d["overload"].to_numpy(), d["waiting"].to_numpy()
    for k in range(len(x) - 1):
        if (x[k] - target) * (x[k + 1] - target) <= 0 and x[k] != x[k + 1]:
            return y[k] + (target - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k])
    return np.nan


rows = []
for target in [0, 1, 2]:
    for sc in POLICIES[1:]:
        v = pd.Series([first_crossing(g, target) for _, g in curve[curve["scenario"] == sc].groupby("seed")])
        m, h = mean_ci(v)
        rows.append({"Overloaded hours vs S0": f"+{target}%", "Policy": sc, "Reduction in waiting days (%)": m,
                     "95% CI low": m - h, "95% CI high": m + h, "Seeds that reach it": int(v.notna().sum())})
equal = pd.DataFrame(rows)

xlsx = "Paper_Simulation_Tables.xlsx"
with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
    for name, t, digits in [("Table 12", table12, 1), ("Table 12, CI half-width", table12_ci, 2),
                            ("Table S4", table_s4, 1), ("Table S14", table_s14, 3),
                            ("Table S15", table_s15, 1), ("Figures 7 and 8", by_threshold, 1),
                            ("Equal overload", equal, 1)]:
        t.round(digits).to_excel(w, sheet_name=name, index=name != "Equal overload")
        ws = w.sheets[name]
        ws.column_dimensions["A"].width = 50
        for j in range(2, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(j)].width = 15


print(table12.round(1).to_string())


# %% [figure_7]
SCENARIO_COLORS.update({"S2LT": "#0b5c3f"})
# ============================================================
# Figure 7 (Fig_Threshold_Benefit_Risk.png)
# Benefit and risk against the overload threshold, 90-day window, five seeds (2026 to 2030),
# central settings. Reads final_simulation_runs.csv (S0 to S5) and step26_runs.csv (SLT,
# block C). Each point is the mean over the seeds and the bar its 95% MC interval
# (t distribution). SF does not use the threshold and is shown once at the left edge.
# ============================================================
import matplotlib.pyplot as plt
from scipy import stats

CURVE_SEEDS = [2026, 2027, 2028, 2029, 2030]

fr7 = final.copy()
fr7 = fr7[(fr7["window"] == 90) & (fr7["reserve_mode"] == "buffer")
          & (fr7["buffer_q"].astype(str) == "0.75") & (fr7["lt_effect"] == 1.0)
          & (fr7["window_min_days"] == 7) & fr7["seed"].isin(CURVE_SEEDS)]
s26 = pd.concat([step26, s2lt])
s26 = s26[s26["block"].isin(["C_slt_curve", "main15", "curve"]) & s26["seed"].isin(CURVE_SEEDS)]
cols = ["scenario", "threshold", "seed", "mean_LT_reduction_all_eligible",
        "mean_original_LT_all_eligible", "actual_overload_slots"]
runs7 = (pd.concat([fr7[cols], s26[cols]])
         .drop_duplicates(subset=["scenario", "threshold", "seed"]).copy())

# S0 of the same seed is the reference of every run
s0_ref = runs7[runs7["scenario"] == "S0"].drop_duplicates("seed").set_index("seed")["actual_overload_slots"]
runs7["waiting_removed_pct"] = (100 * runs7["mean_LT_reduction_all_eligible"]
                                / runs7["mean_original_LT_all_eligible"])
runs7["overload_change_pct"] = 100 * (runs7["actual_overload_slots"]
                                      / runs7["seed"].map(s0_ref) - 1)

MARKERS = {"S1": "o", "S2": "s", "S3": "^", "S4": "v", "S5": "D", "SLT": "X", "S2LT": "p"}
COLORS = {**SCENARIO_COLORS, "SLT": SCENARIO_COLORS.get("SLT", "#4a4a4a")}
CURVE = ["S1", "S2", "S2LT", "S3", "S5", "SLT"]
panels = [("waiting_removed_pct", "Reduction in waiting days (%)"),
          ("overload_change_pct", "Change in overloaded scanner-hours vs S0 (%)")]


def mean_ci(v):
    v = v.dropna()
    n, m = len(v), v.mean()
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return m, h


def summarize(sc, col):
    d = runs7[runs7["scenario"] == sc]
    rows = [(thr, *mean_ci(g[col])) for thr, g in d.groupby("threshold")]
    return pd.DataFrame(rows, columns=["threshold", "mean", "half"]).sort_values("threshold")


def label_offsets(ends, ax, min_gap=0.045):
    """Vertical offsets in points for the end labels, so close labels do not overlap."""
    lo, hi = ax.get_ylim()
    span = hi - lo
    order = sorted(ends, key=lambda sc: ends[sc][1])
    # Group labels whose end points are close, then spread each group evenly around its points
    groups, current = [], [order[0]]
    for prev, sc in zip(order[:-1], order[1:]):
        if (ends[sc][1] - ends[prev][1]) / span < min_gap:
            current.append(sc)
        else:
            groups.append(current)
            current = [sc]
    groups.append(current)
    offsets = {}
    for g in groups:
        for i, sc in enumerate(g):
            offsets[sc] = (i - (len(g) - 1) / 2) * 10
    return offsets


sf_runs = runs7[runs7["scenario"] == "SF"].drop_duplicates(subset=["seed"])

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
for ax, (col, ylabel) in zip(axes, panels):
    ends = {}
    for sc in CURVE:
        s = summarize(sc, col)
        ax.errorbar(100 * s["threshold"], s["mean"], yerr=s["half"], lw=2, capsize=3,
                    color=COLORS[sc], marker=MARKERS[sc], ms=7,
                    markeredgecolor="white", markeredgewidth=1.5, label=sc)
        ends[sc] = (100 * s["threshold"].iloc[-1], s["mean"].iloc[-1])
    s4 = summarize("S4", col)
    ax.errorbar(100 * s4["threshold"], s4["mean"], yerr=s4["half"], fmt=MARKERS["S4"], ms=8,
                capsize=3, color=COLORS["S4"], markeredgecolor="white",
                markeredgewidth=1.5, zorder=4, label="S4 (15%, 25%)")
    m, h = mean_ci(sf_runs[col])
    ax.errorbar([8], [m], yerr=[h], fmt="P", ms=9, capsize=3, color=COLORS["SF"],
                markeredgecolor="white", markeredgewidth=1.5, zorder=4, label="SF: free capacity only")
    ax.annotate("SF", (8, m), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks([10, 15, 20, 25, 30, 35])
    ax.set_xlabel("Overload risk threshold (%)")
    ax.set_ylabel(ylabel)
    ax.grid(False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    # End labels, after the axis limits are set
    offs = label_offsets(ends, ax)
    for sc, (x, y) in ends.items():
        ax.annotate(sc, (x, y), xytext=(6, offs[sc]), textcoords="offset points",
                    va="center", fontsize=9)

axes[0].legend(frameon=False, fontsize=9, loc="upper left")
plt.tight_layout()
plt.savefig("Fig_Threshold_Benefit_Risk.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# Values behind the figure, for checking against the text
print("Mean over five seeds, by threshold")
display(runs7[runs7["scenario"].isin(CURVE + ["S4"])]
        .pivot_table(index="threshold", columns="scenario",
                     values=["waiting_removed_pct", "overload_change_pct"]).round(1))


# %% [figure_8]
# ============================================================
# Figure 8: reduction in waiting days against the realized change in
# overloaded scanner-hours (Fig_Benefit_Overload_Frontier.png)
# 90-day window, five seeds (2026 to 2030), central settings, thresholds 10% to 35%.
# Panel (a): each policy is a line through its thresholds, with the reduction in waiting
# days on the x axis and the change in overloaded hours on the y axis. Each point is the
# mean over the seeds with 95% MC intervals (t distribution) on both axes. SF and S0 do
# not use the threshold and are shown as single points.
# Panel (b): reduction in waiting days with overloaded hours held at the level of S0,
# interpolated along the threshold curve of each seed, as in the text.
# Reads final_simulation_runs.csv (S0 to S5) and step26_runs.csv (SLT, block C), as in
# Figure 7.
# ============================================================
import matplotlib.pyplot as plt
from scipy import stats

CURVE_SEEDS = [2026, 2027, 2028, 2029, 2030]

fr = final.copy()
fr = fr[(fr["window"] == 90) & (fr["reserve_mode"] == "buffer")
        & (fr["buffer_q"].astype(str) == "0.75") & (fr["lt_effect"] == 1.0)
        & (fr["window_min_days"] == 7) & fr["seed"].isin(CURVE_SEEDS)]
s26 = pd.concat([step26, s2lt])
s26 = s26[s26["block"].isin(["C_slt_curve", "main15", "curve"]) & s26["seed"].isin(CURVE_SEEDS)]
cols = ["scenario", "threshold", "seed", "mean_LT_reduction_all_eligible",
        "mean_original_LT_all_eligible", "actual_overload_slots"]
runs = (pd.concat([fr[cols], s26[cols]])
        .drop_duplicates(subset=["scenario", "threshold", "seed"]).copy())

# S0 of the same seed is the reference of every run
s0_ref = (runs[runs["scenario"] == "S0"].drop_duplicates("seed")
          .set_index("seed")["actual_overload_slots"])
runs["waiting_removed_pct"] = (100 * runs["mean_LT_reduction_all_eligible"]
                               / runs["mean_original_LT_all_eligible"])
runs["overload_change_pct"] = 100 * (runs["actual_overload_slots"]
                                     / runs["seed"].map(s0_ref) - 1)


def mean_ci(v):
    """Mean over the seeds and the half-width of its 95% t interval."""
    v = v.dropna()
    n, m = len(v), v.mean()
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    return m, h


def curve(sc):
    """One row per threshold: means and half-widths of both measures."""
    rows = []
    for thr, g in runs[runs["scenario"] == sc].groupby("threshold"):
        x, hx = mean_ci(g["overload_change_pct"])
        y, hy = mean_ci(g["waiting_removed_pct"])
        rows.append((thr, x, hx, y, hy))
    return pd.DataFrame(rows, columns=["threshold", "x", "hx", "y", "hy"]).sort_values("threshold")


MARKERS = {"S1": "o", "S2": "s", "S3": "^", "S4": "v", "S5": "D", "SLT": "X", "S2LT": "p"}
COLORS = {**SCENARIO_COLORS, "SLT": SCENARIO_COLORS.get("SLT", "#4a4a4a")}
CURVE = ["S1", "S2", "S2LT", "S3", "S5", "SLT"]

def at_equal_overload(d, target=0.0):
    """Reduction in waiting days where the threshold curve of one seed first reaches the
    target change in overloaded hours, by linear interpolation between thresholds.
    Returns NaN when the curve does not reach the target within the tested thresholds."""
    d = d.sort_values("threshold")
    x, y = d["overload_change_pct"].values, d["waiting_removed_pct"].values
    for k in range(len(x) - 1):
        if (x[k] - target) * (x[k + 1] - target) <= 0 and x[k] != x[k + 1]:
            return y[k] + (target - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k])
    return np.nan


sf = runs[runs["scenario"] == "SF"].drop_duplicates(subset=["seed"])
sf_x, sf_hx = mean_ci(sf["overload_change_pct"])
sf_y, sf_hy = mean_ci(sf["waiting_removed_pct"])
curves = {sc: curve(sc) for sc in CURVE + ["S4"]}

# Equal-overload comparison: overloaded hours held at the level of S0
eq_rows = []
for sc in ["S1", "S2", "S2LT", "S3", "S4", "S5", "SLT"]:
    vals = pd.Series([at_equal_overload(g) for _, g in runs[runs["scenario"] == sc].groupby("seed")])
    m, h = mean_ci(vals)
    eq_rows.append((sc, m, h, vals.notna().sum()))
eq = pd.DataFrame(eq_rows, columns=["scenario", "mean", "half", "n_seeds"])
eq = pd.concat([pd.DataFrame([("S0", 0.0, 0.0, len(sf)), ("SF", sf_y, sf_hy, len(sf))],
                             columns=eq.columns), eq])
# Policies in the order of the paper, S0 first
POLICY_ORDER = ["S0", "SF", "S1", "S2", "S2LT", "S3", "S4", "S5", "SLT"]
eq = eq.set_index("scenario").loc[POLICY_ORDER].reset_index()

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

# Panel (a): realized overload against benefit across all thresholds
ax = axes[0]
for sc in CURVE:
    c = curves[sc]
    ax.errorbar(c["y"], c["x"], xerr=c["hy"], yerr=c["hx"], lw=2, capsize=2,
                color=COLORS[sc], marker=MARKERS[sc], ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=sc)
c4 = curves["S4"]
ax.errorbar(c4["y"], c4["x"], xerr=c4["hy"], yerr=c4["hx"], fmt=MARKERS["S4"], ms=8,
            capsize=2, color=COLORS["S4"], markeredgecolor="white", markeredgewidth=1.5,
            zorder=4, label="S4 (15%, 25%)")
ax.errorbar([sf_y], [sf_x], xerr=[sf_hy], yerr=[sf_hx], fmt="P", ms=10, capsize=2,
            color=COLORS["SF"], markeredgecolor="white", markeredgewidth=1.5, zorder=5,
            label="SF: free capacity only")
ax.scatter([0], [0], marker="*", s=180, color="black", zorder=5, label="S0: recorded schedule")
for sc, dx in [("S1", 8), ("S2", 8), ("S2LT", -8)]:
    r = curves[sc].iloc[-1]
    ax.annotate("35%", (r["y"], r["x"]), xytext=(dx, 0), textcoords="offset points",
                ha="left" if dx > 0 else "right", va="center", fontsize=8, color=COLORS[sc])
ax.set_xlabel("Reduction in waiting days (%)")
ax.set_ylabel("Change in overloaded scanner-hours vs S0 (%)")
ax.set_title("(a) Benefit and realized overload, thresholds 10% to 35%", fontsize=10, loc="left")

# Panel (b): reduction in waiting days with overloaded hours held at the level of S0,
# policies in the order of the paper from top to bottom
ax = axes[1]
ys = np.arange(len(eq))[::-1]
for yy, (_, r) in zip(ys, eq.iterrows()):
    if r["scenario"] == "S0":
        ax.scatter([0], [yy], marker="*", s=180, color="black", zorder=5)
    else:
        mk = "P" if r["scenario"] == "SF" else MARKERS[r["scenario"]]
        ax.errorbar([r["mean"]], [yy], xerr=[r["half"]], fmt=mk, ms=10, capsize=3,
                    color=COLORS[r["scenario"]], markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(f"{r['mean']:.1f}", (r["mean"] + r["half"], yy),
                xytext=(12 if r["scenario"] == "S0" else 6, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8)
ax.set_yticks(ys)
ax.set_yticklabels(eq["scenario"])
ax.set_ylim(-0.6, len(eq) - 0.4)
ax.set_xlim(-0.8, eq["mean"].max() + eq["half"].max() + 3)
ax.set_xlabel("Reduction in waiting days (%)")
ax.set_title("(b) At the overload level of S0", fontsize=10, loc="left")

for ax in axes:
    ax.grid(False)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

# One legend for panel (a), below the figure, so it does not cover the data
handles, labels = axes[0].get_legend_handles_labels()
LEGEND_ORDER = ["S0: recorded schedule", "SF: free capacity only", "S1", "S2", "S2LT", "S3",
                "S4 (15%, 25%)", "S5", "SLT"]
by_label = dict(zip(labels, handles))
labels = [lb for lb in LEGEND_ORDER if lb in by_label]
handles = [by_label[lb] for lb in labels]
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, -0.01))
plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.savefig("Fig_Benefit_Overload_Frontier.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()

# Values behind the figure, for checking against the text
print("Mean over five seeds, by threshold (x: overload change %, y: waiting reduction %)")
display(pd.concat({sc: curves[sc].set_index("threshold")[["x", "y"]].round(1)
                   for sc in CURVE + ["S4"]}, axis=1))
print(f"SF: overload change {sf_x:.1f}%, waiting reduction {sf_y:.1f}%")
print("\nPanel (b), overloaded hours held at the level of S0 (n_seeds: seeds whose curve reaches it)")
display(eq.round(1))
