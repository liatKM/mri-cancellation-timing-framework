"""Descriptive analysis of cancellation timing.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [lead_time_windows]
TFC_LATE = 7       # Late cancellation: cancelled within this many days of the exam
TTC_EARLY = 21     # Early cancellation: cancelled within this many days of booking
MAX_DAY = 365      # Analysis range for lead time and timing
BIN_DAYS = 7       # Bin width for the heatmap and the lead-time histograms
LAST_BUCKET = 120  # Values at or above this are aggregated into one bucket

LT_COL = "DaysFromOrderDateToScheduledDate"
LT_WINDOWS = [("LT 0-7", 0, 7), ("LT 8-21", 8, 21), ("LT 22-60", 22, 60), ("LT 61+", 61, MAX_DAY)]

# Cancelled excludes no-shows, duplicates removed, TTC and TFC computed
df = preprocessed_df_ttc.copy()
status = df["Show/NoShow/Cancelled"]
is_ns, is_cancelled, is_arrived = status.eq("NoShow"), status.eq("Cancelled"), status.eq("Show")

lt = pd.to_numeric(df[LT_COL], errors="coerce")
tfc = pd.to_numeric(df["TFC_days"], errors="coerce")     # days from cancellation to the exam
ttc = pd.to_numeric(df["TTC_days"], errors="coerce")     # days from booking to cancellation

lt_ok = lt.notna() & lt.between(0, MAX_DAY)
tfc_ok = tfc.notna() & tfc.between(0, MAX_DAY)
mask_heat = is_cancelled & lt_ok & tfc_ok                 # valid cancellations for the heatmap

print(f"Appointments: {len(df):,} | valid lead time: {int(lt_ok.sum()):,}")
print(f"Outcomes: {status.value_counts(normalize=True).round(3).to_dict()}")
print(f"Cancellations with valid timing: {int(mask_heat.sum()):,}")


# %% [figure_outcomes_by_lt]
# Figure 3: outcomes by lead-time window, with the cancellation timing split.
# Relies on the constants defined with the lead-time windows (LT_COL, MAX_DAY, LT_WINDOWS,
# TFC_LATE, TTC_EARLY).
import matplotlib.patches as mpatches

status = preprocessed_df_ttc["Show/NoShow/Cancelled"]
is_ns, is_cancelled, is_arrived = status.eq("NoShow"), status.eq("Cancelled"), status.eq("Show")
lt = pd.to_numeric(preprocessed_df_ttc[LT_COL], errors="coerce")
tfc = pd.to_numeric(preprocessed_df_ttc["TFC_days"], errors="coerce")
ttc = pd.to_numeric(preprocessed_df_ttc["TTC_days"], errors="coerce")
lt_ok = lt.notna() & lt.between(0, MAX_DAY)

# Timing classes apply only to cancellations with a consistent timing record
# (TTC >= 1 and TFC >= 0); the others are left out of the figure
valid_timing = is_cancelled & ttc.ge(1) & tfc.ge(0)
late_cancel = valid_timing & tfc.le(TFC_LATE)
early_cancel = valid_timing & ~late_cancel & ttc.le(TTC_EARLY)
mid_cancel = valid_timing & ~late_cancel & ~early_cancel
keep = lt_ok & ~(is_cancelled & ~valid_timing)
print(f"Cancellations with consistent timing: {valid_timing.sum():,} | df_ttc: {len(df_ttc):,}")
print(f"Share of cancellations left out (valid LT, inconsistent timing): "
      f"{(is_cancelled & lt_ok & ~valid_timing).sum() / (is_cancelled & lt_ok).sum():.1%}")

rows = []
for name, lo, hi in LT_WINDOWS:
    m = keep & lt.between(lo, hi)
    n = int(m.sum())
    if n == 0:
        continue
    rows.append({
        "LT window": name, "n": n,
        "Show": 100 * int((m & is_arrived).sum()) / n,
        "No-show": 100 * int((m & is_ns).sum()) / n,
        f"Late cancel (TFC ≤ {TFC_LATE}d)": 100 * int((m & late_cancel).sum()) / n,
        f"Early cancel (TTC ≤ {TTC_EARLY}d)": 100 * int((m & early_cancel).sum()) / n,
        "Intermediate cancel": 100 * int((m & mid_cancel).sum()) / n,
    })

ltw = pd.DataFrame(rows).set_index("LT window").round(1)
ltw["Total"] = ltw.drop(columns="n").sum(axis=1).round(1)
display(ltw)
ltw.to_excel("Table_Outcomes_by_LT_window.xlsx")

# Stacked figure, driven entirely by the table above (no absolute counts shown)
segments = [("No-show", "#d94f3d"),
            (f"Late cancel (TFC ≤ {TFC_LATE}d)", "#e8920a"),
            ("Intermediate cancel", "#7c4dbd"),
            (f"Early cancel (TTC ≤ {TTC_EARLY}d)", "#c8b400"),
            ("Show", "#3a9c52")]

x = np.arange(len(ltw))
fig, ax = plt.subplots(figsize=(7.5, 5))
bottom = np.zeros(len(ltw))
for col, color in segments:
    vals = ltw[col].to_numpy()
    ax.bar(x, vals, 0.55, bottom=bottom, color=color, zorder=3)
    for xi, (v, b) in enumerate(zip(vals, bottom)):
        if v >= 1:
            ax.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center",
                    fontsize=11, fontweight="bold",
                    color="#1a1600" if color == "#c8b400" else "white", zorder=4)
    bottom += vals

ax.set_xticks(x)
ax.set_xticklabels(list(ltw.index), fontsize=12)
ax.set_ylabel("Share within lead-time window", fontsize=13)
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}%"))
ax.tick_params(axis="y", labelsize=12)
ax.grid(False)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
# Larger legend fonts need more room below the axis
ax.legend(handles=[mpatches.Patch(color=c, label=l) for l, c in segments][::-1],
          loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=11.5, frameon=False)
plt.tight_layout()
plt.savefig("Fig_CancellationTiming_Stacked_by_LT.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()


# %% [figure_ttc_tfc]
import matplotlib.pyplot as plt
import numpy as np

# Figure 4: TTC and TFC distributions by lead-time group at booking,
# without absolute counts in the figure
lt_groups = [
    ('0-7',   '#93c6f0', 'LT 0-7d'),
    ('8-21',  '#378add', 'LT 8-21d'),
    ('22-60', '#185fa5', 'LT 22-60d'),
    ('61-90', '#0c447c', 'LT 61-90d'),
    ('91+',   '#7a1a2e', 'LT 91+d'),
]

TTC_THRESHOLD = 21   # Early 21 class boundary
TFC_THRESHOLD = 7    # Late 7 class boundary

# Integer-day bins aligned with the thresholds: 0-7, 8-14, ..., 85-91, 92+
edges = np.concatenate([[-0.5], np.arange(7.5, 92, 7), [np.inf]])
n_bins = len(edges) - 1
tick_labels = [f'{int(np.ceil(lo))}-{int(hi)}' for lo, hi in zip(edges[:-2], edges[1:-1])] + ['92+']
tick_labels[0] = '0-7'
x = np.arange(n_bins)

def map_lt(lt_val):
    lt_str = str(lt_val)
    if lt_str in ['Less than 1 day', '1-7', '0-7']:
        return '0-7'
    elif lt_str == '8-21':
        return '8-21'
    elif lt_str == '22-60':
        return '22-60'
    elif lt_str == '61-90':
        return '61-90'
    else:
        return '91+'

df_ttc['LT_group'] = df_ttc['LeadTimeRange'].apply(map_lt)
n_total = len(df_ttc)   # used only as the denominator of the percentages

def value_to_x(v):
    """Map a day value to its position on the bin-index axis."""
    k = int(np.clip(np.searchsorted(edges, v, side='right') - 1, 0, n_bins - 1))
    lo, hi = edges[k], edges[k + 1]
    if not np.isfinite(hi):
        return k
    return k - 0.5 + (v - lo) / (hi - lo)

def threshold_to_x(t):
    """Position of the boundary between day t and day t + 1."""
    return value_to_x(t + 0.5)

def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#cccccc')
    ax.spines['bottom'].set_color('#cccccc')
    ax.grid(False)
    ax.tick_params(axis='y', labelsize=10)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
fig.patch.set_facecolor('white')

panels = [
    (axes[0], 'TTC_days', 'TTC: days from booking to cancellation', TTC_THRESHOLD, '#c8b400'),
    (axes[1], 'TFC_days', 'TFC: days from cancellation to exam',    TFC_THRESHOLD, '#e8920a'),
]

medians = {}
for ax, col, xlabel, thr, thr_color in panels:
    bottoms = np.zeros(n_bins)
    for lt_key, color, label in lt_groups:
        counts, _ = np.histogram(df_ttc.loc[df_ttc['LT_group'] == lt_key, col], bins=edges)
        pcts = counts / n_total * 100
        ax.bar(x, pcts, width=0.88, bottom=bottoms, color=color, alpha=0.92, label=label, zorder=3)
        bottoms += pcts

    med = df_ttc[col].median()
    medians[col] = med
    ax.axvline(threshold_to_x(thr), color=thr_color, linewidth=1.2, linestyle='--', alpha=0.85, zorder=4)
    ax.axvline(value_to_x(med), color='black', linewidth=0.8, linestyle=':', zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=9, rotation=45, ha='right')
    ax.set_xlim(-0.6, n_bins - 0.4)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('% of all cancellations', fontsize=12)
    style_ax(ax)

y_max = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
for ax in axes:
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.1f}%'))

axes[0].text(threshold_to_x(TTC_THRESHOLD) + 0.15, y_max * 0.96, f'TTC = {TTC_THRESHOLD}d',
             color='#c8b400', fontsize=11, va='top')
axes[0].text(value_to_x(medians['TTC_days']) + 0.15, y_max * 0.82, f"Median = {medians['TTC_days']:.0f}d",
             color='black', fontsize=11, va='top')
axes[1].text(threshold_to_x(TFC_THRESHOLD) + 0.15, y_max * 0.96, f'TFC = {TFC_THRESHOLD}d',
             color='#e8920a', fontsize=11, va='top')
axes[1].text(value_to_x(medians['TFC_days']) + 0.15, y_max * 0.82, f"Median = {medians['TFC_days']:.0f}d",
             color='black', fontsize=11, va='top')

handles, labels_leg = axes[1].get_legend_handles_labels()
fig.legend(handles, labels_leg, loc='lower center', ncol=5, fontsize=11, frameon=False,
           bbox_to_anchor=(0.5, -0.06), title='Lead time group at booking', title_fontsize=11)

# Summary line without the number of records (confidentiality)
def stats_line(col):
    s = df_ttc[col]
    return (f"Mean = {s.mean():.1f}d  |  Median = {s.median():.0f}d  |  "
            f"IQR = {s.quantile(0.25):.0f}-{s.quantile(0.75):.0f}d")

fig.text(0.27, -0.09, stats_line('TTC_days'), ha='center', fontsize=10, color='#666666')
fig.text(0.75, -0.09, stats_line('TFC_days'), ha='center', fontsize=10, color='#666666')

plt.tight_layout(rect=[0, 0.07, 1, 1])
plt.savefig('Fig_TTC_TFC_by_LT_Group.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('Fig_TTC_TFC_by_LT_Group.pdf', bbox_inches='tight', facecolor='white')
plt.show()

for col in ['TTC_days', 'TFC_days']:
    s = df_ttc[col]
    print(f"{col}: mean = {s.mean():.1f} (SD = {s.std():.1f}), median = {s.median():.0f}, "
          f"IQR = {s.quantile(0.25):.0f}-{s.quantile(0.75):.0f}")
print(f"Share with TFC <= 7: {(df_ttc['TFC_days'] <= 7).mean():.1%}")

# Composition of the first TTC bin and the first TFC bin by lead-time group,
# and the share of cancellations held for more than 91 days
first_ttc = df_ttc['TTC_days'] <= 7
first_tfc = df_ttc['TFC_days'] <= 7
print("\nFirst TTC bin (TTC <= 7), share by LT group:")
print(df_ttc.loc[first_ttc, 'LT_group'].value_counts(normalize=True).round(3).to_string())
print("\nFirst TFC bin (TFC <= 7), share by LT group:")
print(df_ttc.loc[first_tfc, 'LT_group'].value_counts(normalize=True).round(3).to_string())
print(f"\nFinal-week cancellations with LT above 21 days: "
      f"{(~df_ttc.loc[first_tfc, 'LT_group'].isin(['0-7', '8-21'])).mean():.1%}")
print(f"Cancellations with TTC above 91 days: {(df_ttc['TTC_days'] > 91).mean():.1%}")
