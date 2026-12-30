"""Simulation population and policy probabilities.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [booking_time_inference]
def predict_cancellation_risk(df_new, stage1_model=None, stage1_threshold=None,
                              stage2_model=None, feature_cols=None):
    """
    Booking-time predictions for new appointments, already passed through the
    preprocessing pipeline (adding_features_pipeline).

    Returns, per appointment:
      P(Cancel)                  Stage 1 occurrence probability
      P(Late 7 | Cancel)         Stage 2 timing probability, from the multiclass model;
                                 1 by definition when the lead time is within a week
      P(Late 7)                  joint score, the product of the two
      predicted_class            Early 21, Late 7 or Intermediate, if cancelled
    """
    stage1_model = stage1_model if stage1_model is not None else winner_model
    stage1_threshold = stage1_threshold if stage1_threshold is not None else winner_threshold
    stage2_model = stage2_model if stage2_model is not None else m2_stage2
    feature_cols = feature_cols if feature_cols is not None else list(X_train.columns)

    X = make_design(df_new, features_list).reindex(columns=feature_cols, fill_value=0)

    p_cancel = stage1_model.predict_proba(X)[:, 1]
    p_mc = stage2_model.predict_proba(X)
    class_names = np.array(["Early 21", "Late 7", "Intermediate"])

    # Structural value for short lead times
    short = df_new[LT_DAYS_COL].to_numpy(dtype=float) <= STRUCTURAL_LT_DAYS
    p_late7 = structural_late7(p_mc[:, 1], df_new[LT_DAYS_COL])
    timing = np.where(short, "Late 7", class_names[np.argmax(p_mc, axis=1)])

    return pd.DataFrame({
        "P(Cancel)": p_cancel,
        "Predicted_cancel": (p_cancel >= stage1_threshold).astype(int),
        "P(Late 7 | Cancel)": p_late7,
        "P(Late 7)": p_cancel * p_late7,
        "Predicted_timing": timing,
    }, index=df_new.index)


# Check on the validation set: the output must match the joint scores of M2
check = predict_cancellation_risk(df_all.loc[X_valid.index])
print(f"Rows: {len(check):,} | mean P(Cancel) = {check['P(Cancel)'].mean():.3f} "
      f"(observed {y_va_cancel.mean():.3f})")
print(f"Mean P(Late 7) = {check['P(Late 7)'].mean():.3f} (observed {y_va_all_late7.mean():.3f})")
print(f"Matches the joint scores of M2: "
      f"{np.allclose(check['P(Late 7)'].to_numpy(), p_joint_m2, atol=1e-9)}")
display(check.head())


# %% [step_01_scenarios]
# ============================================================
# STEP 1: Simulation setup and scenario definitions
# ============================================================
import re, time, bisect, joblib
import xgboost as xgb
import numpy as np
import pandas as pd
from collections import defaultdict

MAX_OVERLOAD_PROB = 0.15
SIM_START = pd.Timestamp("2023-01-01", tz="UTC")    # first day of the simulation period

# Scenario codes are those of the paper (S0 to S5). The timing models are named M1 to M4b,
# so the two are kept distinct.

SCENARIO_LABELS = {
    "S0": "Baseline: the observed historical schedule, no rescheduling and no overbooking",
    "SF": "Free capacity only: earlier moves into genuinely free minutes, no overbooking "
          "and no prediction",
    "S1": "Show-based: overbooking authorized by the individual P(Show)",
    "S2": "Cancellation-based: individual P(Cancel) with the historical no-show rate",
    "S3": "Joint-timing: P(Cancel) times P(Late 7 | Cancel), with the historical no-show rate",
    "S4": "Survival-timing, held: M4b probability that the slot is used, conditioned on the "
          "booking still being held at the decision, with the historical no-show rate",
    "S5": "Survival-timing, static: M4b probability that the slot is used, evaluated at "
          "booking, with the historical no-show rate",
}

ALL_SCENARIOS = list(SCENARIO_LABELS)                     # S0 to S5
POLICY_SCENARIOS = [c for c in ALL_SCENARIOS if c != "S0"]
SCENARIO_COLORS = {"S0": "#c3c2b7", "SF": "#6f6e66", "S1": "#2a78d6",
                   "S2": "#1baf7a",
                   "S3": "#eda100", "S4": "#d6452a", "S5": "#8a5cc2"}

print("SIMULATION SCENARIOS")
print("=" * 80)
for code, label in SCENARIO_LABELS.items():
    print(f"{code}: {label}")
print(f"\nSimulation period starts: {SIM_START:%Y-%m-%d}")
print(f"Maximum predicted overload probability: {MAX_OVERLOAD_PROB:.0%}")


# %% [step_02_exact_times]
# ============================================================
# STEP 2: Restore the exact historical datetimes from the raw file
# ============================================================
df_raw = df_MRI                      # raw file, before preprocessing; read only here
required_raw = ["Scheduled_Start_Date", "OrderDate", "Cancelled_Date"]

missing = [c for c in required_raw if c not in df_raw.columns]
assert not missing, f"Missing date columns in the raw file: {missing}"
assert "original_index" in preprocessed_df.columns, "preprocessed_df has no original_index"

exact_cols = {c: f"{c}_exact" for c in required_raw}
raw_exact = df_raw[required_raw].copy()
for c in required_raw:                                   # parse once, in case they are strings
    raw_exact[c] = pd.to_datetime(raw_exact[c], errors="coerce", utc=True)
raw_exact = raw_exact.rename(columns=exact_cols)

# Join by label rather than by position, so the mapping survives filtering and deduplication
preprocessed_df = preprocessed_df.drop(columns=list(exact_cols.values()), errors="ignore")
preprocessed_df = preprocessed_df.join(raw_exact, on="original_index")

print("EXACT DATETIMES")
print("=" * 80)
print(f"Raw file rows: {len(df_raw):,} | preprocessed rows: {len(preprocessed_df):,}")
for c in exact_cols.values():
    print(f"{c:<30} dtype: {str(preprocessed_df[c].dtype):<28} missing: {preprocessed_df[c].isna().sum():,}")

# The exact datetime must fall on the same calendar day as the processed one
same_day = (preprocessed_df["Scheduled_Start_Date_exact"].dt.date
            == preprocessed_df["Scheduled_Start_Date"].dt.date)
print(f"\nExact and processed scheduled dates on the same day: {same_day.mean():.4%}")
if same_day.mean() < 1:
    bad = preprocessed_df.loc[~same_day, ["original_index", "Scheduled_Start_Date",
                                          "Scheduled_Start_Date_exact"]]
    print(f"WARNING: {len(bad):,} rows do not match; the join by original_index is not reliable.")
    display(bad.head())


# %% [step_02a_save]
# The prepared data, now with the exact times
run_cell("save_prepared_data")


# %% [step_03_historical_outcomes]
# ============================================================
# STEP 3: Historical outcomes and no-show rates
# ============================================================
simulation_data = preprocessed_df.copy()
simulation_data["actual_outcome"] = simulation_data["Show/NoShow/Cancelled"]
simulation_data["actual_arrival"] = simulation_data["actual_outcome"].eq("Show").astype(int)

counts = simulation_data["actual_outcome"].value_counts()
n = len(simulation_data)

print("HISTORICAL OPERATIONAL OUTCOMES (all data)")
print("=" * 80)
print(f"Appointments: {n:,}")
for outcome in ["Show", "NoShow", "Cancelled"]:
    k = int(counts.get(outcome, 0))
    print(f"  {outcome:<12} {k:>8,} ({k / n:.2%})")

# Rates estimated before the simulation period only
hist = simulation_data[simulation_data["Scheduled_Start_Date"] < SIM_START]
h = hist["actual_outcome"]
AVG_NS = h.eq("NoShow").mean()
NS_GIVEN_NOT_CANCELLED = h.eq("NoShow").sum() / h.isin(["Show", "NoShow"]).sum()

print(f"\nNo-show rates estimated on appointments before {SIM_START:%Y-%m-%d} (n = {len(hist):,})")
print(f"  P(NS):                 {AVG_NS:.3%}")
print(f"  P(NS | not cancelled): {NS_GIVEN_NOT_CANCELLED:.3%}")

sim_period = simulation_data[simulation_data["Scheduled_Start_Date"] >= SIM_START]
print(f"\nSimulation period: {len(sim_period):,} appointments, "
      f"{sim_period['Scheduled_Start_Date'].min():%Y-%m-%d} to "
      f"{sim_period['Scheduled_Start_Date'].max():%Y-%m-%d}")


# %% [step_04_cancellation_probabilities]
# ============================================================
# STEP 4: Cancellation and cancellation-timing predictions
# ============================================================
# Design matrix for the whole simulation population, encoded as in training
X_sim = make_design(simulation_data, features_list).reindex(
    columns=list(X_train.columns), fill_value=0)

p_cancel = winner_model.predict_proba(X_sim)[:, 1]
p_timing = m2_stage2.predict_proba(X_sim)          # columns: Early 21, Late 7, Intermediate

cancel_predictions = pd.DataFrame({
    "p_cancel": p_cancel,
    "p_tfc_early21": p_timing[:, 0],
    # Structural value for short lead times: every cancellation is Late 7
    "p_tfc_late7": structural_late7(p_timing[:, 1], simulation_data[LT_DAYS_COL]),
    "p_tfc_intermediate": p_timing[:, 2],
}, index=simulation_data.index)
short_sim = simulation_data[LT_DAYS_COL].to_numpy(dtype=float) <= STRUCTURAL_LT_DAYS
cancel_predictions.loc[short_sim, ["p_tfc_early21", "p_tfc_intermediate"]] = 0.0
cancel_predictions["p_late_cancel7"] = (cancel_predictions["p_cancel"]
                                        * cancel_predictions["p_tfc_late7"]).clip(0, 1)

simulation_data = simulation_data.drop(columns=cancel_predictions.columns, errors="ignore")
simulation_data = simulation_data.join(cancel_predictions)
assert simulation_data["p_cancel"].notna().all(), "Missing cancellation predictions"

print("CANCELLATION PREDICTIONS")
print("=" * 80)
print(f"Appointments scored: {len(simulation_data):,}")
print(f"Mean P(Cancel):              {simulation_data['p_cancel'].mean():.3f} "
      f"(observed {simulation_data['actual_outcome'].eq('Cancelled').mean():.3f})")
print(f"Mean P(Late 7 | Cancel):     {simulation_data['p_tfc_late7'].mean():.3f}")
print(f"  LT <= 7 (structural, {short_sim.mean():.1%} of bookings): "
      f"{simulation_data.loc[short_sim, 'p_tfc_late7'].mean():.3f}")
print(f"Mean P(Late cancellation):   {simulation_data['p_late_cancel7'].mean():.3f}")

# In-sample share: appointments that were part of the model training window
in_train = simulation_data.index.isin(X_train.index)
print(f"\nIn-sample (training) share of the scored population: {in_train.mean():.1%}")


# %% [step_05_attendance_model]
# ============================================================
# STEP 5: Individual P(Show), trained here on the same feature set
# ============================================================
# The attendance model is fitted on the training window of the cancellation models.
from sklearn.calibration import CalibratedClassifierCV

SHOW_FEATURES = ["LeadTimeRange", "Day_Shift", "Type_Procedure",
                 "LastNoShowDateCategory", "AgeRange", "Season"]
show_cols = [c for c in SHOW_FEATURES if c in simulation_data.columns]
print(f"Attendance model features: {show_cols}")

X_show_all = pd.get_dummies(simulation_data[show_cols].astype(str), columns=show_cols, dtype=float)
y_show_all = simulation_data["actual_arrival"]

# Train on the same window as the cancellation models, so no future information is used
train_mask = simulation_data.index.isin(X_train.index)
show_clf = CalibratedClassifierCV(
    XGBClassifier(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                  max_depth=3, n_estimators=200, learning_rate=0.05,
                  subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=4),
    cv=3, method="sigmoid")
show_clf.fit(X_show_all[train_mask], y_show_all[train_mask])

simulation_data["p_show"] = show_clf.predict_proba(X_show_all)[:, 1]

print("\nINDIVIDUAL P(SHOW)")
print("=" * 80)
print(f"Trained on {int(train_mask.sum()):,} appointments | scored {len(simulation_data):,}")
print(f"Mean:    {simulation_data['p_show'].mean():.3f} "
      f"(observed arrival rate {simulation_data['actual_arrival'].mean():.3f})")
print(f"Range:   {simulation_data['p_show'].min():.3f} to {simulation_data['p_show'].max():.3f}")
print(f"Distinct values: {simulation_data['p_show'].nunique():,}")
print("\nMean P(Show) against the observed arrival rate, by lead-time group:")
print(simulation_data.groupby("LeadTimeRange").agg(
    n=("p_show", "size"), mean_p=("p_show", "mean"),
    observed=("actual_arrival", "mean")).round(3).to_string())


# %% [step_06_arrival_probabilities]
# ============================================================
# STEP 6: Convert the predictive signals into P(arrival)
# ============================================================
# S0 is the observed historical schedule: no rescheduling and no overbooking, so it
# authorizes no booking decision and needs no arrival probability. The three policies
# below differ only in the predictive signal used to authorize overbooking.

# S1: the attendance model predicts arrival directly
simulation_data["p_arrival_S1"] = simulation_data["p_show"].clip(0, 1)

# S2: arrival requires no cancellation and no subsequent no-show
simulation_data["p_arrival_S2"] = ((1 - simulation_data["p_cancel"])
                                   * (1 - NS_GIVEN_NOT_CANCELLED)).clip(0, 1)

# S3: a slot is lost only to a late cancellation or a no-show, because an early
# cancellation releases the slot with enough notice to reallocate it
p_ns_residual = (1 - simulation_data["p_cancel"]) * NS_GIVEN_NOT_CANCELLED
simulation_data["p_arrival_S3"] = (1 - simulation_data["p_late_cancel7"]
                                   - p_ns_residual).clip(0, 1)

policy_cols = ["p_arrival_S1", "p_arrival_S2", "p_arrival_S3"]
signal_summary = simulation_data[policy_cols].describe().T[["mean", "std", "min", "50%", "max"]]
signal_summary.index = [f"{c[-2:]}: {SCENARIO_LABELS[c[-2:]]}" for c in policy_cols]

print("ARRIVAL PROBABILITY BY SCHEDULING POLICY")
print("=" * 80)
display(signal_summary.round(3))

obs_arrival = simulation_data["actual_arrival"].mean()
print(f"\nObserved arrival rate: {obs_arrival:.3f}")
print("Policy means against the observed rate:")
for c in policy_cols:
    print(f"  {c:<18} {simulation_data[c].mean():.3f}  ({simulation_data[c].mean() - obs_arrival:+.3f})")

print("\nS1 and S2 estimate the probability that the patient arrives, so their means should be "
      "close to the observed rate.\nS3 estimates the probability that the slot is not lost "
      "without notice, so it is higher by construction:\nit treats an early cancellation as "
      "recoverable capacity rather than as a loss.")


# %% [attendance_model_validation]
# ============================================================
# Validation of the attendance model used by policy S1
# The S1 model (show_clf) is evaluated on two sets it was not trained on:
#   1. the validation partition of the modeling population (later bookings)
#   2. the exams scheduled in the simulation period (from 1 January 2023)
# The arrival probabilities of S2 and S3, which use the same outcome, are shown alongside.
# Patient-clustered bootstrap (500 samples) for 95% CIs. Rates and metrics only, no counts.
# ============================================================
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

pid_col = "patient_key" if "patient_key" in simulation_data.columns else "patient_id"

def cal_metrics(y, p):
    y = y.astype(int)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y).coef_[0, 0]
    return {"AUROC": roc_auc_score(y, p), "Brier": brier_score_loss(y, p),
            "Mean gap": p.mean() - y.mean(), "Slope": slope}

def with_ci(y, p, pats, B=500, seed=42):
    point = cal_metrics(y, p)
    rng_b = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(y))).groupby(pats).indices
    keys = np.array(list(groups))
    boots = []
    for _ in range(B):
        rows = np.concatenate([groups[k] for k in rng_b.choice(keys, len(keys), replace=True)])
        if y[rows].min() == y[rows].max():
            continue
        boots.append(cal_metrics(y[rows], p[rows]))
    b = pd.DataFrame(boots)
    return {k: f"{point[k]:.3f} [{b[k].quantile(.025):.3f}, {b[k].quantile(.975):.3f}]"
            for k in point}

sd = simulation_data
sets = {
    "Validation partition": sd.index.isin(X_valid.index),
    "Simulation period (exams from 2023)": (pd.to_datetime(sd["Scheduled_Start_Date"], utc=True)
                                            >= SIM_START).to_numpy()
                                           & ~sd.index.isin(X_train.index),
}
probs = {"S1, attendance model": "p_arrival_S1",
         "S2, Stage 1 and q": "p_arrival_S2",
         "S3, joint score": "p_arrival_S3"}

y_all = sd["actual_arrival"].astype(int).to_numpy()
pats_all = sd[pid_col].to_numpy()
ltg_all = sd["LeadTimeRange"].astype(str).to_numpy()

rows, by_lt = [], []
for set_name, m in sets.items():
    for p_name, col in probs.items():
        p_all = sd[col].to_numpy(float)
        rows.append({"Set": set_name, "Probability": p_name,
                     "Share of scored appts (%)": round(100 * m.mean(), 1),
                     "Observed arrival rate": round(y_all[m].mean(), 3),
                     **with_ci(y_all[m], p_all[m], pats_all[m])})
    for g in ["1-7", "8-21", "22-60", "61-90", "91+"]:
        mm = m & (ltg_all == g)
        if mm.sum() == 0 or y_all[mm].min() == y_all[mm].max():
            continue
        p1 = sd["p_arrival_S1"].to_numpy(float)[mm]
        by_lt.append({"Set": set_name, "LT group": g,
                      "Observed": round(y_all[mm].mean(), 3),
                      "Mean predicted (S1)": round(p1.mean(), 3),
                      "AUROC (S1)": round(roc_auc_score(y_all[mm], p1), 3)})

print("Attendance probabilities used by S1, S2 and S3 (95% patient-clustered CI)")
display(pd.DataFrame(rows).set_index(["Set", "Probability"]))
print("\nS1 attendance model by LT group")
display(pd.DataFrame(by_lt).set_index(["Set", "LT group"]))

# Reliability of S1 by deciles of the predicted probability, on the validation partition
m = sets["Validation partition"]
p1 = sd["p_arrival_S1"].to_numpy(float)[m]
rel = (pd.DataFrame({"decile": pd.qcut(p1, 10, labels=False, duplicates="drop"),
                     "pred": p1, "obs": y_all[m]})
       .groupby("decile").mean())
print("\nReliability of S1, validation partition")
display(rel.round(3).T)

# Specification, for the supplement
# The attribute was renamed in scikit-learn 1.2: base_estimator -> estimator
cal0 = show_clf.calibrated_classifiers_[0]
base = getattr(cal0, "estimator", None) or getattr(cal0, "base_estimator")
print("\nS1 specification")
print("Features:", show_cols)
print("XGBoost parameters:", {k: base.get_params()[k] for k in
      ["max_depth", "n_estimators", "learning_rate", "subsample", "colsample_bytree"]})
print("Calibration: sigmoid, cv = 3 | trained on the training partition")


# %% [step_07_calibration_by_lt]
# ============================================================
# STEP 7: Calibration of the arrival probabilities by lead time
# ============================================================
# Lead time is already a feature of the models, so no separate adjustment is applied.
# This step verifies that each policy's probabilities track the observed arrival rate
# within each lead-time group. S0 is the observed schedule and authorizes no booking
# decision, so it has no arrival probability.
POLICIES = ["S1", "S2", "S3"]

lt_order = ["Less than 1 day", "1-7", "8-21", "22-60", "61-90", "91+"]
present = [g for g in lt_order if (simulation_data["LeadTimeRange"] == g).any()]

rows = []
for g in present:
    m = simulation_data["LeadTimeRange"] == g
    row = {"LT group": g, "n": int(m.sum()),
           "Observed": simulation_data.loc[m, "actual_arrival"].mean()}
    for code in POLICIES:
        row[code] = simulation_data.loc[m, f"p_arrival_{code}"].mean()
    rows.append(row)

calib_lt = pd.DataFrame(rows).set_index("LT group").round(3)
for code in POLICIES:
    calib_lt[f"{code} gap"] = (calib_lt[code] - calib_lt["Observed"]).round(3)

print("ARRIVAL PROBABILITY AGAINST THE OBSERVED RATE, BY LEAD-TIME GROUP")
print("=" * 80)
display(calib_lt)
calib_lt.to_excel("Table_Arrival_Calibration_by_LT.xlsx")

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(calib_lt))
ax.plot(x, calib_lt["Observed"], marker="o", lw=2, color="black", label="Observed arrival rate")
for code, color in zip(POLICIES, ["#2171b5", "#2ca02c", "#e8920a"]):
    ax.plot(x, calib_lt[code], marker="s", ms=4, lw=1.3, color=color,
            label=f"{code}: {SCENARIO_LABELS[code].split(':')[0]}")

ax.set_xticks(x)
ax.set_xticklabels(calib_lt.index, rotation=30, ha="right")
ax.set_xlabel("Lead time group at booking")
ax.set_ylabel("Probability of arrival")
ax.set_ylim(0, 1)
ax.grid(False)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=8)
plt.tight_layout()
plt.savefig("Fig_Arrival_Calibration_by_LT.png", dpi=300, bbox_inches="tight")
plt.savefig("Fig_Arrival_Calibration_by_LT.pdf", bbox_inches="tight")
plt.show()

print("S1 and S2 estimate the probability of arrival, so they should track the observed line.")
print("S3 estimates the probability that the slot is not lost without notice, so it lies above it:")
print("an early cancellation is treated as recoverable capacity rather than as a loss.")


# %% [step_08_changed_lead_time]
# ============================================================
# STEP 8: Arrival probability under a changed lead time
# ============================================================
# When the simulation moves an appointment to an earlier slot, its lead time changes,
# and so does its arrival probability. Rather than scaling the probabilities by a
# constant, the models are re-applied with the new lead-time category, which is how
# lead time enters them in the first place.
TARGET_LT_GROUPS = ["1-7", "8-21", "22-60"]


def arrival_under_lt(df, lt_group):
    """Re-predict the probabilities with the lead time replaced by the given group."""
    d = df.copy()
    d["LeadTimeRange"] = lt_group

    X_c = make_design(d, features_list).reindex(columns=list(X_train.columns), fill_value=0)
    p_c = winner_model.predict_proba(X_c)[:, 1]
    p_l7 = m2_stage2.predict_proba(X_c)[:, 1]
    if lt_group == "1-7":
        # Structural value: within a week every cancellation is Late 7
        p_l7 = np.ones_like(p_l7)

    X_s = pd.get_dummies(d[show_cols].astype(str), columns=show_cols, dtype=float
                         ).reindex(columns=X_show_all.columns, fill_value=0.0)
    p_sh = show_clf.predict_proba(X_s)[:, 1]

    ns_residual = (1 - p_c) * NS_GIVEN_NOT_CANCELLED
    return pd.DataFrame({
        "p_cancel": p_c,
        "p_tfc_late7": p_l7,
        "S1": np.clip(p_sh, 0, 1),
        "S2": np.clip((1 - p_c) * (1 - NS_GIVEN_NOT_CANCELLED), 0, 1),
        "S3": np.clip(1 - p_c * p_l7 - ns_residual, 0, 1),
    }, index=d.index)


print("ARRIVAL PROBABILITY UNDER A CHANGED LEAD TIME")
print("=" * 80)
for lt_group in TARGET_LT_GROUPS:
    out = arrival_under_lt(simulation_data, lt_group)
    for code in ["S1", "S2", "S3"]:
        simulation_data[f"p_arrival_{code}_lt_{lt_group.replace('-', '_')}"] = out[code]
    obs = simulation_data.loc[simulation_data["LeadTimeRange"] == lt_group, "actual_arrival"].mean()
    print(f"\nIf every appointment were booked into LT {lt_group} "
          f"(observed arrival rate in that group: {obs:.3f}):")
    for code in ["S1", "S2", "S3"]:
        print(f"  {code}: mean {out[code].mean():.3f} | current mean "
              f"{simulation_data[f'p_arrival_{code}'].mean():.3f}")


# %% [step_09_population]
# ============================================================
# STEP 9: Build the unique appointment-level simulation population
# ============================================================
rows_before = len(simulation_data)

appointments_df = (simulation_data.sort_index()
                   .drop_duplicates(subset="original_index", keep="first").copy())
rows_after = len(appointments_df)

appointments_df["patient_id"] = appointments_df["patient_key"]
appointments_df["location"] = appointments_df["description"]
appointments_df["OrderDate"] = pd.to_datetime(appointments_df["OrderDate_exact"])
appointments_df["Scheduled_Start_Date"] = pd.to_datetime(
    appointments_df["Scheduled_Start_Date_exact"])
appointments_df["Historical_Cancelled_Date"] = pd.to_datetime(
    appointments_df["Cancelled_Date_exact"], errors="coerce")
appointments_df["original_LT"] = ((appointments_df["Scheduled_Start_Date"]
                                   - appointments_df["OrderDate"]).dt.total_seconds() / 86400)

print("SIMULATION POPULATION")
print("=" * 80)
print(f"Rows before deduplication: {rows_before:,}")
print(f"Unique original records:   {rows_after:,}")
print(f"Duplicate rows removed:    {rows_before - rows_after:,}")

# ── Exclude the site that closed before the simulation period ───────────────
# One site stopped operating during the study period, so it cannot receive bookings in
# 2023. Its appointments remain in the modeling population, which is defined by patient
# and appointment attributes rather than by site.
EXCLUDED_SITE = LABELS["closed_site"]

before = len(appointments_df)
is_excluded = (appointments_df["location"].astype(str).str.contains(EXCLUDED_SITE)
               | appointments_df["SiteDescHeader"].astype(str).str.contains(EXCLUDED_SITE))
appointments_df = appointments_df[~is_excluded].copy()

# Ids must stay contiguous, because the common random draws are indexed by them
appointments_df["appt_id"] = np.arange(len(appointments_df))

print(f"\nClosed site excluded:      {before - len(appointments_df):,} appointments removed")
print(f"Simulation population:     {len(appointments_df):,}")
print(f"Unique appt_id:            {appointments_df['appt_id'].is_unique}")
print(f"Sites retained:            {sorted(appointments_df['SiteDescHeader'].unique())}")


# %% [step_09a_scanners]
# ── Keep only scanners that operate continuously ────────────────────────────
# Dedicated low-volume resources (for example an open MRI or a biopsy list) work a few hours a day rather than around the clock, so they are not
# comparable capacity units and cannot absorb rescheduled appointments in the same
# way. The simulation is restricted to the general MRI scanners.
EXCLUDED_RESOURCES = LABELS["dedicated_scanners"]

before = len(appointments_df)
is_dedicated = appointments_df["location"].astype(str).str.contains(
    "|".join(EXCLUDED_RESOURCES))
appointments_df = appointments_df[~is_dedicated].copy()
appointments_df["appt_id"] = np.arange(len(appointments_df))     # ids must stay contiguous

print(f"\nDedicated resources excluded: {before - len(appointments_df):,} appointments")
print(f"Simulation population:        {len(appointments_df):,}")
print(f"Scanners:                     {appointments_df['description'].nunique()}")
for r in sorted(appointments_df["description"].unique()):
    print(f"  {r}")


# %% [step_09b_durations]
# ============================================================
# STEP 9b: Standard exam duration and scanner-hour capacity
#
# A scanner processes exams of any type, so capacity is measured in scanner minutes
# rather than in booked appointments. The standard duration of each exam type is
# derived from the interval between consecutive performed exams on the same scanner,
# which is the slot length the centres actually operate.
# ============================================================
BIOPSY_MARKER = LABELS["biopsy_marker"]
SCANNER_MINUTES_PER_HOUR = 60


def normalize_resource(location, site):
    """One physical scanner per resource; per-physician biopsy lists are consolidated."""
    location = str(location)
    return f"Prostate biopsy | {site}" if BIOPSY_MARKER in location else f"{location} | {site}"


appointments_df["resource"] = [normalize_resource(l, s) for l, s in
                               zip(appointments_df["location"], appointments_df["SiteDescHeader"])]
appointments_df["hour_slot"] = appointments_df["Scheduled_Start_Date"].dt.floor("h")
print(f"Resources after consolidation: {appointments_df['resource'].nunique()}")

# ── Derive the standard slot length ─────────────────────────────────────────
GAP_MIN, GAP_MAX = 5, 90
gaps = appointments_df[appointments_df["actual_arrival"].eq(1)].sort_values(
    ["resource", "Scheduled_Start_Date"]).copy()
# The interval to the next exam on the scanner is the duration of this exam
gaps["gap_min"] = (gaps.groupby("resource")["Scheduled_Start_Date"].diff(-1)
                   .dt.total_seconds().abs() / 60)
gaps = gaps[gaps["gap_min"].between(GAP_MIN, GAP_MAX)]
assert len(gaps) > 1000, "Too few usable intervals; check the exact times"

proc_minutes = gaps.groupby("Type_Procedure")["gap_min"].median().round().astype(int)
res_minutes = gaps.groupby("resource")["gap_min"].median().round().astype(int)
DEFAULT_MINUTES = int(gaps["gap_min"].median())

# Each exam takes the standard duration of its own procedure type; the scanner median
# is only a fallback, so a 20-minute exam is not inflated to the scanner's 30 minutes
appointments_df["slot_minutes"] = (appointments_df["Type_Procedure"].map(proc_minutes)
                                   .fillna(appointments_df["resource"].map(res_minutes))
                                   .fillna(DEFAULT_MINUTES)).clip(10, 90)

print("\nSTANDARD EXAM DURATION")
print("=" * 80)
print(f"Intervals used: {len(gaps):,} | median {DEFAULT_MINUTES} minutes "
      f"(IQR {gaps['gap_min'].quantile(.25):.0f} to {gaps['gap_min'].quantile(.75):.0f})")
print("\nBy exam type (minutes):")
print(proc_minutes.sort_values().to_string())
print("\nBy scanner (minutes):")
print(res_minutes.sort_values().to_string())
print("\nAssigned duration across all appointments:")
print(appointments_df["slot_minutes"].value_counts().sort_index().to_string())


def make_hour_key(location, site, scheduled_datetime):
    """A capacity unit is one scanner for one clock hour."""
    return (normalize_resource(location, site), pd.Timestamp(scheduled_datetime).floor("h"))


# %% [step_09c_multi_region]
# ============================================================
# STEP 9c: Consolidate multi-region visits
#
# A patient scanned in more than one region in a single visit is recorded as several
# appointments at the same minute on the same scanner, for example a cervical and a
# lumbar spine study. Operationally this is one visit that occupies the scanner once,
# so the records are merged and their standard durations are summed.
# ============================================================
key = ["patient_id", "resource", "Scheduled_Start_Date"]
before = len(appointments_df)

grouped = appointments_df.groupby(key, sort=False)
sizes = grouped.size()
multi = sizes[sizes > 1]

print("MULTI-REGION VISITS")
print("=" * 80)
print(f"Visits recorded as several appointments: {len(multi):,}")
print(f"Appointments involved: {multi.sum():,} ({multi.sum() / before:.2%})")
print(f"Regions per visit: {multi.value_counts().sort_index().to_dict()}")

consolidated = appointments_df.loc[grouped.head(1).index].copy()
idx = pd.MultiIndex.from_frame(consolidated[key])
consolidated["slot_minutes"] = grouped["slot_minutes"].sum().reindex(idx).to_numpy()
consolidated["regions_in_visit"] = sizes.reindex(idx).to_numpy()

appointments_df = consolidated.reset_index(drop=True)
appointments_df["appt_id"] = np.arange(len(appointments_df))     # ids must stay contiguous
appointments_df["hour_slot"] = appointments_df["Scheduled_Start_Date"].dt.floor("h")

single = appointments_df["regions_in_visit"] == 1
print(f"\nAppointments before: {before:,}")
print(f"Visits after:        {len(appointments_df):,} "
      f"({before - len(appointments_df):,} merged)")
print(f"Mean standard duration: {appointments_df['slot_minutes'].mean():.1f} minutes "
      f"(single region {appointments_df.loc[single, 'slot_minutes'].mean():.1f}, "
      f"multi-region {appointments_df.loc[~single, 'slot_minutes'].mean():.1f})")
print(f"Outcomes of merged visits: "
      f"{appointments_df.loc[~single, 'actual_outcome'].value_counts(normalize=True).round(3).to_dict()}")
print(f"\nScanner-hours in the population: "
      f"{appointments_df[['resource', 'hour_slot']].drop_duplicates().shape[0]:,}")


# %% [cohort_table]
# ============================================================
# Cohort characteristics: training, validation and simulation requests
# Percentages, medians and quartiles only, no counts (data agreement).
# Simulation requests: appointments_df bookings made in the first 90 days of 2023.
# ============================================================
SIM_FROM_C = pd.Timestamp("2023-01-01", tz="UTC")
SIM_TO_C = SIM_FROM_C + pd.Timedelta(days=90)

def pct(s):
    return (s.value_counts(normalize=True, dropna=False).sort_index() * 100).round(1)

def describe_cohort(d):
    out = {}
    if "Age" in d.columns:
        age = pd.to_numeric(d["Age"], errors="coerce")
        out["Age, median [IQR]"] = f"{age.median():.0f} [{age.quantile(.25):.0f}, {age.quantile(.75):.0f}]"
        out["Age missing (%)"] = round(100 * age.isna().mean(), 1)
    if "Gender_Code" in d.columns:
        # Harmonize the source codes (labels file)
        sex = d["Gender_Code"].astype(str).str.strip().map(
            LABELS['sex']).fillna("Unknown")
        for k, v in pct(sex).items():
            out[f"Sex: {k} (%)"] = v
    if "AgeRange" in d.columns:
        for k, v in pct(d["AgeRange"].astype(str)).items():
            out[f"Age group: {k} (%)"] = v

    lt_col = "DaysFromOrderDateToScheduledDate" if "DaysFromOrderDateToScheduledDate" in d.columns else "original_LT"
    lt = pd.to_numeric(d[lt_col], errors="coerce")
    out["LT days, median [IQR]"] = f"{lt.median():.0f} [{lt.quantile(.25):.0f}, {lt.quantile(.75):.0f}]"
    for col, label in [("LeadTimeRange", "LT category"), ("ScheduledShift", "Shift"), ("Season", "Season")]:
        if col in d.columns:
            for k, v in pct(d[col].astype(str)).items():
                out[f"{label}: {k} (%)"] = v
    if "LastNoShowDateCategory" in d.columns:
        first = d["LastNoShowDateCategory"].astype(str).eq("First Appointment")
        out["Returning patients, share of appointments (%)"] = round(100 * (1 - first.mean()), 1)
    canc = pd.to_numeric(d["Cancelled"], errors="coerce").eq(1)
    ns = pd.to_numeric(d["NoShow"], errors="coerce").eq(1)
    out["Completed (%)"] = round(100 * (~canc & ~ns).mean(), 1)
    out["Cancelled (%)"] = round(100 * canc.mean(), 1)
    out["NS (%)"] = round(100 * ns.mean(), 1)
    if "Cancelled_Date" in d.columns:
        tfc = (pd.to_datetime(d["Scheduled_Start_Date"], utc=True)
               - pd.to_datetime(d["Cancelled_Date"], utc=True, errors="coerce")).dt.days
        ok = canc & tfc.ge(0)
        out["Final-week share among cancellations (%)"] = round(100 * (tfc[ok] <= 7).mean(), 1)
    return pd.Series(out)

cohorts = {
    "Training": preprocessed_df.loc[X_train.index],
    "Validation": preprocessed_df.loc[X_valid.index],
    "Simulation requests": appointments_df[(appointments_df["OrderDate"] >= SIM_FROM_C)
                                           & (appointments_df["OrderDate"] < SIM_TO_C)],
}

cohort_table = pd.concat({k: describe_cohort(v) for k, v in cohorts.items()}, axis=1)
pd.set_option("display.max_rows", 200)
print("Cohort characteristics (percentages, medians and quartiles only)")
display(cohort_table)

proc_table = pd.concat({k: pct(v["Type_Procedure"].astype(str)) for k, v in cohorts.items()}, axis=1).fillna(0)
print("\nProcedure groups (% of appointments)")
display(proc_table)

cohort_table.to_csv("cohort_characteristics.csv")
proc_table.to_csv("cohort_procedure_groups.csv")


# %% [step_10_capacity]
# ============================================================
# STEP 10: Capacity per scanner-hour
#
# A capacity unit is one scanner for one clock hour, so capacity is measured in
# minutes rather than in appointments. An hour counts as operating capacity if the
# centre scheduled at least one exam on that scanner in that hour.
# ============================================================
SCANNER_MINUTES_PER_HOUR = 60

operating_hours = set(zip(appointments_df["resource"], appointments_df["hour_slot"]))

print("SCANNER-HOUR CAPACITY")
print("=" * 80)
print(f"Operating scanner-hours: {len(operating_hours):,} "
      f"across {appointments_df['resource'].nunique()} scanners")
print(f"Capacity per hour: {SCANNER_MINUTES_PER_HOUR} minutes")
print(f"Standard exam duration: median {int(appointments_df['slot_minutes'].median())} minutes "
      f"(range {int(appointments_df['slot_minutes'].min())} to "
      f"{int(appointments_df['slot_minutes'].max())})")


def make_slot_key(resource, scheduled_datetime):
    """A slot is one scanner for one clock hour."""
    return (resource, pd.Timestamp(scheduled_datetime).floor("h"))


def get_slot_capacity(slot_key):
    """Every operating scanner-hour offers the same 60 minutes."""
    return SCANNER_MINUTES_PER_HOUR


def committed_minutes(bookings):
    """Scanner minutes currently held in a slot."""
    return sum(b["slot_minutes"] for b in bookings)

def build_capacity_calendar(appointments_df, window_start=None, window_end=None,
                            min_hours_per_month=20):
    """
    The capacity universe: every scanner-hour in which the centres scheduled at least one
    exam. When a window is given, only scanners that genuinely operated within it are
    included, so that a site closed before the window cannot receive new bookings.
    """
    df = appointments_df
    if window_start is not None and window_end is not None:
        months = max((window_end - window_start).days / 30.44, 1)
        hours_in_window = (df.loc[df["hour_slot"].between(window_start, window_end)]
                           [["resource", "hour_slot"]].drop_duplicates()
                           .groupby("resource").size() / months)
        active = set(hours_in_window[hours_in_window >= min_hours_per_month].index)
        dropped = sorted(set(df["resource"]) - active)
        df = df[df["resource"].isin(active)]
        print(f"Scanners operating in the window: {len(active)} "
              f"(excluded: {', '.join(r.split(' | ')[0][:28] for r in dropped) or 'none'})")

    pairs = df[["resource", "hour_slot"]].drop_duplicates()
    capacity_slots = list(zip(pairs["resource"], pairs["hour_slot"]))

    slots_by_resource = defaultdict(list)
    for resource, hour in capacity_slots:
        slots_by_resource[resource].append(hour)
    for key in slots_by_resource:
        slots_by_resource[key] = sorted(slots_by_resource[key])

    print(f"Capacity calendar: {len(capacity_slots):,} scanner-hours across "
          f"{len(slots_by_resource):,} scanners")
    return capacity_slots, dict(slots_by_resource)


# %% [step_10b_survival_inputs]
# ============================================================
# STEP 10b: M4b survival inputs for S4 and S5
# ============================================================
# S4 and S5 replace the two-stage joint score of S3 with the M4b survival model
# (Cox with a time-varying final-week effect). Both keep the S3
# definition of a used slot: the slot is lost only to a late cancellation (in the
# final week) or to a no-show, since an early cancellation releases it with enough
# notice to reallocate it.
#
#   S5 evaluates this probability at booking time, as S3 does, so S3 against S5
#      isolates the effect of the model (a calibrated survival model instead of the
#      two-stage joint score).
#   S4 evaluates it at the moment of the overbooking decision, conditioned on the
#      booking still being held, so S5 against S4 isolates the effect of conditioning.
#
# The relative hazards before and during the final week depend on the lead-time
# group, which changes when an appointment is moved. They are precomputed for every
# appointment and every lead-time group, so the scheduling loop only evaluates the
# baseline cumulative hazard.
# Requires cox_fw fitted with the tuned penalty (BEST_PEN).
M4B_SCENARIOS = {"S4", "S5"}
M4B_HELD_SCENARIOS = {"S4"}
M4B_BUNDLE = cox_fw

LT_GROUPS = ["Less than 1 day", "1-7", "8-21", "22-60", "61-90", "91+"]
LT_GROUP_INDEX = {g: k for k, g in enumerate(LT_GROUPS)}


def lt_group_of(lt_days):
    """Lead-time group of a lead time in days, matching days_leadtime_bins."""
    if lt_days <= 0:
        return "Less than 1 day"
    if lt_days <= 7:
        return "1-7"
    if lt_days <= 21:
        return "8-21"
    if lt_days <= 60:
        return "22-60"
    if lt_days <= 90:
        return "61-90"
    return "91+"


def m4b_relative_hazards(df, bundle, lt_group):
    """Partial hazards before (r0) and during (r1) the final week, for one lead-time group."""
    d = df.copy()
    d["LeadTimeRange"] = lt_group
    feats = safe_feature_list_for_survival(features_list)
    X = make_design(d, feats).reindex(columns=bundle["feature_columns"], fill_value=0)
    X0, X1 = X.copy(), X.copy()
    X0["final_week"], X1["final_week"] = 0, 1
    for ic in bundle["interaction_columns"]:
        X0[ic] = 0
        X1[ic] = X[ic.replace("_x_FW", "")]
    cols = bundle["model"].params_.index
    r0 = bundle["model"].predict_partial_hazard(X0[cols]).to_numpy().ravel()
    r1 = bundle["model"].predict_partial_hazard(X1[cols]).to_numpy().ravel()
    return r0, r1


missing = [f for f in safe_feature_list_for_survival(features_list)
           if f not in appointments_df.columns]
assert not missing, f"Model features missing from appointments_df: {missing}"

M4B_R0 = np.zeros((len(appointments_df), len(LT_GROUPS)))
M4B_R1 = np.zeros_like(M4B_R0)
for g, k in LT_GROUP_INDEX.items():
    M4B_R0[:, k], M4B_R1[:, k] = m4b_relative_hazards(appointments_df, M4B_BUNDLE, g)
APPT_POS = dict(zip(appointments_df["appt_id"].astype(int).to_numpy(),
                    range(len(appointments_df))))

_bch = M4B_BUNDLE["model"].baseline_cumulative_hazard_
M4B_T = _bch.index.to_numpy(float)
M4B_H = _bch.iloc[:, 0].to_numpy(float)


def m4b_H0(t):
    """Baseline cumulative hazard as a step function; t may be an array."""
    pos = np.searchsorted(M4B_T, t, side="right") - 1
    return np.where(pos >= 0, M4B_H[np.clip(pos, 0, None)], 0.0)


def m4b_survival(t, lt, r0, r1):
    """S(t) for an appointment with lead time lt; all arguments may be arrays."""
    s = np.clip(lt - SPLIT_OFFSET, 0, None)
    H = (m4b_H0(np.minimum(t, s)) * r0
         + np.clip(m4b_H0(t) - m4b_H0(s), 0, None) * r1 * (t > s))
    return np.exp(-H)


def m4b_slot_probability(lt, r0, r1, elapsed=0.0):
    """
    Probability that the slot is used, meaning it is not lost to a late cancellation or
    a no-show, given that the booking is still held 'elapsed' days after it was made.
    """
    lt = np.maximum(np.asarray(lt, float), MIN_LEN)
    e = np.clip(np.asarray(elapsed, float), 0, lt)
    S_e = np.maximum(m4b_survival(e, lt, r0, r1), 1e-12)
    S_w = m4b_survival(np.maximum(lt - SPLIT_OFFSET, e), lt, r0, r1)
    S_lt = m4b_survival(lt, lt, r0, r1)
    p_late = (S_w - S_lt) / S_e
    p_kept = S_lt / S_e
    return np.clip(1 - p_late - p_kept * NS_GIVEN_NOT_CANCELLED, 0, 1)


def m4b_probability_for(appt_id, lt_days, elapsed_days=0.0):
    """M4b slot probability of one appointment at a given lead time."""
    p = APPT_POS[int(appt_id)]
    k = LT_GROUP_INDEX[lt_group_of(lt_days)]
    return float(m4b_slot_probability(lt_days, M4B_R0[p, k], M4B_R1[p, k], elapsed_days))


def booking_probabilities_now(bookings, scenario, current_time):
    """
    Probabilities that the bookings already in an hour use their slot, as the policy
    sees them at the moment of the decision. S1 to S3 and S5 use the value fixed at
    booking; S4 conditions on each booking still being held at current_time.
    """
    if scenario not in M4B_HELD_SCENARIOS:
        return [b["policy_prob"] for b in bookings]
    if not bookings:
        return []
    now = pd.Timestamp(current_time).value
    order = np.array([pd.Timestamp(b["OrderDate"]).value for b in bookings], float)
    sched = np.array([pd.Timestamp(b["Scheduled_Start_Date"]).value for b in bookings], float)
    lt = (sched - order) / 8.64e13
    elapsed = (now - order) / 8.64e13
    pos = [APPT_POS[int(b["appt_id"])] for b in bookings]
    k = [LT_GROUP_INDEX[lt_group_of(x)] for x in lt]
    return list(m4b_slot_probability(lt, M4B_R0[pos, k], M4B_R1[pos, k], elapsed))


# ── Check: is the probability of a used slot calibrated? ────────────────────
# Out-of-sample appointments scheduled in the simulation period, LT > 7 days.
ad = appointments_df
lt0 = ad["original_LT"].to_numpy(float)
pos_all = np.arange(len(ad))
k0 = np.array([LT_GROUP_INDEX[lt_group_of(x)] for x in lt0])
r0_own, r1_own = M4B_R0[pos_all, k0], M4B_R1[pos_all, k0]

tfc = ((ad["Scheduled_Start_Date"] - ad["Historical_Cancelled_Date"])
       .dt.total_seconds() / 86400)
late = ad["actual_outcome"].eq("Cancelled") & (tfc <= 7)
used = ~(late | ad["actual_outcome"].eq("NoShow"))
held_week = ~(ad["actual_outcome"].eq("Cancelled") & (tfc > 7))

check = pd.DataFrame({
    "LT group": [lt_group_of(x) for x in lt0],
    "used": used.astype(int).to_numpy(),
    "held_week": held_week.to_numpy(),
    "S5 at booking": m4b_slot_probability(lt0, r0_own, r1_own, 0.0),
    "S4 a week before": m4b_slot_probability(lt0, r0_own, r1_own, np.clip(lt0 - 7, 0, None)),
}, index=ad.index)
if "p_arrival_S3" in ad.columns:
    check["S3 at booking"] = ad["p_arrival_S3"].to_numpy()

# Bookings made in the modelling window (Jan to Jul 2022) are excluded altogether, so no
# appointment used to train the models enters the check
TRAIN_FROM = pd.Timestamp("2022-01-01", tz="UTC")
TRAIN_TO = pd.Timestamp("2022-08-01", tz="UTC")
oos = ((ad["Scheduled_Start_Date"] >= SIM_START) & (ad["original_LT"] > 7)
       & ~((ad["OrderDate"] >= TRAIN_FROM) & (ad["OrderDate"] < TRAIN_TO))).to_numpy()
c = check[oos]
order_lt = [g for g in LT_GROUPS if g in set(c["LT group"])]
s3 = ["S3 at booking"] if "S3 at booking" in c.columns else []

at_booking = c.groupby("LT group").agg(n=("used", "size"), observed=("used", "mean"),
                                       **{k: (k, "mean") for k in s3 + ["S5 at booking"]})
held = c[c["held_week"]]
week_before = held.groupby("LT group").agg(n=("used", "size"), observed=("used", "mean"),
                                           **{k: (k, "mean") for k in s3 + ["S4 a week before"]})

print("PROBABILITY THAT THE SLOT IS USED, PREDICTED AGAINST OBSERVED")
print("=" * 90)
print(f"Appointments scheduled from {SIM_START:%Y-%m-%d}, booked outside the modelling window, "
      f"LT > 7 days: {len(c):,}")
print("\nAs seen at booking (all appointments):")
display(at_booking.reindex(order_lt).round(3))
print("\nAs seen a week before the exam (appointments still held at that point):")
display(week_before.reindex(order_lt).round(3))
for name, tab, col in [("S5 at booking", at_booking, "S5 at booking"),
                       ("S4 a week before", week_before, "S4 a week before")] + \
                      [("S3 at booking", at_booking, c_) for c_ in s3] + \
                      [("S3, applied to held bookings", week_before, c_) for c_ in s3]:
    w = tab["n"] / tab["n"].sum()
    print(f"  {name:<30} weighted gap = {((tab[col] - tab['observed']) * w).sum():+.3f}")
pd.concat({"at booking": at_booking, "a week before": week_before}).to_excel(
    "Table_M4b_Slot_Probability_Calibration.xlsx")


# %% [step_10c_clinical_needs]
# ============================================================
# STEP 10c: clinical needs (cancel-and-rebook chains)
# A record that follows an earlier request by the same patient for the same
# procedure, within 90 days, after that request was cancelled or missed,
# continues the same need. If the patient is moved earlier, the later records
# of the need would not have happened, so the simulation removes them.
# ============================================================
REBOOK_WINDOW_DAYS = 90

need_df = (appointments_df[["appt_id", "patient_id", "Type_Procedure", "OrderDate",
                            "actual_outcome"]]
           .sort_values(["patient_id", "Type_Procedure", "OrderDate", "appt_id"]))
grp = need_df.groupby(["patient_id", "Type_Procedure"], sort=False)
gap_days = grp["OrderDate"].diff().dt.total_seconds() / 86400
previous_outcome = grp["actual_outcome"].shift()
continues_need = (gap_days <= REBOOK_WINDOW_DAYS) & previous_outcome.isin(["Cancelled", "NoShow"])
need_df["need_id"] = (~continues_need).cumsum()

# For every record, the records that follow it within the same need, in order
LATER_IN_NEED = {}
multi = need_df[need_df.duplicated("need_id", keep=False)]
for _, ids in multi.groupby("need_id", sort=False)["appt_id"]:
    ids = [int(x) for x in ids]
    for k, a in enumerate(ids[:-1]):
        LATER_IN_NEED[a] = ids[k + 1:]

print(f"Records: {len(need_df):,} | needs: {need_df['need_id'].nunique():,}")
print(f"Records followed by a later rebooking of the same need: {len(LATER_IN_NEED):,}")
