"""Model comparison, calibration and robustness.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [comparison_table]
# ============================================================
# 11. Complete comparison table
# ============================================================
def joint_row(key):
    p, yhat = np.asarray(joint_scores[key]), joint_pred[key]
    return {
        "Joint_AUC":    round(roc_auc_score(y_va_all_late7, p), 3),
        "Joint_F1":     round(f1_score(y_va_all_late7, yhat), 3),
        "Joint_Recall": round(recall_score(y_va_all_late7, yhat), 3),
        "Joint_Prec":   round(precision_score(y_va_all_late7, yhat), 3),
    }

rows = [
    {"Model": "M1: Two-stage Binary",
     "AUC": round(roc_auc_score(y_va_bin, p2_bin_va), 3),
     "F1": round(f1_score(y_va_bin, yhat_m1), 3),
     "Recall": round(recall_score(y_va_bin, yhat_m1), 3),
     "Precision": round(precision_score(y_va_bin, yhat_m1), 3),
     **joint_row("M1")},
    {"Model": "M2: Two-stage Multiclass",
     "AUC": round(roc_auc_score(y_va_late7, p_late7_m2), 3),
     "F1": round(f1_score(y_va_mc, yhat_m2, labels=[1], average="macro"), 3),
     "Recall": round(recall_score(y_va_mc, yhat_m2, labels=[1], average="macro"), 3),
     "Precision": round(precision_score(y_va_mc, yhat_m2, labels=[1], average="macro"), 3),
     **joint_row("M2")},
    {"Model": "M3: Two-stage Regression",
     "AUC": round(roc_auc_score(y_va_late7_reg, p_m3_proxy), 3),
     "F1": round(f1_score(y_va_late7_reg, yhat_m3_opt), 3),
     "Recall": round(recall_score(y_va_late7_reg, yhat_m3_opt), 3),
     "Precision": round(precision_score(y_va_late7_reg, yhat_m3_opt), 3),
     **joint_row("M3")},
    {"Model": "M4: Cox PH",
     "AUC": round(roc_auc_score(y_true_m4, p_m4), 3),
     "F1": round(f1_score(y_true_m4, yhat_m4_opt), 3),
     "Recall": round(recall_score(y_true_m4, yhat_m4_opt), 3),
     "Precision": round(precision_score(y_true_m4, yhat_m4_opt), 3),
     **joint_row("M4")},
    {"Model": "M4b: Cox PH + final week",
     "AUC": round(roc_auc_score(y_true_m4, p_m4b), 3),
     "F1": round(f1_score(y_true_m4, yhat_m4b_opt), 3),
     "Recall": round(recall_score(y_true_m4, yhat_m4b_opt), 3),
     "Precision": round(precision_score(y_true_m4, yhat_m4b_opt), 3),
     **joint_row("M4b")},
]

comparison_table = pd.DataFrame(rows)
print("\n" + "=" * 65)
print(f"Model comparison (Stage 2: cancelled, LT > 7, n = {len(X_va2):,}; "
      f"joint score: all appointments, n = {len(y_va_all_late7):,})")
print("=" * 65)
display(comparison_table)

print(f"\nStage 1 (shared): AUC = {auc_stage1:.3f} | "
      f"F1 = {f1_score(y_va_cancel, (p1_valid >= thr_stage1).astype(int)):.3f} | "
      f"Recall = {recall_score(y_va_cancel, (p1_valid >= thr_stage1).astype(int)):.3f} | "
      f"Precision = {precision_score(y_va_cancel, (p1_valid >= thr_stage1).astype(int)):.3f}")
print(f"M2 macro AUROC = {roc_auc_score(pd.get_dummies(y_va_mc).values, p_mc_va, multi_class='ovr'):.3f} | "
      f"macro F1 = {f1_score(y_va_mc, yhat_m2, average='macro'):.3f} | "
      f"accuracy = {(yhat_m2 == y_va_mc).mean():.3f}")
print(f"M3: RMSE = {rmse_m3:.1f}d | MAE = {mae_m3:.1f}d | R2 = {r2_m3:.3f}")
print(f"M4: C-index = {cox_bundle['cindex_valid']:.3f}")

comparison_table.to_csv("model_comparison_stage2.csv", index=False)


# %% [delong_tests]
# ============================================================
# 12. DeLong pairwise tests
# ============================================================
# All models are compared on the same population: cancellations with LT > 7 that are
# also covered by the survival models (LT >= 1)
mask_common = X_va2.index.isin(common_idx)
stage2_scores = {
    "M1": p2_bin_va[mask_common],
    "M2": p_late7_m2[mask_common],
    "M3": p_m3_proxy[mask_common],
    "M4": p_m4,
    "M4b": p_m4b,
}

print("\n" + "=" * 65)
print(f"DeLong pairwise AUC comparisons (Stage 2, n = {len(y_true_m4):,})")
print("=" * 65)

names = list(stage2_scores)
delong_results = [
    delong_test(y_true_m4, stage2_scores[a], stage2_scores[b], a, b)
    for i, a in enumerate(names) for b in names[i + 1:]
]
delong_df = pd.DataFrame(delong_results)[
    ["Model_A", "Model_B", "AUC_A", "AUC_B", "Delta", "Z", "p_value", "Significance"]]
display(delong_df)
delong_df.to_csv("delong_stage2.csv", index=False)


# %% [m2_report]
print(classification_report(y_va_mc, yhat_m2,
      target_names=["Early_21", "Late_7", "Intermediate"], digits=2))
print(f"Macro AUROC: {roc_auc_score(pd.get_dummies(y_va_mc).values, p_mc_va, multi_class='ovr'):.3f}")


# %% [performance_by_lt]
LT_COL = "DaysFromOrderDateToScheduledDate"
lt_bins = [-1, 7, 14, 30, 60, 90, 365]
lt_labels = ["0-7", "8-14", "15-30", "31-60", "61-90", "91-365"]

def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan

# Stage 1: all validation appointments
lt_all = pd.cut(df_all.loc[X_valid.index, LT_COL], bins=lt_bins, labels=lt_labels).to_numpy()
y1_all = y_va_cancel.to_numpy()
pred1_all = (p1_valid >= thr_stage1).astype(int)

# Late_7 rate among all true cancellations in the validation set (including LT <= 7)
va_c = df_all.loc[X_valid.index]
va_c = va_c[va_c["Cancelled"].eq(1) & va_c["TFC_days"].ge(0) & va_c["TTC_days"].gt(0)]
lt_c = pd.cut(va_c[LT_COL], bins=lt_bins, labels=lt_labels).to_numpy()
late7_c = (va_c["TFC_days"] <= 7).to_numpy()

# Stage 2 (M2): cancellations with LT > 7
lt_s2 = pd.cut(df_va_cancel[LT_COL], bins=lt_bins, labels=lt_labels).to_numpy()
late7_pred_m2 = (yhat_m2 == 1).astype(int)

rows = []
for b in lt_labels:
    m1 = lt_all == b
    row = {"LT bin": b, "N": int(m1.sum()),
           "Cancel rate": y1_all[m1].mean(),
           "S1 AUC": safe_auc(y1_all[m1], p1_valid[m1]),
           "S1 F1": f1_score(y1_all[m1], pred1_all[m1], zero_division=0),
           "Late 7 rate": late7_c[lt_c == b].mean()}
    m2 = lt_s2 == b
    if m2.sum() > 0:
        row["S2 AUC"] = safe_auc(y_va_late7[m2], p_late7_m2[m2])
        row["S2 F1"] = f1_score(y_va_late7[m2], late7_pred_m2[m2], zero_division=0)
    else:
        row["S2 AUC"], row["S2 F1"] = np.nan, np.nan    # Late 7 is structural for LT <= 7
    rows.append(row)

table5 = pd.DataFrame(rows).set_index("LT bin").round(3)
display(table5)
table5.to_csv("table5_performance_by_lt.csv")


# %% [section_4_2_numbers]
# ============================================================
# Numbers quoted in the text of Section 4.2
# ============================================================
from lifelines.utils import concordance_index

LT_COL = "DaysFromOrderDateToScheduledDate"
COL = "P(Late_7 | Cancel_before_appt)"
pred1 = (p1_valid >= thr_stage1).astype(int)

print("---- Stage 1 (occurrence), validation ----")
print(f"AUROC {auc_stage1:.3f} | F1 {f1_score(y_va_cancel, pred1):.3f} | "
      f"Recall {recall_score(y_va_cancel, pred1):.3f} | Precision {precision_score(y_va_cancel, pred1):.3f} | "
      f"threshold {thr_stage1:.3f}")
print(f"Cancellation rate: training {np.mean(y_train):.3f} | validation {np.mean(y_va_cancel):.3f} | "
      f"mean predicted P(cancel) in validation {np.mean(p1_valid):.3f}")

print("\n---- Late cancellation share ----")
print(f"Late_7 among all validation appointments: {np.mean(y_va_all_late7):.1%}")
print(f"Late_7 among Stage 2 cancellations (LT > 7): {np.mean(y_true_m4):.1%}")

print("\n---- M2 per class ----")
print(classification_report(y_va_mc, yhat_m2, target_names=["Early_21", "Late_7", "Intermediate"], digits=3))
print(f"Class shares: {pd.Series(y_va_mc).value_counts(normalize=True).sort_index().round(3).to_dict()}  (0=Early_21, 1=Late_7, 2=Intermediate)")
print(f"Macro AUROC {roc_auc_score(pd.get_dummies(y_va_mc).values, p_mc_va, multi_class='ovr'):.3f} | "
      f"macro F1 {f1_score(y_va_mc, yhat_m2, average='macro'):.3f} | accuracy {(yhat_m2 == y_va_mc).mean():.3f}")

print("\n---- M3 ----")
print(f"RMSE {rmse_m3:.1f} d | MAE {mae_m3:.1f} d | R2 {r2_m3:.3f}")

# # Same risk score for both models: predicted probability of a cancellation before the exam, 1 - S(LT)


# %% [c_index_and_hazard_ratios]
# ============================================================
# C-index of M4 and M4b, and confidence intervals for the M4b final-week effects
# Both C-indices use the same validation appointments and a time-fixed risk score.
# M4: partial hazard. M4b: partial hazard before the final week (final-week terms set to 0),
# since the final-week terms change during the wait and do not rank appointments at booking.
# ============================================================
from lifelines.utils import concordance_index

d_va = cox_bundle["df_valid_surv"]
va_idx = d_va.index

# M4: partial hazard on its own validation design
risk_m4 = cox_bundle["model"].predict_partial_hazard(
    cox_bundle["X_valid"].loc[va_idx]).to_numpy().ravel()

# M4b: same design as in predict_late7_probs_final_week, final-week terms set to 0
feats_fw = safe_feature_list_for_survival(features_list)
X_fw = make_design(preprocessed_df.loc[va_idx], feats_fw).reindex(
    columns=cox_fw["feature_columns"], fill_value=0)
X_fw["final_week"] = 0
for ic in cox_fw["interaction_columns"]:
    X_fw[ic] = 0
ctv = cox_fw["model"]
risk_m4b = ctv.predict_partial_hazard(X_fw[ctv.params_.index]).to_numpy().ravel()

print("C-index on the validation appointments (same population, time-fixed risk score)")
for name, r in [("M4", risk_m4), ("M4b", risk_m4b)]:
    c = concordance_index(d_va["duration_days"], -r, d_va["event"])
    print(f"  {name}: {c:.3f}")
print(f"  M4 as stored in cox_bundle: {cox_bundle['cindex_valid']:.3f} (should equal the M4 line)")

# Hazard ratios of the final-week terms with 95% confidence intervals
terms = ["final_week"] + cox_fw["interaction_columns"]
summ = ctv.summary.loc[terms, ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
print("\nM4b final-week terms, hazard ratio [95% CI]")
display(summ.round(2))

# Combined final-week ratio exp(gamma + delta_k) with its 95% CI, from the covariance of the estimates
b = ctv.params_
V = pd.DataFrame(np.asarray(ctv.variance_matrix_), index=b.index, columns=b.index)
rows = []
for ic in cox_fw["interaction_columns"]:
    est = b["final_week"] + b[ic]
    se = np.sqrt(V.loc["final_week", "final_week"] + V.loc[ic, ic] + 2 * V.loc["final_week", ic])
    rows.append({"LT group": ic.replace("LeadTimeRange_", "").replace("_x_FW", ""),
                 "combined ratio": np.exp(est),
                 "lower 95%": np.exp(est - 1.96 * se),
                 "upper 95%": np.exp(est + 1.96 * se)})
print("\nCombined final-week ratio exp(gamma + delta) [95% CI]")
display(pd.DataFrame(rows).round(1))


# %% [time_dependent_c_index]
# ============================================================
# Time-dependent C-index of Antolini et al. (2005) for M4 and M4b, validation set
# For each cancellation at time t_i, its predicted survival S(t_i) is compared with S(t_i)
# of every appointment still at risk (duration > t_i). The pair is concordant when the
# cancelled appointment has the lower survival probability. Ties count as one half.
# Uses the survival functions from which the late-cancellation probabilities are derived.
# ============================================================
def antolini_c_index(dur, evt, survival_at):
    conc = ties = pairs = 0.0
    for i in np.where(evt == 1)[0]:
        t = dur[i]
        at_risk = dur > t
        if not at_risk.any():
            continue
        s = survival_at(t)
        conc += np.sum(s[i] < s[at_risk])
        ties += np.sum(s[i] == s[at_risk])
        pairs += at_risk.sum()
    return (conc + 0.5 * ties) / pairs


def antolini_m4_m4b():
    def step(model):
        b = model.baseline_cumulative_hazard_
        times, H = b.index.to_numpy(float), b.iloc[:, 0].to_numpy(float)
        def H0(t):
            pos = np.searchsorted(times, t, side="right") - 1
            return np.where(pos >= 0, H[np.clip(pos, 0, None)], 0.0)
        return H0

    # Validation appointments, as in the survival models
    surv = build_survival_targets_ttc(preprocessed_df, max_followup_days=365)
    surv = surv.loc[surv.index.intersection(surv_valid_idx)]
    dur, evt = surv["duration_days"].to_numpy(float), surv["event"].to_numpy(int)
    lt = pd.to_numeric(surv["DaysFromOrderDateToScheduledDate"], errors="coerce").to_numpy(float)
    X = make_design(surv, safe_feature_list_for_survival(features_list))

    # M4: S(t) = exp(-H0(t) r)
    m4 = cox_bundle["model"]
    r = m4.predict_partial_hazard(
        X.reindex(columns=cox_bundle["feature_columns"], fill_value=0)).to_numpy().ravel()
    H4 = step(m4)
    c_m4 = antolini_c_index(dur, evt, lambda t: np.exp(-float(H4(t)) * r))

    # M4b: the hazard changes from r0 to r1 at the start of the final week
    ctv_ = cox_fw["model"]
    X0 = X.reindex(columns=cox_fw["feature_columns"], fill_value=0).copy()
    X1 = X0.copy()
    X0["final_week"], X1["final_week"] = 0, 1
    for ic in cox_fw["interaction_columns"]:
        X0[ic], X1[ic] = 0, X1[ic.replace("_x_FW", "")]
    cols = ctv_.params_.index
    r0 = ctv_.predict_partial_hazard(X0[cols]).to_numpy().ravel()
    r1 = ctv_.predict_partial_hazard(X1[cols]).to_numpy().ravel()
    H4b = step(ctv_)
    start = np.clip(lt - SPLIT_OFFSET, 0, None)
    H_start = H4b(start)
    def s_m4b(t):
        h = float(H4b(t))
        return np.exp(-np.where(t > start, H_start * r0 + (h - H_start) * r1, h * r0))
    return c_m4, antolini_c_index(dur, evt, s_m4b)


c_m4, c_m4b = antolini_m4_m4b()
print(f"Time-dependent C-index (Antolini): M4 {c_m4:.3f} | M4b {c_m4b:.3f}")


# %% [subgroups]
# Subgroup performance on the validation set: new vs returning patients, and by site
# Uses objects already in memory: model_df, X_train, X_valid, p1_valid, y_va_cancel,
# df_va_cancel, X_va2, m1_stage2, late7_probs_valid_fw
from sklearn.metrics import roc_auc_score

tr_pat = set(model_df.loc[X_train.index, "patient_key"])
pat_va = model_df.loc[X_valid.index, "patient_key"]
site_va = model_df.loc[X_valid.index, "SiteDescHeader"]
returning_va = pat_va.isin(tr_pat).to_numpy()

# Stage 2 population (cancelled, LT > 7)
idx2 = df_va_cancel.index
y2 = (df_va_cancel["TFC_days"] <= 7).astype(int).to_numpy()
p2_m1 = m1_stage2.predict_proba(X_va2)[:, 1]
p2_m4b = late7_probs_valid_fw.reindex(idx2)["P(Late_7 | Cancel_before_appt)"].to_numpy()
ret2 = model_df.loc[idx2, "patient_key"].isin(tr_pat).to_numpy()
site2 = model_df.loc[idx2, "SiteDescHeader"].to_numpy()

def summary(mask1, mask2, label):
    y1 = np.asarray(y_va_cancel)[mask1]; q1 = np.asarray(p1_valid)[mask1]
    ok = mask2 & ~np.isnan(p2_m4b)
    return {
        "Group": label,
        "Share of validation appts (%)": round(100 * mask1.mean(), 1),
        "Stage1 AUROC": round(roc_auc_score(y1, q1), 3),
        "Stage1 mean gap": round(q1.mean() - y1.mean(), 3),
        "M1 AUROC": round(roc_auc_score(y2[mask2], p2_m1[mask2]), 3),
        "M4b AUROC": round(roc_auc_score(y2[ok], p2_m4b[ok]), 3),
        "M4b mean gap": round(p2_m4b[ok].mean() - y2[ok].mean(), 3),
    }

rows = [summary(returning_va, ret2, "Returning patients"),
        summary(~returning_va, ~ret2, "New patients")]
display(pd.DataFrame(rows))

rows = [summary((site_va == s).to_numpy(), site2 == s, f"Site {k + 1}")
        for k, s in enumerate(sorted(site_va.unique()))]
display(pd.DataFrame(rows))


# %% [policy_probability_calibration]
# ============================================================
# Calibration of the M4b probabilities used by the scheduling policies (validation set)
# S5 uses p_late at booking; S4 uses p_late conditioned on the booking still being held
# at the decision time. Landmarks: 21, 14 and 7 days before the exam.
# Patient-clustered bootstrap (500 samples) for 95% CIs. Rates and metrics only, no counts.
# ============================================================
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

bundle = cox_fw
ctv = bundle["model"]
feats = safe_feature_list_for_survival(features_list)
v = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(surv_valid_idx)].copy()

# Relative hazards before (r0) and during (r1) the final week
X = make_design(preprocessed_df.loc[v.index], feats).reindex(
    columns=bundle["feature_columns"], fill_value=0)
X0, X1 = X.copy(), X.copy()
X0["final_week"], X1["final_week"] = 0, 1
for ic in bundle["interaction_columns"]:
    X0[ic] = 0
    X1[ic] = X[ic.replace("_x_FW", "")]
cols = ctv.params_.index
r0 = ctv.predict_partial_hazard(X0[cols]).to_numpy().ravel()
r1 = ctv.predict_partial_hazard(X1[cols]).to_numpy().ravel()

# Baseline cumulative hazard as a step function, and the piecewise survival function
bch = ctv.baseline_cumulative_hazard_
T_b, H_b = bch.index.to_numpy(float), bch.iloc[:, 0].to_numpy(float)
def H0(t):
    pos = np.searchsorted(T_b, t, side="right") - 1
    return np.where(pos >= 0, H_b[np.clip(pos, 0, None)], 0.0)

lt = np.maximum(pd.to_numeric(v["DaysFromOrderDateToScheduledDate"], errors="coerce")
                .to_numpy(float), MIN_LEN)
s_fw = np.clip(lt - SPLIT_OFFSET, 0, None)
def S(t):
    t = np.asarray(t, float)
    Hc = H0(np.minimum(t, s_fw)) * r0 + np.clip(H0(t) - H0(s_fw), 0, None) * r1 * (t > s_fw)
    return np.exp(-Hc)

# Outcomes; cancellations with an inconsistent timing record are excluded
cancelled = v["Cancelled"].eq(1).to_numpy()
tfc = v["TFC_days"].to_numpy(float)
ttc = v["TTC_days"].to_numpy(float)
valid = ~cancelled | ((tfc >= 0) & (ttc > 0))
late = cancelled & (tfc <= 7)
patients = preprocessed_df.loc[v.index, "patient_key"].to_numpy()
site = preprocessed_df.loc[v.index, "SiteDescHeader"].to_numpy()
ltg = preprocessed_df.loc[v.index, "LeadTimeRange"].astype(str).to_numpy()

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

# Analyses: p_late at booking (S5), and p_late | held at 21, 14 and 7 days before the exam (S4)
analyses = {"p_late at booking (S5)": (valid, S(s_fw) - S(lt))}
for d in [21, 14, 7]:
    e = lt - d
    held = valid & (lt > d) & (~cancelled | (ttc > e))
    p_held = (S(np.maximum(s_fw, e)) - S(lt)) / np.maximum(S(e), 1e-12)
    analyses[f"p_late | held, {d} days before (S4)"] = (held, p_held)

rows, by_group = [], []
for name, (m, p) in analyses.items():
    y = late[m]
    rows.append({"Probability": name,
                 "Share of validation appts (%)": round(100 * m.mean(), 1),
                 "Observed late rate": round(y.mean(), 3),
                 **with_ci(y, p[m], patients[m])})
    for label, g in [("LT group", ltg), ("Site", site)]:
        for k, val in enumerate(sorted(set(g[m]))):
            mm = m & (g == val)
            if late[mm].min() == late[mm].max():
                continue
            name_g = val if label == "LT group" else f"Site {k + 1}"
            by_group.append({"Probability": name, "Group": f"{label}: {name_g}",
                             "Observed": round(late[mm].mean(), 3),
                             "Mean predicted": round(p[mm].mean(), 3),
                             "AUROC": round(roc_auc_score(late[mm], p[mm]), 3)})

print("Calibration of the probabilities used by S5 and S4, validation set (95% patient-clustered CI)")
display(pd.DataFrame(rows).set_index("Probability"))
print("\nBy LT group and site")
display(pd.DataFrame(by_group).set_index(["Probability", "Group"]))

# Reliability by deciles of the predicted probability, at booking and 7 days before the exam
for name in ["p_late at booking (S5)", "p_late | held, 7 days before (S4)"]:
    m, p = analyses[name]
    q = pd.qcut(p[m], 10, labels=False, duplicates="drop")
    rel = pd.DataFrame({"decile": q, "pred": p[m], "obs": late[m].astype(int)}).groupby("decile").mean()
    print(f"\nReliability, {name}")
    display(rel.round(3).T)


# %% [same_appointment_comparison]
# ============================================================
# Same-appointment comparison: M4b probability at booking against the probability
# updated during the wait. Both are evaluated on exactly the same appointments,
# those still held at the landmark (21, 14 and 7 days before the exam).
# Rates and metrics only, no counts.
# ============================================================
p_book = S(s_fw) - S(lt)

def paired_auc_ci(y, pa, pb, pats, B=500, seed=42):
    """AUROC of both scores and of their difference (pb - pa), patient-clustered 95% CI."""
    y = y.astype(int)
    rng_b = np.random.default_rng(seed)
    groups = pd.Series(np.arange(len(y))).groupby(pats).indices
    keys = np.array(list(groups))
    boots = []
    for _ in range(B):
        r = np.concatenate([groups[k] for k in rng_b.choice(keys, len(keys), replace=True)])
        if y[r].min() == y[r].max():
            continue
        a, b = roc_auc_score(y[r], pa[r]), roc_auc_score(y[r], pb[r])
        boots.append((a, b, b - a))
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    a, b = roc_auc_score(y, pa), roc_auc_score(y, pb)
    return [f"{v:.3f} [{l:.3f}, {h:.3f}]" for v, l, h in zip((a, b, b - a), lo, hi)]

rows_same, rows_same_lt = [], []
for d in [21, 14, 7]:
    e = lt - d
    held = valid & (lt > d) & (~cancelled | (ttc > e))
    p_held = (S(np.maximum(s_fw, e)) - S(lt)) / np.maximum(S(e), 1e-12)
    y = late[held]
    auc_b, auc_h, diff = paired_auc_ci(y, p_book[held], p_held[held], patients[held])
    rows_same.append({
        "Days before exam": d,
        "Observed late rate": round(y.mean(), 3),
        "Mean predicted, booking": round(p_book[held].mean(), 3),
        "Mean predicted, updated": round(p_held[held].mean(), 3),
        "AUROC, booking": auc_b,
        "AUROC, updated": auc_h,
        "Difference (updated - booking)": diff,
        "Rank correlation": round(pd.Series(p_book[held]).corr(
            pd.Series(p_held[held]), method="spearman"), 3)})
    for g in sorted(set(ltg[held])):
        m = held & (ltg == g)
        if late[m].min() == late[m].max():
            continue
        rows_same_lt.append({
            "Days before exam": d, "LT group": g,
            "AUROC, booking": round(roc_auc_score(late[m], p_book[m]), 3),
            "AUROC, updated": round(roc_auc_score(late[m], p_held[m]), 3)})

print("Booking and updated probabilities on the same held appointments, validation set")
display(pd.DataFrame(rows_same).set_index("Days before exam").T)
print("\nBy LT group")
display(pd.DataFrame(rows_same_lt).set_index(["Days before exam", "LT group"]))


# %% [proportional_hazards]
# ============================================================
# Proportional hazards diagnostics
# Part A: Schoenfeld residual test for M4 (rank-transformed time), on the training data.
# Part B: M4b extended with a final-week interaction for every non-LT covariate.
#         Interaction hazard ratios near 1 mean that the effect of a covariate does not
#         change in the final week, so proportionality holds within M4b.
# With a large training set small departures are significant, so effect sizes matter.
# ============================================================
from lifelines.statistics import proportional_hazard_test
from lifelines import CoxTimeVaryingFitter
from scipy.stats import chi2

LT_COL = "DaysFromOrderDateToScheduledDate"

# ---- Rebuild the training data as in train_cox_ttc_survival_robust ----
df_surv_tr = build_survival_targets_ttc(preprocessed_df, max_followup_days=365)
df_surv_tr = df_surv_tr.loc[df_surv_tr.index.intersection(surv_train_idx)]
feats = safe_feature_list_for_survival(features_list)

X_m4 = make_design(df_surv_tr, feats).reindex(columns=cox_bundle["feature_columns"], fill_value=0)
d_m4 = X_m4.copy()
d_m4["duration_days"] = df_surv_tr.loc[X_m4.index, "duration_days"].astype(float)
d_m4["event"] = df_surv_tr.loc[X_m4.index, "event"].astype(int)

# ---- Part A: Schoenfeld test for M4 ----
ph = proportional_hazard_test(cox_bundle["model"], d_m4, time_transform="rank")
ph_tab = ph.summary[["test_statistic", "p"]].sort_values("test_statistic", ascending=False)

def feature_group(col):
    for g in ["LeadTimeRange", "ScheduledShift", "Season", "Type_Procedure", "LastNoShowDateCategory"]:
        if col.startswith(g):
            return g
    return col

ph_tab["group"] = [feature_group(c) for c in ph_tab.index]
print("Part A: M4, Schoenfeld test (rank time), largest test statistic per feature group")
display(ph_tab.groupby("group").agg(max_statistic=("test_statistic", "max"),
                                    n_terms=("p", "size"),
                                    n_p_below_001=("p", lambda p: int((p < 0.001).sum())))
              .sort_values("max_statistic", ascending=False).round(1))

# ---- Part B: M4b extended with final-week interactions for the non-LT covariates ----
X_m4b = clean_X_for_cox(make_design(df_surv_tr, feats), min_prevalence=10)
lt_tr = pd.to_numeric(df_surv_tr.loc[X_m4b.index, LT_COL], errors="coerce")
long_tr, inter_cols = build_final_week_long(
    X_m4b, df_surv_tr.loc[X_m4b.index, "duration_days"],
    df_surv_tr.loc[X_m4b.index, "event"], lt_tr, interact_with_lt=True)

ext_cols = []
for c in [c for c in X_m4b.columns if not c.startswith("LeadTimeRange_")]:
    ic = f"{c}_x_FW"
    long_tr[ic] = long_tr[c] * long_tr["final_week"]
    if long_tr[ic].sum() >= 10:
        ext_cols.append(ic)
    else:
        long_tr = long_tr.drop(columns=ic)

ctv_ext = CoxTimeVaryingFitter(penalizer=BEST_PEN)
ctv_ext.fit(long_tr, id_col="id", event_col="event",
            start_col="start", stop_col="stop", show_progress=False)

lr = 2 * (ctv_ext.log_likelihood_ - cox_fw["model"].log_likelihood_)
print(f"\nPart B: likelihood ratio test, extended M4b against M4b: "
      f"chi2 = {lr:.1f}, df = {len(ext_cols)}, p = {chi2.sf(lr, df=len(ext_cols)):.3g}")

ext = ctv_ext.summary.loc[ext_cols, ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
ext["group"] = [feature_group(c) for c in ext.index]
print("\nFinal-week interaction hazard ratios of the non-LT covariates")
print(f"Range of the interaction hazard ratios: {ext['exp(coef)'].min():.2f} to {ext['exp(coef)'].max():.2f}")
display(ext.round(2))

# Does the final-week effect itself change when the extra interactions are added?
print("\nFinal-week terms, M4b against extended M4b (hazard ratios)")
display(pd.DataFrame({
    "M4b": cox_fw["model"].summary.loc[["final_week"] + inter_cols, "exp(coef)"],
    "extended": ctv_ext.summary.loc[["final_week"] + inter_cols, "exp(coef)"]}).round(2))


# %% [proportional_hazards_prediction]
# ============================================================
# Does the PH departure of the non-LT covariates matter for prediction?
# Compare M4b with the extended M4b on the validation set:
# Late_7 AUROC, overall calibration gap and calibration by LT bin.
# ============================================================
assert set(X_m4b.columns) == set(cox_fw["feature_columns"])
bundle_ext = {"model": ctv_ext,
              "feature_columns": cox_fw["feature_columns"],
              "interaction_columns": inter_cols + ext_cols}
probs_ext = predict_late7_probs_final_week(bundle_ext, preprocessed_df, features_list, surv_valid_idx)

for name, probs in [("M4b", late7_probs_valid_fw), ("M4b extended", probs_ext)]:
    auc, gap = late7_eval(probs, surv_valid_idx)
    print(f"{name:<14} Late_7 AUROC = {auc:.3f} | calibration gap = {gap:+.3f}")

print("\nCalibration by LT bin")
for name, probs in [("M4b", late7_probs_valid_fw), ("M4b extended", probs_ext)]:
    print(f"--- {name}")
    display(summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=probs, idx=surv_valid_idx)
            [["LT_bin", "Mean_P(Late7 | Cancel)", "Obs_rate_Late7", "Calibration_gap"]].round(3))


# %% [lead_time_baselines]
# ============================================================
# Lead-time baselines, calibration metrics and patient-clustered bootstrap intervals
# ============================================================
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from lifelines import KaplanMeierFitter

LT_COL = "DaysFromOrderDateToScheduledDate"
N_BOOT = 500
rng = np.random.default_rng(100)
LT_EDGES = [-0.5, 7.5, 14.5, 30.5, 60.5, 90.5, 365.5]
LT_LABELS = ["0-7", "8-14", "15-30", "31-60", "61-90", "91-365"]

def lt_of(idx):
    return pd.to_numeric(preprocessed_df.loc[idx, LT_COL], errors="coerce").to_numpy(float)

def lt_bin(lt):
    return pd.cut(lt, LT_EDGES, labels=LT_LABELS).astype(str)

def stage2_mask(idx):
    """Cancellations with consistent timing and LT > 7: the Stage 2 population."""
    v = preprocessed_df_ttc.loc[idx]
    return (v["Cancelled"].eq(1) & v["TFC_days"].ge(0) & v["TTC_days"].gt(0) & v[LT_COL].gt(7)).to_numpy()

# ------------------------------------------------------------
# 1. Training data for the baselines (same training appointments as all models)
# ------------------------------------------------------------
tr_idx = X_train.index
tr2_idx = tr_idx[stage2_mask(tr_idx)]
y_tr2 = (preprocessed_df_ttc.loc[tr2_idx, "TFC_days"] <= 7).astype(int).to_numpy()
y_tr1 = preprocessed_df.loc[tr_idx, "Cancelled"].astype(int).to_numpy()

# Validation populations, aligned with the existing model scores
va2_idx = pd.Index(common_idx)          # Stage 2 population used by the DeLong tests
y_va2 = np.asarray(y_true_m4).astype(int)
va1_idx = X_valid.index
y_va1 = np.asarray(y_va_cancel).astype(int)

# ------------------------------------------------------------
# 2. Lead-time-only baselines
# ------------------------------------------------------------
def fit_bin_rate(idx, y):
    rates = pd.Series(y, index=lt_bin(lt_of(idx))).groupby(level=0).mean()
    return lambda new_idx: pd.Series(lt_bin(lt_of(new_idx))).map(rates).fillna(y.mean()).to_numpy()

def fit_spline_logit(idx, y):
    model = make_pipeline(SplineTransformer(n_knots=6, degree=3, include_bias=False),
                          LogisticRegression(max_iter=2000))
    model.fit(np.log1p(lt_of(idx)).reshape(-1, 1), y)
    return lambda new_idx: model.predict_proba(np.log1p(lt_of(new_idx)).reshape(-1, 1))[:, 1]

def fit_km_by_lt_bin(idx):
    """Kaplan-Meier of TTC within each LT bin, no patient features.
    Returns P(Late_7 | Cancel) = [S(LT-7.5) - S(LT)] / [1 - S(LT)] at each appointment's own LT."""
    v = preprocessed_df_ttc.loc[idx]
    lt = pd.to_numeric(v[LT_COL], errors="coerce")
    ttc = pd.to_numeric(v["TTC_days"], errors="coerce")
    event = v["Cancelled"].eq(1) & ttc.gt(0) & pd.to_numeric(v["TFC_days"], errors="coerce").ge(0)
    dur = np.where(event, ttc, lt)
    ok = lt.ge(1).to_numpy() & ~np.isnan(dur)
    bins = lt_bin(lt.to_numpy(float))
    fits = {}
    for b in np.unique(bins[ok]):
        m = ok & (bins == b)
        fits[b] = KaplanMeierFitter().fit(dur[m], event.to_numpy()[m])
    def predict(new_idx):
        lt_new = lt_of(new_idx)
        b_new = lt_bin(lt_new)
        out = np.full(len(lt_new), np.nan)
        for b, kmf in fits.items():
            m = b_new == b
            if m.any():
                s_start = kmf.survival_function_at_times(np.clip(lt_new[m] - 7.5, 0, None)).to_numpy()
                s_end = kmf.survival_function_at_times(lt_new[m]).to_numpy()
                out[m] = np.clip((s_start - s_end) / np.clip(1 - s_end, 1e-9, None), 0, 1)
        return out
    return predict

base2 = {
    "B1: LT-bin rate": fit_bin_rate(tr2_idx, y_tr2)(va2_idx),
    "B2: LT spline logit": fit_spline_logit(tr2_idx, y_tr2)(va2_idx),
    "B3: KM by LT bin": fit_km_by_lt_bin(tr_idx)(va2_idx),
}
base1 = {
    "B1: LT-bin rate": fit_bin_rate(tr_idx, y_tr1)(va1_idx),
    "B2: LT spline logit": fit_spline_logit(tr_idx, y_tr1)(va1_idx),
}

# ------------------------------------------------------------
# 3. Metrics with patient-clustered bootstrap
# ------------------------------------------------------------
def calib_slope(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y).coef_[0, 0]

def metrics(y, p, is_prob=True):
    out = {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p)}
    if is_prob:
        out.update({"Brier": brier_score_loss(y, p), "Mean gap": p.mean() - y.mean(),
                    "Slope": calib_slope(y, p)})
    return out

def clustered_ci(y, p, patients, is_prob=True):
    """95% percentile CI, resampling patients rather than appointments."""
    point = metrics(y, p, is_prob)
    groups = pd.Series(np.arange(len(y))).groupby(np.asarray(patients)).indices
    keys = np.array(list(groups))
    boots = []
    for _ in range(N_BOOT):
        rows = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        if y[rows].min() == y[rows].max():
            continue
        boots.append(metrics(y[rows], p[rows], is_prob))
    boots = pd.DataFrame(boots)
    return {m: f"{point[m]:.3f} [{boots[m].quantile(.025):.3f}, {boots[m].quantile(.975):.3f}]" for m in point}

pat2 = preprocessed_df.loc[va2_idx, "patient_key"].to_numpy()
pat1 = preprocessed_df.loc[va1_idx, "patient_key"].to_numpy()

rows2 = []
for name, p in {**{k: np.asarray(v, float) for k, v in stage2_scores.items()}, **base2}.items():
    rows2.append({"Score": name, **clustered_ci(y_va2, p, pat2, is_prob=(name != "M3"))})
table2 = pd.DataFrame(rows2).set_index("Score")
print(f"Stage 2: P(Late_7 | Cancel), validation cancellations with LT > 7 "
      f"(observed late share {y_va2.mean():.3f}). 95% CI from {N_BOOT} patient-clustered bootstrap samples.")
print("M3 is a proxy score, not a probability, so only its ranking metrics are shown.")
display(table2)

rows1 = [{"Score": "Stage 1 (XGBoost)", **clustered_ci(y_va1, np.asarray(p1_valid, float), pat1)}]
for name, p in base1.items():
    rows1.append({"Score": name, **clustered_ci(y_va1, p, pat1)})
table1 = pd.DataFrame(rows1).set_index("Score")
print(f"\nStage 1: P(Cancel), all validation appointments (observed rate {y_va1.mean():.3f})")
display(table1)

table2.to_csv("phase2_stage2_metrics_ci.csv")
table1.to_csv("phase2_stage1_metrics_ci.csv")

# ------------------------------------------------------------
# 4. Reliability curve, Stage 2 (deciles of predicted probability, clustered 95% CI)
#    Diagonal reference only; no horizontal lines
# ------------------------------------------------------------
def reliability(y, p, patients, n_bins=10):
    q = pd.qcut(p, n_bins, duplicates="drop", labels=False)
    df = pd.DataFrame({"y": y, "p": p, "q": q, "pat": patients})
    pts = df.groupby("q").agg(p=("p", "mean"), y=("y", "mean"))
    groups = df.groupby("pat").indices
    keys = np.array(list(groups))
    bs = []
    for _ in range(200):
        rows = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        bs.append(df.iloc[rows].groupby("q")["y"].mean())
    bs = pd.DataFrame(bs)
    return pts, bs.quantile(.025), bs.quantile(.975)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Perfect calibration")
for name, color in [("M1", "#1f77b4"), ("M2", "#ff7f0e"), ("M4b", "#2ca02c"), ("B2: LT spline logit", "#7f7f7f")]:
    p = np.asarray(stage2_scores[name] if name in stage2_scores else base2[name], float)
    pts, lo, hi = reliability(y_va2, p, pat2)
    ax.errorbar(pts["p"], pts["y"], yerr=[pts["y"] - lo, hi - pts["y"]], fmt="o-", capsize=3,
                color=color, label=name.replace("B2: LT spline logit", "LT spline"), markersize=4, linewidth=1)
ax.set_xlabel("Mean predicted P(Late_7 | Cancel)")
ax.set_ylabel("Observed share of late cancellations")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(False)
ax.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("Fig_Calibration_Stage2.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()


# %% [paired_auroc_differences]
# ============================================================
# Paired AUROC differences with patient-clustered bootstrap CIs
# The DeLong tests treat appointments as independent; these intervals do not.
# Same Stage 2 validation population; in each bootstrap sample the same patients
# are used for both scores of a pair. Holm correction over all pairs shown.
# ============================================================
from itertools import combinations

rng_d = np.random.default_rng(200)
scores = {k: np.asarray(v, float) for k, v in stage2_scores.items()}
scores["LT spline"] = np.asarray(base2["B2: LT spline logit"], float)

groups = pd.Series(np.arange(len(y_va2))).groupby(pat2).indices
keys = np.array(list(groups))
boot_rows = []
for _ in range(N_BOOT):
    rows = np.concatenate([groups[k] for k in rng_d.choice(keys, len(keys), replace=True)])
    yb = y_va2[rows]
    if yb.min() == yb.max():
        continue
    boot_rows.append({n: roc_auc_score(yb, s[rows]) for n, s in scores.items()})
boot = pd.DataFrame(boot_rows)
point = {n: roc_auc_score(y_va2, s) for n, s in scores.items()}

# DeLong p-values for comparison only
delong_p = {frozenset((r.Model_A, r.Model_B)): r.p_value for r in delong_df.itertuples()}

pairs = list(combinations(stage2_scores.keys(), 2)) + [("LT spline", m) for m in ["M1", "M2", "M4b"]]
res = []
for a, b in pairs:
    d = boot[a] - boot[b]
    p_boot = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    res.append({"A": a, "B": b,
                "AUROC A": round(point[a], 3), "AUROC B": round(point[b], 3),
                "Diff": round(point[a] - point[b], 3),
                "95% CI": f"[{d.quantile(.025):.3f}, {d.quantile(.975):.3f}]",
                "p bootstrap": p_boot,
                "p DeLong": delong_p.get(frozenset((a, b)), np.nan)})
res = pd.DataFrame(res)

# Holm correction over all pairs
order = np.argsort(res["p bootstrap"].to_numpy())
m = len(res)
holm = np.empty(m)
running = 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (m - rank) * res.loc[i, "p bootstrap"]))
    holm[i] = running
res["p Holm"] = holm

print(f"Stage 2 AUROC differences, {len(boot)} patient-clustered bootstrap samples "
      f"(p resolution about {1 / len(boot):.3f})")
display(res.round(3))
res.to_csv("auroc_differences_clustered.csv", index=False)


# %% [excluded_cancellations]
# ============================================================
# Cancellations without a consistent timing record against the retained cancellations
# Percentages, medians and quartiles only.
# ============================================================
LT_COL = "DaysFromOrderDateToScheduledDate"
d = preprocessed_df_ttc
status = d["Show/NoShow/Cancelled"]
ttc = pd.to_numeric(d["TTC_days"], errors="coerce")
tfc = pd.to_numeric(d["TFC_days"], errors="coerce")
is_c = status.eq("Cancelled")
valid = is_c & ttc.ge(1) & tfc.ge(0)
invalid = is_c & ~valid

# Reason for exclusion
reason = pd.Series("Valid", index=d.index)
reason[invalid & (ttc.isna() | tfc.isna())] = "Missing cancellation date"
reason[invalid & tfc.lt(0)] = "Cancelled after the exam date"
reason[invalid & tfc.ge(0) & ttc.lt(1)] = "TTC below one day"
print(f"Share of cancellations without a consistent timing record: {invalid.sum() / is_c.sum():.1%}")
print("\nReasons (% of the excluded cancellations)")
display((reason[invalid].value_counts(normalize=True) * 100).round(1))

# How long after the exam are the late records entered?
after = invalid & tfc.lt(0)
days_after = -tfc[after]
print(f"\nCancelled after the exam date: days after the exam, median [IQR] = "
      f"{days_after.median():.1f} [{days_after.quantile(.25):.1f}, {days_after.quantile(.75):.1f}]")
print(f"  share recorded within 1 day after the exam: {(days_after <= 1).mean():.1%}")
print(f"  share recorded within 7 days after the exam: {(days_after <= 7).mean():.1%}")

def profile(mask):
    x = d.loc[mask]
    lt = pd.to_numeric(x[LT_COL], errors="coerce")
    out = {"LT days, median [IQR]": f"{lt.median():.0f} [{lt.quantile(.25):.0f}, {lt.quantile(.75):.0f}]"}
    for col, label in [("LeadTimeRange", "LT"), ("ScheduledShift", "Shift"),
                       ("Season", "Season"), ("SiteDescHeader", "Site")]:
        if col in x.columns:
            for k, v in (x[col].astype(str).value_counts(normalize=True).sort_index() * 100).round(1).items():
                out[f"{label}: {k} (%)"] = v
    od = pd.to_datetime(x["OrderDate"], utc=True, errors="coerce")
    for k, v in (od.dt.year.value_counts(normalize=True).sort_index() * 100).round(1).items():
        out[f"Booking year: {k} (%)"] = v
    return pd.Series(out)

comp_excl = pd.concat({"Retained cancellations": profile(valid),
                       "Excluded cancellations": profile(invalid)}, axis=1)
pd.set_option("display.max_rows", 200)
display(comp_excl)
comp_excl.to_csv("excluded_cancellations_profile.csv")


# %% [same_day_cancellations]
# ============================================================
# Sensitivity: appointments booked and cancelled on the same day
# These records were removed in preprocessing. Here they are restored with the same
# site and missing-value cleaning, LT within 0 to 365 days and the same deduplication,
# to see how they change the timing pattern. Percentages only.
# ============================================================
LT_COL = "DaysFromOrderDateToScheduledDate"
DEDUP_KEY = ["patient_key", "Gender_Code", "Scheduled_Start_Date", "Type_Procedure", "NoShow", "Cancelled"]

raw = clean_data(df_MRI.copy())
for c in ["OrderDate", "Cancelled_Date", "Scheduled_Start_Date"]:
    raw[c] = pd.to_datetime(raw[c], errors="coerce", utc=True)

# Booked again on the same day for the same patient and procedure (a possible correction or rebooking)
book_day = raw["OrderDate"].dt.normalize()
n_same_key = raw.groupby([raw["patient_key"], raw["Type_Procedure"], book_day])["OrderDate"].transform("size")

is_sd = raw["Cancelled_Date"].notna() & (raw["OrderDate"].dt.normalize() == raw["Cancelled_Date"].dt.normalize())
sd = raw[is_sd].copy()
sd["rebooked_same_day"] = n_same_key[is_sd] >= 2
sd = sd.drop_duplicates(subset=DEDUP_KEY)
lt_sd = (sd["Scheduled_Start_Date"].dt.normalize() - sd["OrderDate"].dt.normalize()).dt.days
sd = sd[lt_sd.between(0, 365)]
lt_sd = lt_sd[sd.index]

ttc_sd = (sd["Cancelled_Date"] - sd["OrderDate"]).dt.total_seconds() / 86400   # days, below 1
tfc_sd = (sd["Scheduled_Start_Date"] - sd["Cancelled_Date"]).dt.total_seconds() / 86400

# Retained cancellations with a consistent timing record (the descriptive analysis set)
d = preprocessed_df_ttc
ttc_v = pd.to_numeric(d["TTC_days"], errors="coerce")
tfc_v = pd.to_numeric(d["TFC_days"], errors="coerce")
valid = d["Show/NoShow/Cancelled"].eq("Cancelled") & ttc_v.ge(1) & tfc_v.ge(0)
ttc_v, tfc_v = ttc_v[valid], tfc_v[valid]

print(f"Same-day records restored: {len(sd) / (len(sd) + len(ttc_v)):.1%} of all cancellations if they were counted")
print(f"  rebooked for the same patient and procedure on the same day: {sd['rebooked_same_day'].mean():.1%}")
print(f"  hours from booking to cancellation, median [IQR]: {24 * ttc_sd.median():.1f} "
      f"[{24 * ttc_sd.quantile(.25):.1f}, {24 * ttc_sd.quantile(.75):.1f}]")
print(f"  LT days, median [IQR]: {lt_sd.median():.0f} [{lt_sd.quantile(.25):.0f}, {lt_sd.quantile(.75):.0f}]"
      f" | LT <= 7 days: {(lt_sd <= 7).mean():.1%}")

def timing_profile(ttc, tfc):
    return pd.Series({
        "TTC on the booking day (%)": round(100 * (ttc < 1).mean(), 1),
        "TTC 1-7 days (%)": round(100 * ttc.between(1, 7).mean(), 1),
        "TTC 8-21 days (%)": round(100 * ((ttc > 7) & (ttc <= 21)).mean(), 1),
        "TTC above 21 days (%)": round(100 * (ttc > 21).mean(), 1),
        "TTC up to 7 days, total (%)": round(100 * (ttc <= 7).mean(), 1),
        "TTC up to 21 days, total (%)": round(100 * (ttc <= 21).mean(), 1),
        "Final week, TFC <= 7 (%)": round(100 * (tfc <= 7).mean(), 1),
    })

comp_sd = pd.concat({
    "Without same-day (as in the paper)": timing_profile(ttc_v, tfc_v),
    "With same-day restored": timing_profile(pd.concat([ttc_v, ttc_sd]), pd.concat([tfc_v, tfc_sd])),
    "With same-day, excluding same-day rebookings": timing_profile(
        pd.concat([ttc_v, ttc_sd[~sd["rebooked_same_day"]]]),
        pd.concat([tfc_v, tfc_sd[~sd["rebooked_same_day"]]])),
}, axis=1)
display(comp_sd)
comp_sd.to_csv("same_day_sensitivity.csv")


# %% [missing_values]
# ============================================================
# Missing values before the NoRecord category
# (1) Raw extract: NaN in the source columns that exist there.
# (2) Training and validation: share of NoRecord, -999 or NaN in the final features,
#     and in age and sex (descriptive only). Percentages only.
# ============================================================
FINAL_FEATURES = ["LeadTimeRange", "ScheduledShift", "Season", "Type_Procedure", "LastNoShowDateCategory"]
EXTRA = ["Age", "AgeRange", "Gender_Code"]
GENERAL_TOKENS = {"NoRecord", "nan", "NaN", "None", "-999", "-999.0"}
SEX_UNKNOWN = set(LABELS['sex_unknown'])

def missing_share(s, col):
    tokens = GENERAL_TOKENS | (SEX_UNKNOWN if col == "Gender_Code" else set())
    as_str = s.astype(str).str.strip()
    return round(100 * (s.isna() | as_str.isin(tokens)).mean(), 2)

cols = FINAL_FEATURES + EXTRA

# (1) Raw extract, before any cleaning or imputation
raw_cols = [c for c in cols + ["OrderDate", "Scheduled_Start_Date"] if c in df_MRI.columns]
raw_missing = pd.Series({c: round(100 * df_MRI[c].isna().mean(), 2) for c in raw_cols}, name="Raw extract, NaN (%)")

# (2) Training and validation, after the pipeline
tr = preprocessed_df.loc[X_train.index]
va = preprocessed_df.loc[X_valid.index]
model_missing = pd.DataFrame({
    "Training, NoRecord or missing (%)": {c: missing_share(tr[c], c) for c in cols if c in tr.columns},
    "Validation, NoRecord or missing (%)": {c: missing_share(va[c], c) for c in cols if c in va.columns},
})

missing_table = pd.concat([raw_missing, model_missing], axis=1)
print("Missing values (percent of records)")
display(missing_table)
missing_table.to_csv("missing_values.csv")


# %% [m4b_lead_time_only]
# ============================================================
# M4b with the lead time only: does the final-week structure, rather than the
# patient features, carry the value of M4b?
#
# Same training appointments, same tuned penalizer (BEST_PEN), same final-week split.
# ============================================================
LT_ONLY_FEATURES = ["LeadTimeRange"]

cox_fw_lt = train_cox_final_week(preprocessed_df, LT_ONLY_FEATURES, X_train.index, penalizer=BEST_PEN)
print(f"M4b (LT only): {cox_fw_lt['n_appointments']:,} appointments, "
      f"{len(cox_fw_lt['feature_columns'])} covariates + {len(cox_fw_lt['interaction_columns'])} final-week interactions")

# Final-week hazard ratios: full M4b against the LT-only version
hr = pd.DataFrame({
    "M4b full": cox_fw["model"].summary.loc[["final_week"] + cox_fw["interaction_columns"], "exp(coef)"],
    "M4b LT only": cox_fw_lt["model"].summary.loc[["final_week"] + cox_fw_lt["interaction_columns"], "exp(coef)"],
}).round(2)
print("\nFinal-week hazard ratios:")
display(hr)

# Predictions on the same Stage 2 validation population as the other scores
probs_lt = predict_late7_probs_final_week(cox_fw_lt, preprocessed_df, LT_ONLY_FEATURES, surv_valid_idx)
p_m4b_lt = probs_lt["P(Late_7 | Cancel_before_appt)"].reindex(va2_idx).to_numpy(float)
assert not np.isnan(p_m4b_lt).any(), "missing predictions for part of the Stage 2 population"

rows = []
for name, p in [("M4b full", np.asarray(stage2_scores["M4b"], float)),
                ("M4b LT only", p_m4b_lt),
                ("LT spline logistic", base2["B2: LT spline logit"])]:
    rows.append({"Score": name, **clustered_ci(y_va2, p, pat2)})
comp = pd.DataFrame(rows).set_index("Score")
print(f"\nStage 2, validation cancellations with LT > 7 (observed late share {y_va2.mean():.3f}), "
      f"95% CI from {N_BOOT} patient-clustered bootstrap samples")
display(comp)

# Calibration by LT bin, same table as for M4 and M4b
print("\nCalibration by LT bin, M4b LT only:")
display(summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=probs_lt, idx=surv_valid_idx))

# How different are the two M4b versions appointment by appointment?
p_full = np.asarray(stage2_scores["M4b"], float)
print(f"Correlation of the two M4b versions: {np.corrcoef(p_full, p_m4b_lt)[0, 1]:.3f} | "
      f"mean absolute difference: {np.abs(p_full - p_m4b_lt).mean():.3f}")
comp.to_csv("m4b_lt_only_comparison.csv")
