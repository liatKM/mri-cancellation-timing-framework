"""Cancellation timing: M1 to M4b.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [design_matrix]
def make_design(df: pd.DataFrame, feature_list):
    """
    Build a design matrix:
      - keep only features in feature_list
      - cast bool to uint8
      - one-hot encode object/category columns (uint8)
    """
    keep = [c for c in feature_list if c in df.columns]
    X = df[keep].copy()

    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    for c in bool_cols:
        X[c] = X[c].astype("uint8")

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    for c in cat_cols:
        X[c] = X[c].astype("category")
    return pd.get_dummies(X, columns=cat_cols, dtype="uint8")


# %% [survival_targets]
def build_survival_targets_ttc(
    df: pd.DataFrame,
    order_col="OrderDate",
    cancel_col="Cancelled_Date",
    sched_col="Scheduled_Start_Date",
    cancel_flag_col="Cancelled",
    max_followup_days=365
):
    out = df.copy()

    # Ensure datetimes (UTC like you used elsewhere)
    out[order_col]  = pd.to_datetime(out[order_col], errors="coerce", utc=True)
    out[cancel_col] = pd.to_datetime(out[cancel_col], errors="coerce", utc=True)
    out[sched_col]  = pd.to_datetime(out[sched_col], errors="coerce", utc=True)

    has_order = out[order_col].notna()
    has_sched = out[sched_col].notna()

    is_cancel_flag = pd.to_numeric(out.get(cancel_flag_col), errors="coerce").eq(1)
    has_cancel_dt = out[cancel_col].notna()
    cancel_before_sched = has_sched & has_cancel_dt & (out[cancel_col] <= out[sched_col])

    # event=1 only if cancellation is valid and before scheduled date
    event = (has_order & is_cancel_flag & has_cancel_dt & cancel_before_sched).astype(int)

    # end_time: cancellation time if event==1 else scheduled time (censor)
    end_time = pd.Series(
        np.where(event.to_numpy(dtype=bool), out[cancel_col].to_numpy(), out[sched_col].to_numpy()),
        index=out.index
    )
    end_time = pd.to_datetime(end_time, errors="coerce", utc=True)

    # duration in days
    duration_days = (end_time - out[order_col]).dt.total_seconds() / 86400.0
    duration_days = pd.to_numeric(duration_days, errors="coerce")

    valid = (
        has_order & has_sched &
        duration_days.notna() &
        (duration_days >= 0) &
        (duration_days <= max_followup_days)
    )

    out = out.loc[valid].copy()
    out["duration_days"] = duration_days.loc[valid].astype(float)
    out["event"] = event.loc[valid].astype(int)

    return out


# %% [survival_features]
def safe_feature_list_for_survival(feature_list):
    drop = {
        "Cancelled", "Cancelled_Date",
        "TTC_days","TFC_days","TTC_hours","TFC_hours",
        "duration_days","event"
    }
    return [c for c in feature_list if c not in drop]


# %% [clean_design_matrix]
def clean_X_for_cox(X: pd.DataFrame, min_prevalence=5):
    """
    - drop constant columns
    - replace inf with nan and drop columns with any nan
    - optionally drop very rare one-hot columns (sum < min_prevalence)
    """
    Xc = X.copy()

    # make numeric
    Xc = Xc.apply(pd.to_numeric, errors="coerce")

    # inf -> nan
    Xc = Xc.replace([np.inf, -np.inf], np.nan)

    # drop columns with any NaN
    na_cols = Xc.columns[Xc.isna().any()].tolist()
    if na_cols:
        Xc = Xc.drop(columns=na_cols)

    # drop constant (variance=0)
    nunq = Xc.nunique(dropna=False)
    const_cols = nunq[nunq <= 1].index.tolist()
    if const_cols:
        Xc = Xc.drop(columns=const_cols)

    # drop ultra-rare one-hot (helps separation)
    # works well because your dummies are uint8/0-1
    if min_prevalence is not None and min_prevalence > 0:
        rare_cols = [c for c in Xc.columns if Xc[c].sum() < min_prevalence]
        if rare_cols:
            Xc = Xc.drop(columns=rare_cols)

    return Xc


# %% [cox_functions]
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

def train_cox_ttc_survival_robust(
    df_all: pd.DataFrame,
    feature_list,
    train_idx,
    valid_idx,
    order_col="OrderDate",
    cancel_col="Cancelled_Date",
    sched_col="Scheduled_Start_Date",
    cancel_flag_col="Cancelled",
    max_followup_days=365,
    penalizer=2.0,          # stronger than before
    l1_ratio=0.0,           # keep ridge by default
    min_prevalence=10       # drop rare dummies
):
    # targets
    df_surv = build_survival_targets_ttc(
        df_all,
        order_col=order_col,
        cancel_col=cancel_col,
        sched_col=sched_col,
        cancel_flag_col=cancel_flag_col,
        max_followup_days=max_followup_days
    )

    df_tr = df_surv.loc[df_surv.index.intersection(train_idx)].copy()
    df_va = df_surv.loc[df_surv.index.intersection(valid_idx)].copy()

    feats = safe_feature_list_for_survival(feature_list)

    X_tr = make_design(df_tr, feats)
    X_va = make_design(df_va, feats)
    X_tr, X_va = X_tr.align(X_va, join="outer", axis=1, fill_value=0)

    # clean columns (must clean TRAIN first, then apply same columns to VALID)
    X_tr_clean = clean_X_for_cox(X_tr, min_prevalence=min_prevalence)
    X_va_clean = X_va[X_tr_clean.columns].copy()

    d_tr = X_tr_clean.copy()
    d_tr["duration_days"] = df_tr.loc[X_tr_clean.index, "duration_days"].astype(float)
    d_tr["event"] = df_tr.loc[X_tr_clean.index, "event"].astype(int)

    d_va = X_va_clean.copy()
    d_va["duration_days"] = df_va.loc[X_va_clean.index, "duration_days"].astype(float)
    d_va["event"] = df_va.loc[X_va_clean.index, "event"].astype(int)

    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)

    # fit options that help convergence
    cph.fit(
        d_tr,
        duration_col="duration_days",
        event_col="event",
        robust=True,
        fit_options={"step_size": 0.5}   # smaller steps
    )

    # C-index on VALID
    risk_va = cph.predict_partial_hazard(d_va).values.ravel()
    cindex = concordance_index(d_va["duration_days"].values, -risk_va, d_va["event"].values)

    return {
        "model": cph,
        "cindex_valid": float(cindex),
        "X_valid": X_va_clean,
        "df_valid_surv": d_va[["duration_days","event"]],
        "feature_columns": X_tr_clean.columns.tolist(),
        "dropped_cols_info": {
            "orig_n_features": X_tr.shape[1],
            "kept_n_features": X_tr_clean.shape[1]
        }
    }


# %% [cox_first_fit]
cox_bundle = train_cox_ttc_survival_robust(
    df_all=preprocessed_df,
    feature_list=features_list,
    train_idx=X_train.index,
    valid_idx=X_valid.index,
    cancel_flag_col="Cancelled",
    order_col="OrderDate",
    cancel_col="Cancelled_Date",
    sched_col="Scheduled_Start_Date",
    max_followup_days=365,
    penalizer=2.0,
    min_prevalence=10
)

print("C-index (VALID):", cox_bundle["cindex_valid"])
print(cox_bundle["dropped_cols_info"])
cox_bundle["model"].print_summary()


# %% [interval_length]
MIN_LEN = 0.25  # minimum interval length in days, same value as in M4b


# %% [cox_late_probabilities]
# ----------------------------
# 1) Predict P(Late_7) from Cox survival model
# ----------------------------
def predict_late7_probs_from_cox(
    cox_bundle,
    df_all: pd.DataFrame,
    feature_list,
    idx,  # e.g. X_valid.index or any index subset
    lt_col="DaysFromOrderDateToScheduledDate",
    offset=7.5,  # start of the final week on the TTC scale, same as M4b
):
    """
    M4 survival probabilities, evaluated the same way as M4b:
    S(t) = exp(-H0(t) * exp(beta'x)), with the Breslow baseline H0 as a step function.
    The final week is (LT - 7.5, LT]: TFC <= 7 on whole days, and the boundary
    is placed between days, away from the integer event times.
    For LT <= 7.5 the start is clipped to 0, where S(0) = 1 exactly.
    """
    cph = cox_bundle["model"]
    feats = safe_feature_list_for_survival(feature_list)

    df_sc = df_all.loc[df_all.index.intersection(idx)].copy()
    X = make_design(df_sc, feats).reindex(columns=cox_bundle["feature_columns"], fill_value=0)
    LT = pd.to_numeric(df_sc[lt_col], errors="coerce")

    r = cph.predict_partial_hazard(X).to_numpy().ravel()
    bch = cph.baseline_cumulative_hazard_
    times, H = bch.index.to_numpy(float), bch.iloc[:, 0].to_numpy(float)

    def H0(t):
        pos = np.searchsorted(times, t, side="right") - 1
        return np.where(pos >= 0, H[np.clip(pos, 0, None)], 0.0)

    lt_ = np.maximum(LT.to_numpy(float), MIN_LEN)
    s = np.clip(LT.to_numpy(float) - offset, 0, None)
    S_s, S_lt = np.exp(-H0(s) * r), np.exp(-H0(lt_) * r)

    p_late7 = np.clip(S_s - S_lt, 0, 1)
    p_cancel = np.clip(1 - S_lt, 0, 1)
    out = pd.DataFrame({
        "LT_days": LT,
        "S(LT-7)": S_s,          # column name kept for the downstream cells
        "S(LT)": S_lt,
        "P(Late_7)": p_late7,
        "P(Cancel_before_appt)": p_cancel,
        "P(Late_7 | Cancel_before_appt)": np.clip(p_late7 / (p_cancel + 1e-12), 0, 1),
    }, index=df_sc.index)
    return out[out["LT_days"].notna()].sort_values("LT_days")


# ----------------------------
# 2) Summarize by LT bins: Mean predicted P(Late_7) vs observed Late_7 rate (TFC<=7)
# ----------------------------
def summarize_late7_by_lt_bins(
    df_all: pd.DataFrame,
    probs_df: pd.DataFrame,
    idx,
    lt_col="DaysFromOrderDateToScheduledDate",
    tfc_col="TFC_days",
    lt_bins=(0, 7, 14, 30, 60, 90, 365),
    lt_labels=("0-7", "8-14", "15-30", "31-60", "61-90", "91-365")
):
    df_va = df_all.loc[df_all.index.intersection(idx)].copy()

    LT  = pd.to_numeric(df_va[lt_col], errors="coerce")
    tfc = pd.to_numeric(df_va[tfc_col], errors="coerce")

    # IMPORTANT: Late_7 should be 0<=TFC<=7 (avoid weird negatives if exist)


    # observed Late_7 ONLY among "cancel before appointment" rows
    # TFC < 0 => cancelled after scheduled start => not comparable to the survival event definition
    y_obs = pd.Series(np.nan, index=df_va.index, dtype=float)
    mask_cancel_before = tfc.notna() & (tfc >= 0) & df_va["Cancelled"].eq(1)
    y_obs.loc[mask_cancel_before] = ((tfc.loc[mask_cancel_before] <= 7)).astype(float)


    bins = pd.cut(LT, bins=lt_bins, labels=lt_labels, include_lowest=True, right=True)

    tmp = pd.DataFrame({
        "LT_bin": bins,
        "P_Late7_cond": probs_df.reindex(df_va.index)["P(Late_7 | Cancel_before_appt)"],
        "y_obs_Late7": y_obs
    }, index=df_va.index)

    tmp = tmp[tmp["LT_bin"].notna()].copy()

    g = tmp.groupby("LT_bin", observed=False, sort=False)


    out = pd.DataFrame({
        "N": g.size(),
        "N_cancel_before": g["y_obs_Late7"].apply(lambda s: s.notna().sum()),
        "Mean_P(Late7 | Cancel)": g["P_Late7_cond"].mean(),
        "Obs_rate_Late7": g["y_obs_Late7"].mean(),
    }).reset_index()


    out["Calibration_gap"] = out["Mean_P(Late7 | Cancel)"] - out["Obs_rate_Late7"]
    out[["Mean_P(Late7 | Cancel)", "Obs_rate_Late7", "Calibration_gap"]] = out[["Mean_P(Late7 | Cancel)", "Obs_rate_Late7", "Calibration_gap"]].round(4)

    out["LT_bin"] = pd.Categorical(out["LT_bin"], categories=list(lt_labels), ordered=True)
    out = out.sort_values("LT_bin").reset_index(drop=True)
    return out


# %% [cox_first_calibration]
# ----------------------------
# 3) RUN
# ----------------------------
late7_probs_valid = predict_late7_probs_from_cox(
    cox_bundle=cox_bundle,
    df_all=preprocessed_df,
    feature_list=features_list,
    idx=X_valid.index,
    lt_col="DaysFromOrderDateToScheduledDate"
)

late7_lt_summary = summarize_late7_by_lt_bins(
    df_all=preprocessed_df_ttc,
    probs_df=late7_probs_valid,
    idx=X_valid.index,
    lt_col="DaysFromOrderDateToScheduledDate",
    tfc_col="TFC_days"
)

# Explicit column names
late7_lt_summary = late7_lt_summary.rename(columns={
    "Mean_P(Late7 | Cancel)": "Cox survival model prediction: Mean P(Late_7 | Cancel before appt)",
    "Obs_rate_Late7": "Observed rate: P(TFC<=7 | Cancel before appt)",
    "Calibration_gap": "Calibration gap (Cox - Observed)"
})

late7_lt_summary


display(late7_lt_summary)


# %% [final_week_functions]
from lifelines import CoxTimeVaryingFitter

SPLIT_OFFSET = 7.5   # final week starts 7.5 days before the exam, so TFC <= 7 (integer days) falls inside it
MIN_LEN = 0.25       # minimal interval length for zero-duration records (LT = 0)


def build_final_week_long(X, duration, event, lt, interact_with_lt=True):
    """
    Split each appointment into a pre-final-week interval and a final-week interval
    (start, stop], with a time-varying indicator 'final_week'.
    """
    d = np.maximum(duration.to_numpy(float), MIN_LEN)
    e = event.to_numpy(int)
    s = lt.to_numpy(float) - SPLIT_OFFSET
    ids = X.index.to_numpy()
    has_pre = s > 0

    pre = pd.DataFrame({
        'id': ids[has_pre], 'start': 0.0,
        'stop': np.minimum(d[has_pre], s[has_pre]),
        'event': (e[has_pre] == 1) & (d[has_pre] <= s[has_pre]),
        'final_week': 0,
    })
    in_post = (~has_pre) | (d > s)
    post = pd.DataFrame({
        'id': ids[in_post],
        'start': np.where(has_pre[in_post], s[in_post], 0.0),
        'stop': d[in_post],
        'event': e[in_post] == 1,
        'final_week': 1,
    })
    long = pd.concat([pre, post], ignore_index=True)
    long['event'] = long['event'].astype(int)
    long = long.merge(X, left_on='id', right_index=True, how='left')

    # Final-week effect allowed to differ by LT group
    inter_cols = []
    if interact_with_lt:
        for c in [c for c in X.columns if c.startswith('LeadTimeRange_')]:
            ic = f'{c}_x_FW'
            long[ic] = long[c] * long['final_week']
            # Skip LT groups that are entirely within the final week (identical to the main effect)
            if (long[ic] == long[c]).all() or long[ic].sum() == 0:
                long = long.drop(columns=ic)
            else:
                inter_cols.append(ic)
    return long, inter_cols


def train_cox_final_week(df_all, feature_list, train_idx, penalizer=2.0,
                         min_prevalence=10, interact_with_lt=True,
                         lt_col='DaysFromOrderDateToScheduledDate'):
    df_surv = build_survival_targets_ttc(df_all, max_followup_days=365)
    df_tr = df_surv.loc[df_surv.index.intersection(train_idx)].copy()

    feats = safe_feature_list_for_survival(feature_list)
    X_tr = clean_X_for_cox(make_design(df_tr, feats), min_prevalence=min_prevalence)
    lt = pd.to_numeric(df_tr.loc[X_tr.index, lt_col], errors='coerce')

    long_tr, inter_cols = build_final_week_long(
        X_tr, df_tr.loc[X_tr.index, 'duration_days'], df_tr.loc[X_tr.index, 'event'],
        lt, interact_with_lt)

    ctv = CoxTimeVaryingFitter(penalizer=penalizer)
    ctv.fit(long_tr, id_col='id', event_col='event',
            start_col='start', stop_col='stop', show_progress=False)

    return {'model': ctv,
            'feature_columns': X_tr.columns.tolist(),
            'interaction_columns': inter_cols,
            'n_appointments': int(len(X_tr)),
            'n_events': int(df_tr.loc[X_tr.index, 'event'].sum()),
            'n_intervals': int(len(long_tr))}


def predict_late7_probs_final_week(bundle, df_all, feature_list, idx,
                                   lt_col='DaysFromOrderDateToScheduledDate'):
    """
    S(t) = exp(-H(t)), with the cumulative hazard accumulated piecewise:
    baseline hazard times exp(risk without final week) up to LT - 7.5,
    and times exp(risk with final week) from LT - 7.5 to LT.
    """
    ctv = bundle['model']
    feats = safe_feature_list_for_survival(feature_list)
    df_sc = df_all.loc[df_all.index.intersection(idx)].copy()

    X = make_design(df_sc, feats).reindex(columns=bundle['feature_columns'], fill_value=0)
    LT = pd.to_numeric(df_sc[lt_col], errors='coerce')

    # Covariate states before and during the final week
    X0, X1 = X.copy(), X.copy()
    X0['final_week'], X1['final_week'] = 0, 1
    for ic in bundle['interaction_columns']:
        X0[ic] = 0
        X1[ic] = X[ic.replace('_x_FW', '')]
    cols = ctv.params_.index
    r0 = ctv.predict_partial_hazard(X0[cols]).to_numpy().ravel()
    r1 = ctv.predict_partial_hazard(X1[cols]).to_numpy().ravel()

    # Baseline cumulative hazard as a step function
    bch = ctv.baseline_cumulative_hazard_
    times, H = bch.index.to_numpy(float), bch.iloc[:, 0].to_numpy(float)
    def H0(t):
        pos = np.searchsorted(times, t, side='right') - 1
        return np.where(pos >= 0, H[np.clip(pos, 0, None)], 0.0)

    lt = np.maximum(LT.to_numpy(float), MIN_LEN)
    s = np.clip(LT.to_numpy(float) - SPLIT_OFFSET, 0, None)
    H_s = H0(s) * r0
    H_lt = H_s + (H0(lt) - H0(s)) * r1
    S_s, S_lt = np.exp(-H_s), np.exp(-H_lt)

    p_late7 = np.clip(S_s - S_lt, 0, 1)
    p_cancel = np.clip(1 - S_lt, 0, 1)
    out = pd.DataFrame({
        "LT_days": LT,
        "S(LT-7)": S_s,
        "S(LT)": S_lt,
        "P(Late_7)": p_late7,
        "P(Cancel_before_appt)": p_cancel,
        "P(Late_7 | Cancel_before_appt)": np.clip(p_late7 / (p_cancel + 1e-12), 0, 1),
    }, index=df_sc.index)
    return out[out["LT_days"].notna()].sort_values("LT_days")


# %% [final_week_first_fit]
# Train M4b on the same training appointments as M4
cox_fw = train_cox_final_week(preprocessed_df, features_list, X_train.index, penalizer=2.0)
print(f"M4b: {cox_fw['n_appointments']:,} appointments, {cox_fw['n_events']:,} events, "
      f"{cox_fw['n_intervals']:,} intervals")

summ = cox_fw['model'].summary
print("\nFinal-week effects (hazard ratios):")
display(summ.loc[['final_week'] + cox_fw['interaction_columns'], ['exp(coef)', 'p']].round(3))

# Calibration by LT bin, same table as for M4
late7_probs_valid_fw = predict_late7_probs_final_week(cox_fw, preprocessed_df, features_list, X_valid.index)
calib_fw = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid_fw,
                                      idx=X_valid.index)
display(calib_fw)

# Late_7 AUROC on the Stage 2 population (true cancellations, LT > 7)
va = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(X_valid.index)]
mask = (va['Cancelled'].eq(1) & va['TFC_days'].ge(0) & va['TTC_days'].gt(0)
        & va['DaysFromOrderDateToScheduledDate'].gt(7))
y_l7 = (va.loc[mask, 'TFC_days'] <= 7).astype(int)
col = 'P(Late_7 | Cancel_before_appt)'
print(f"\nStage 2 population: {len(y_l7):,} cancellations, Late_7 rate = {y_l7.mean():.3f}")
for name, probs in [('M4  (Cox)', late7_probs_valid), ('M4b (Cox + final week)', late7_probs_valid_fw)]:
    print(f"{name:<24} Late_7 AUROC = {roc_auc_score(y_l7, probs.reindex(y_l7.index)[col]):.3f}")


# %% [penalty_selection]
from sklearn.model_selection import train_test_split

LT_COL = 'DaysFromOrderDateToScheduledDate'
lt_all = pd.to_numeric(preprocessed_df[LT_COL], errors='coerce')

# Survival models: exclude LT = 0 (no cancellation window by construction)
surv_train_idx = X_train.index[lt_all.reindex(X_train.index).to_numpy() >= 1]
surv_valid_idx = X_valid.index[lt_all.reindex(X_valid.index).to_numpy() >= 1]

# Internal tuning split of the training set
tune_tr, tune_va = train_test_split(
    surv_train_idx, test_size=0.2, random_state=42,
    stratify=preprocessed_df.loc[surv_train_idx, 'Cancelled'])

def late7_eval(probs, idx):
    """Late_7 AUROC and calibration gap on true cancellations with LT > 7."""
    v = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(idx)]
    m = (v['Cancelled'].eq(1) & v['TFC_days'].ge(0) & v['TTC_days'].gt(0) & v[LT_COL].gt(7))
    y = (v.loc[m, 'TFC_days'] <= 7).astype(int)
    p = probs.reindex(y.index)['P(Late_7 | Cancel_before_appt)']
    return roc_auc_score(y, p), p.mean() - y.mean()

print(f"{'penalizer':>10} {'HR final_week':>14} {'AUROC':>7} {'Calib gap':>10}")
for pen in [0.0001, 0.001, 0.01, 0.1]:
    b = train_cox_final_week(preprocessed_df, features_list, tune_tr, penalizer=pen)
    pr = predict_late7_probs_final_week(b, preprocessed_df, features_list, tune_va)
    auc, gap = late7_eval(pr, tune_va)
    hr = b['model'].summary.loc['final_week', 'exp(coef)']
    print(f"{pen:>10} {hr:>14.2f} {auc:>7.3f} {gap:>+10.3f}")


# %% [m4_and_m4b]
BEST_PEN = 0.001   #  the value selected above

# M4: standard Cox with the tuned penalty
cox_bundle = train_cox_ttc_survival_robust(
    df_all=preprocessed_df, feature_list=features_list,
    train_idx=surv_train_idx, valid_idx=surv_valid_idx,
    penalizer=BEST_PEN, min_prevalence=10)
late7_probs_valid = predict_late7_probs_from_cox(
    cox_bundle, preprocessed_df, features_list, surv_valid_idx)

# M4b: Cox with the final-week time-varying covariate
cox_fw = train_cox_final_week(preprocessed_df, features_list, surv_train_idx, penalizer=BEST_PEN)
late7_probs_valid_fw = predict_late7_probs_final_week(
    cox_fw, preprocessed_df, features_list, surv_valid_idx)

print(f"M4 C-index (valid): {cox_bundle['cindex_valid']:.3f}")
for name, probs in [('M4  (Cox)', late7_probs_valid), ('M4b (Cox + final week)', late7_probs_valid_fw)]:
    auc, gap = late7_eval(probs, surv_valid_idx)
    print(f"{name:<24} Late_7 AUROC = {auc:.3f} | calibration gap = {gap:+.3f}")
display(cox_fw['model'].summary.loc[['final_week'] + cox_fw['interaction_columns'], ['exp(coef)', 'p']].round(2))


# %% [calibration_by_lt]
for name, probs in [('M4', late7_probs_valid), ('M4b', late7_probs_valid_fw)]:
    print(f"--- {name}")
    display(summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=probs, idx=surv_valid_idx))


# %% [figure_cox_calibration]
import matplotlib.pyplot as plt

cal_m4 = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid, idx=surv_valid_idx)
cal_m4b = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid_fw, idx=surv_valid_idx)

labels = cal_m4['LT_bin'].astype(str).tolist()
x = np.arange(len(labels))
w = 0.27

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(x - w, cal_m4b['Obs_rate_Late7'], w, label='Observed', color='#4d4d4d')
ax.bar(x, cal_m4['Mean_P(Late7 | Cancel)'], w, label='M4: Cox PH', color='#9ecae1')
ax.bar(x + w, cal_m4b['Mean_P(Late7 | Cancel)'], w, label='M4b: Cox PH with final-week covariate', color='#2171b5')

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_xlabel('Lead time at booking (days)')
ax.set_ylabel('P(Late 7 | cancellation)')
ax.set_ylim(0, 1.05)
ax.grid(False)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig('Fig_Cox_Calibration_by_LT.png', dpi=300, bbox_inches='tight')
plt.savefig('Fig_Cox_Calibration_by_LT.pdf', bbox_inches='tight')
plt.show()


# %% [two_stage_setup]
# ============================================================
# M1 = Two-stage: Stage1(Cancel) + Stage2 Binary (Late_7 vs Not)
# M2 = Two-stage: Stage1(Cancel) + Stage2 Multiclass (Early/Late/Intermediate)
# M3 = Two-stage: Stage1(Cancel) + Stage2 Regression (TFC continuous, Kundu-style)
# M4 = Cox PH survival model (fitted above)
# ============================================================

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata, pointbiserialr
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score, recall_score,
    precision_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)
from xgboost import XGBClassifier, XGBRegressor
import shap

# ============================================================
# 0. Setup
# ============================================================
df_all = preprocessed_df_ttc.copy()
for c in ["TFC_days", "TTC_days", "DaysFromOrderDateToScheduledDate", "Cancelled"]:
    df_all[c] = pd.to_numeric(df_all[c], errors="coerce")

train_idx = X_train.index
valid_idx = X_valid.index

print(f"df_all shape: {df_all.shape}")

# ============================================================
# 1. Stage 1: the shared occurrence model
# ============================================================
y_tr_cancel = df_all.loc[train_idx, "Cancelled"].eq(1).astype(int)
y_va_cancel = df_all.loc[valid_idx, "Cancelled"].eq(1).astype(int)

print(f"Train: {len(y_tr_cancel):,} | Cancel rate: {y_tr_cancel.mean():.3f}")
print(f"Valid: {len(y_va_cancel):,} | Cancel rate: {y_va_cancel.mean():.3f}")

stage1_clf = winner_model          # calibrated XGBoost, refit on the full training set
thr_stage1 = winner_threshold      # chosen on out-of-fold training predictions

p1_train = stage1_clf.predict_proba(X_train)[:, 1]
p1_valid = stage1_clf.predict_proba(X_valid)[:, 1]
auc_stage1 = roc_auc_score(y_va_cancel, p1_valid)
print(f"\nStage 1 AUC: {auc_stage1:.3f} | Threshold: {thr_stage1:.3f}")


# %% [stage1_shap]
# ============================================================
# 3. Stage 1 SHAP feature importance
# ============================================================

explainer = shap.TreeExplainer(best_xgb)     # the uncalibrated model; calibration is monotonic
shap_values = explainer.shap_values(X_valid)

mean_shap = pd.DataFrame({
    "Feature":   X_valid.columns,
    "Mean_SHAP": np.abs(shap_values).mean(axis=0)
}).sort_values("Mean_SHAP", ascending=False).reset_index(drop=True)

print("\nTop 15 features by mean |SHAP|:")
display(mean_shap.head(15))

shap.summary_plot(shap_values, X_valid, max_display=15,
                  plot_type="bar", show=True)


# %% [stage2_population]
# ============================================================
# 4. Prepare cancelled-only subsets (LT > 7) for Stage 2
# ============================================================

def make_cancel_subset(df, idx):
    mask = (
        df.index.isin(idx) &
        df["Cancelled"].eq(1) &
        df["DaysFromOrderDateToScheduledDate"].gt(7) &
        df["TTC_days"].gt(0) &
        df["TTC_days"].le(365) &
        df["TFC_days"].ge(0)
    )
    return df[mask].copy()

df_tr_cancel = make_cancel_subset(df_all, train_idx)
df_va_cancel = make_cancel_subset(df_all, valid_idx)

X_tr2 = X_train.loc[X_train.index.isin(df_tr_cancel.index)].copy()
X_va2 = X_valid.loc[X_valid.index.isin(df_va_cancel.index)].copy()
df_tr_cancel = df_tr_cancel.loc[df_tr_cancel.index.isin(X_tr2.index)]
df_va_cancel = df_va_cancel.loc[df_va_cancel.index.isin(X_va2.index)]
X_tr2 = X_tr2.loc[df_tr_cancel.index]
X_va2 = X_va2.loc[df_va_cancel.index]

print(f"Train cancelled (LT>7): {len(df_tr_cancel):,} | "
      f"Late_7 rate: {(df_tr_cancel['TFC_days'] <= 7).mean():.3f}")
print(f"Valid cancelled (LT>7): {len(df_va_cancel):,} | "
      f"Late_7 rate: {(df_va_cancel['TFC_days'] <= 7).mean():.3f}")

# Observed Late_7 on the full validation set, true cancellations only
y_va_all_late7 = (
    df_all.loc[X_valid.index, "Cancelled"].eq(1) &
    df_all.loc[X_valid.index, "TFC_days"].ge(0) &
    df_all.loc[X_valid.index, "TFC_days"].le(7)
).astype(int)


# %% [stage2_functions]
# ============================================================
# 5. Helper functions
# ============================================================

def roc_threshold(y_true, y_proba):
    fpr, tpr, thr = roc_curve(y_true, y_proba)
    d = np.sqrt(fpr**2 + (1 - tpr)**2)
    return float(thr[np.argmin(d)])

def delong_roc_variance(ground_truth, predictions):
    ground_truth = np.asarray(ground_truth)
    predictions  = np.asarray(predictions)
    pos_scores   = predictions[ground_truth == 1]
    neg_scores   = predictions[ground_truth == 0]
    n1, n0       = len(pos_scores), len(neg_scores)

    V10 = np.array([np.mean(neg_scores < p) + 0.5*np.mean(neg_scores == p)
                    for p in pos_scores])
    V01 = np.array([np.mean(pos_scores > q) + 0.5*np.mean(pos_scores == q)
                    for q in neg_scores])

    auc = np.mean(V10)
    var = np.var(V10, ddof=1)/n1 + np.var(V01, ddof=1)/n0
    return auc, var, V10, V01, n1, n0

def delong_test(y_true, p_a, p_b, label_a="A", label_b="B"):
    y_true = np.asarray(y_true)
    p_a    = np.asarray(p_a)
    p_b    = np.asarray(p_b)

    auc_a, var_a, V10_a, V01_a, n1, n0 = delong_roc_variance(y_true, p_a)
    auc_b, var_b, V10_b, V01_b, _,  _  = delong_roc_variance(y_true, p_b)

    cov = (np.cov(V10_a, V10_b, ddof=1)[0,1]/n1 +
           np.cov(V01_a, V01_b, ddof=1)[0,1]/n0)
    var_diff = var_a + var_b - 2*cov

    if var_diff <= 0:
        z, pval = np.nan, np.nan
    else:
        z    = (auc_a - auc_b) / np.sqrt(var_diff)
        pval = 2*(1 - stats.norm.cdf(abs(z)))

    sig = ("***" if pval < 0.001 else "**" if pval < 0.01
           else "*" if pval < 0.05 else "ns") if not np.isnan(pval) else "nan"

    print(f"DeLong {label_a} vs {label_b}: "
          f"AUC={auc_a:.4f} vs {auc_b:.4f} | "
          f"Delta={auc_a-auc_b:+.4f} | Z={z:.3f} | p={pval:.3e} | {sig}")

    return {"Model_A": label_a, "Model_B": label_b,
            "AUC_A": round(auc_a,4), "AUC_B": round(auc_b,4),
            "Delta": round(auc_a-auc_b,4), "Z": round(z,4),
            "p_value": pval, "Significance": sig}


# %% [stage2_sizes]
print(f"X_tr2: {len(X_tr2):,} | X_va2: {len(X_va2):,}")
print(f"df_tr_cancel: {len(df_tr_cancel):,} | df_va_cancel: {len(df_va_cancel):,}")
print(f"Late_7 rate (train): {(df_tr_cancel['TFC_days'] <= 7).mean():.3f} | "
      f"(valid): {(df_va_cancel['TFC_days'] <= 7).mean():.3f}")
print(f"y_va_all_late7: {y_va_all_late7.sum():,} of {len(y_va_all_late7):,}")


# %% [stage2_parameters]
# Stage 2 hyperparameters, selected by 5-fold CV on the training set
# (AUROC was flat across the grid, 0.638 to 0.643)
STAGE2_PARAMS = dict(
    tree_method="hist", max_depth=3, n_estimators=200, learning_rate=0.05,
    subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=4
)


# %% [m1]
# ============================================================
# 6. M1: Two-Stage Binary (Late_7 vs Not)
# ============================================================

y_tr_bin = (df_tr_cancel["TFC_days"] <= 7).astype(int).values
y_va_bin = (df_va_cancel["TFC_days"] <= 7).astype(int).values

pos_rate = float(np.mean(y_tr_bin))
spw      = (1 - pos_rate) / pos_rate if pos_rate > 0 else 1.0

m1_stage2 = XGBClassifier(objective="binary:logistic", eval_metric="auc",
                          min_child_weight=1, reg_lambda=1.5,
                          scale_pos_weight=spw, **STAGE2_PARAMS)

m1_stage2.fit(X_tr2, y_tr_bin)

# Threshold from the training set, never tuned on validation
p2_bin_tr = m1_stage2.predict_proba(X_tr2)[:, 1]
thr_m1 = roc_threshold(y_tr_bin, p2_bin_tr)          # threshold from the training set

p2_bin_va = m1_stage2.predict_proba(X_va2)[:, 1]
yhat_m1 = (p2_bin_va >= thr_m1).astype(int)

p2_bin_all = m1_stage2.predict_proba(X_valid)[:, 1]
p_joint_m1 = p1_valid * p2_bin_all


p2_bin_va = m1_stage2.predict_proba(X_va2)[:, 1]
yhat_m1 = (p2_bin_va >= thr_m1).astype(int)


p2_bin_all = m1_stage2.predict_proba(X_valid)[:, 1]
p_joint_m1 = p1_valid * p2_bin_all

print("\n" + "="*50)
print("M1: Two-Stage Binary")
print("="*50)
print(f"Stage2 AUC:  {roc_auc_score(y_va_bin, p2_bin_va):.3f}")
print(f"Stage2 F1:   {f1_score(y_va_bin, yhat_m1):.3f}")
print(f"Stage2 Rec:  {recall_score(y_va_bin, yhat_m1):.3f}")
print(f"Stage2 Prec: {precision_score(y_va_bin, yhat_m1):.3f}")
print(f"Joint  AUC:  {roc_auc_score(y_va_all_late7, p_joint_m1):.3f}")


# %% [cross_validation_imports]
from sklearn.model_selection import StratifiedKFold, cross_val_predict

skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = [(d, n) for d in [2, 3, 4] for n in [100, 200, 400]]

print(f"{'depth':>6} {'trees':>7} {'CV AUC (train)':>16}")
best_cfg, best_auc = None, -1
for d, n in grid:
    clf = XGBClassifier(objective="binary:logistic", eval_metric="auc", tree_method="hist",
                        max_depth=d, n_estimators=n, learning_rate=0.05,
                        subsample=0.9, colsample_bytree=0.9,
                        scale_pos_weight=spw, random_state=42, n_jobs=4)
    p = cross_val_predict(clf, X_tr2, y_tr_bin, cv=skf5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y_tr_bin, p)
    print(f"{d:>6} {n:>7} {auc:>16.3f}")
    if auc > best_auc:
        best_cfg, best_auc = (d, n), auc

print(f"\nSelected: max_depth={best_cfg[0]}, n_estimators={best_cfg[1]} (CV AUC = {best_auc:.3f})")


# %% [m2]
# ============================================================
# 7. M2: Two-Stage Multiclass (Early / Late_7 / Intermediate)
# ============================================================

def assign_3class(tfc, ttc):
    if tfc <= 7:   return 1   # Late_7 (priority)
    elif ttc <= 21: return 0  # Early_21
    else:           return 2  # Intermediate

y_tr_mc = np.array([assign_3class(t, tc)
                    for t, tc in zip(df_tr_cancel["TFC_days"],
                                     df_tr_cancel["TTC_days"])])
y_va_mc = np.array([assign_3class(t, tc)
                    for t, tc in zip(df_va_cancel["TFC_days"],
                                     df_va_cancel["TTC_days"])])

m2_stage2 = XGBClassifier(objective="multi:softprob", num_class=3,
                          eval_metric="mlogloss", **STAGE2_PARAMS)

m2_stage2.fit(X_tr2, y_tr_mc)

p_mc_va    = m2_stage2.predict_proba(X_va2)
yhat_m2    = np.argmax(p_mc_va, axis=1)
p_late7_m2 = p_mc_va[:, 1]
y_va_late7 = (y_va_mc == 1).astype(int)


p_mc_all   = m2_stage2.predict_proba(X_valid)[:, 1]
p_joint_m2 = p1_valid * p_mc_all

print("\n" + "="*50)
print("M2: Two-Stage Multiclass")
print("="*50)
print(f"Stage2 AUC (Late_7):  {roc_auc_score(y_va_late7, p_late7_m2):.3f}")
print(f"Stage2 Macro AUC:     {roc_auc_score(pd.get_dummies(y_va_mc).values, p_mc_va, multi_class='ovr'):.3f}")
print(f"Stage2 F1  (Late_7):  {f1_score(y_va_mc, yhat_m2, labels=[1], average='macro'):.3f}")
print(f"Stage2 Rec (Late_7):  {recall_score(y_va_mc, yhat_m2, labels=[1], average='macro'):.3f}")
print(f"Stage2 Prec(Late_7):  {precision_score(y_va_mc, yhat_m2, labels=[1], average='macro'):.3f}")
print(f"Joint  AUC:           {roc_auc_score(y_va_all_late7, p_joint_m2):.3f}")
print("\nDetailed classification report:")
print(classification_report(y_va_mc, yhat_m2,
      target_names=["Early_21", "Late_7", "Intermediate"]))


# %% [m3]
# ============================================================
# 8. M3: Two-Stage Regression (Kundu-style)
# ============================================================

y_tr_reg = df_tr_cancel["TFC_days"].values
y_va_reg = df_va_cancel["TFC_days"].values

m3_stage2 = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **STAGE2_PARAMS)

m3_stage2.fit(X_tr2, y_tr_reg)

yhat_m3_tfc    = m3_stage2.predict(X_va2)
y_va_late7_reg = (y_va_reg <= 7).astype(int)

# Late_7 prediction directly from the predicted TFC, no threshold tuned on validation
yhat_m3_opt = (yhat_m3_tfc <= 7).astype(int)

# Rank proxy, used only for AUC and DeLong (monotonic in the predicted TFC)
p_m3_proxy = 1 - (rankdata(yhat_m3_tfc) / len(yhat_m3_tfc))


mae_m3  = mean_absolute_error(y_va_reg, yhat_m3_tfc)
rmse_m3 = mean_squared_error(y_va_reg, yhat_m3_tfc, squared=False)
r2_m3   = r2_score(y_va_reg, yhat_m3_tfc)

from sklearn.isotonic import IsotonicRegression

# Map the predicted TFC to a Late_7 probability, fitted on out-of-fold predictions
# of the training cancellations, so the mapping is not fitted on in-sample predictions
from sklearn.model_selection import KFold, cross_val_predict
kf_m3 = KFold(n_splits=5, shuffle=True, random_state=42)
tfc_hat_tr = cross_val_predict(
    XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **STAGE2_PARAMS),
    X_tr2, y_tr_reg, cv=kf_m3)
tfc_to_p = IsotonicRegression(out_of_bounds="clip", increasing=False)
tfc_to_p.fit(tfc_hat_tr, y_tr_bin)

# Joint score over all validation appointments
tfc_hat_all = m3_stage2.predict(X_valid)
p_m3_all = tfc_to_p.predict(tfc_hat_all)
p_m3_joint = p1_valid * p_m3_all

print(f"Mapped Late_7 probability: mean = {p_m3_all.mean():.3f}, "
      f"unique values = {len(np.unique(p_m3_all))}")


print("\n" + "="*50)
print("M3: Two-Stage Regression (Kundu-style)")
print("="*50)
print(f"RMSE: {rmse_m3:.1f}d | MAE: {mae_m3:.1f}d | R2: {r2_m3:.3f}")
print(f"Stage2 AUC (proxy): {roc_auc_score(y_va_late7_reg, p_m3_proxy):.3f}")
print(f"Stage2 F1:          {f1_score(y_va_late7_reg, yhat_m3_opt):.3f}")
print(f"Stage2 Rec:         {recall_score(y_va_late7_reg, yhat_m3_opt):.3f}")
print(f"Stage2 Prec:        {precision_score(y_va_late7_reg, yhat_m3_opt):.3f}")
print(f"Joint  AUC:         {roc_auc_score(y_va_all_late7, p_m3_joint):.3f}")


# %% [joint_score_check]
# Sanity check: a joint score must not be informative about the outcome
# through its coverage. Compare the share of zero scores among cancelled and non-cancelled.
is_cancel_va = df_all.loc[X_valid.index, "Cancelled"].eq(1).values
for name, p in [("M1", p_joint_m1), ("M2", p_joint_m2), ("M3", p_m3_joint)]:
    z_c = (p[is_cancel_va] == 0).mean()
    z_n = (p[~is_cancel_va] == 0).mean()
    print(f"{name}: zero scores among cancelled = {z_c:.3f} | among non-cancelled = {z_n:.3f}")


# %% [joint_score_coverage]
# All joint scores must cover the entire validation set with real values
for name, p in [("M1", p_joint_m1), ("M2", p_joint_m2), ("M3", p_m3_joint)]:
    p = np.asarray(p)
    print(f"{name}: n={len(p):,} | zeros={np.mean(p == 0):.3f} | "
          f"unique={len(np.unique(p)):,} | mean={p.mean():.3f}")


# %% [structural_late7]
# ============================================================
# 8b. Structural Late_7 for short lead times
#
# Stage 2 models are fitted on cancellations with LT > 7 days, where the timing is
# uncertain. For LT <= 7 the whole lead time lies within the final week, so every
# cancellation is Late_7 by definition and P(Late_7 | Cancel) = 1. Applying the fitted
# models there is an extrapolation: their mean output for LT <= 7 was about 0.51.
# The joint scores of M1 to M3 therefore use the structural value for these
# appointments. M4 and M4b obtain it from the survival function by construction.
# The same rule is applied in the simulation (STEP 4 and STEP 8).
# ============================================================
STRUCTURAL_LT_DAYS = 7
LT_DAYS_COL = "DaysFromOrderDateToScheduledDate"


def structural_late7(p_late7, lt_days):
    """P(Late_7 | Cancel), set to 1 where the lead time lies within the final week."""
    return np.where(np.asarray(lt_days, dtype=float) <= STRUCTURAL_LT_DAYS, 1.0,
                    np.asarray(p_late7, dtype=float))


lt_valid_days = df_all.loc[X_valid.index, LT_DAYS_COL].values
before = {"M1": roc_auc_score(y_va_all_late7, p_joint_m1),
          "M2": roc_auc_score(y_va_all_late7, p_joint_m2),
          "M3": roc_auc_score(y_va_all_late7, p_m3_joint)}

p2_bin_all = structural_late7(p2_bin_all, lt_valid_days)
p_mc_all = structural_late7(p_mc_all, lt_valid_days)
p_m3_all = structural_late7(p_m3_all, lt_valid_days)
p_joint_m1 = p1_valid * p2_bin_all
p_joint_m2 = p1_valid * p_mc_all
p_m3_joint = p1_valid * p_m3_all

print("JOINT SCORE WITH THE STRUCTURAL VALUE FOR LT <= 7")
print("=" * 70)
for k, p in [("M1", p_joint_m1), ("M2", p_joint_m2), ("M3", p_m3_joint)]:
    print(f"  {k}: joint AUC {before[k]:.3f} -> {roc_auc_score(y_va_all_late7, p):.3f}")


# %% [survival_joint_scores]
# ============================================================
# 9. M4: Cox PH, and M4b: Cox PH with a final-week covariate
# ============================================================
COL = "P(Late_7 | Cancel_before_appt)"
common_idx = X_va2.index.intersection(late7_probs_valid.index)

y_true_m4 = (df_va_cancel.loc[common_idx, "TFC_days"] <= 7).astype(int).values
p_m4 = late7_probs_valid.loc[common_idx, COL].values
p_m4b = late7_probs_valid_fw.loc[common_idx, COL].values

thr_m4 = roc_threshold(y_true_m4, p_m4)
thr_m4b = roc_threshold(y_true_m4, p_m4b)
yhat_m4_opt = (p_m4 >= thr_m4).astype(int)
yhat_m4b_opt = (p_m4b >= thr_m4b).astype(int)

# Joint scores; appointments with LT = 0 are excluded from the survival models
p_m4_joint = p1_valid * late7_probs_valid[COL].reindex(X_valid.index, fill_value=0).values
p_m4b_joint = p1_valid * late7_probs_valid_fw[COL].reindex(X_valid.index, fill_value=0).values

for name, p, yhat in [("M4: Cox PH", p_m4, yhat_m4_opt),
                      ("M4b: Cox PH + final week", p_m4b, yhat_m4b_opt)]:
    print(f"\n{name}: AUC={roc_auc_score(y_true_m4, p):.3f} | "
          f"F1={f1_score(y_true_m4, yhat):.3f} | Recall={recall_score(y_true_m4, yhat):.3f} | "
          f"Precision={precision_score(y_true_m4, yhat):.3f}")
print(f"\nC-index (M4): {cox_bundle['cindex_valid']:.3f} | n = {len(common_idx):,} of {len(X_va2):,}")

for name, p in [("M4", p_m4_joint), ("M4b", p_m4b_joint)]:
    p = np.asarray(p)
    print(f"{name} joint: zeros={np.mean(p == 0):.3f} | mean={p.mean():.3f} | "
          f"AUC={roc_auc_score(y_va_all_late7, p):.3f}")


# %% [m4_step_function]
# ============================================================
# M4 late-cancellation probabilities from the step-function baseline
#
# The baseline hazard is evaluated as a step function at LT - 7.5 and at LT, exactly as
# in M4b. With whole days, the boundary LT - 7.5 places a cancellation with TFC = 7 in
# the final week, as the outcome does, and S(0) = 1 for appointments with LT <= 7.
# The probabilities before and after this change are compared.
# ============================================================

COL = "P(Late_7 | Cancel_before_appt)"
LT_COL = "DaysFromOrderDateToScheduledDate"

# ---------- A. Time resolution ----------
v = preprocessed_df_ttc.loc[preprocessed_df_ttc["Cancelled"].eq(1)]
for c in ["TTC_days", "TFC_days"]:
    x = pd.to_numeric(v[c], errors="coerce").dropna()
    print(f"{c}: share of non-integer values = {(x % 1 != 0).mean():.4f}")
lt = pd.to_numeric(preprocessed_df[LT_COL], errors="coerce").dropna()
print(f"{LT_COL}: share of non-integer values = {(lt % 1 != 0).mean():.4f}")
print(f"Cancellations with TFC exactly 7 days: {(pd.to_numeric(v['TFC_days'], errors='coerce') == 7).mean():.1%} of cancellations\n")

# ---------- B + C. Diagnose the current M4 probabilities ----------
cur = late7_probs_valid.copy()
short = cur[(cur["LT_days"] >= 1) & (cur["LT_days"] <= 7)]
print("Current M4, appointments with LT 1-7 days (P(Late_7 | Cancel) should be exactly 1):")
print(f"  mean S(LT-7) = {short['S(LT-7)'].mean():.4f} (should be 1) | "
      f"share with P = 0: {(short[COL] == 0).mean():.1%} | share with P = 1: {(short[COL].round(6) == 1).mean():.1%}\n")

# ---------- D. Recompute M4 the same way as M4b ----------
SPLIT_OFFSET_M4 = 7.5   # same boundary as M4b and as the outcome TFC <= 7 on whole days

def predict_late7_probs_cox_step(bundle, df_all, feature_list, idx,
                                 offset=SPLIT_OFFSET_M4, lt_col=LT_COL):
    """
    M4 survival probabilities from the Breslow baseline as a step function,
    S(t) = exp(-H0(t) * exp(beta'x)), evaluated at LT - offset and at LT.
    Returns the same columns as predict_late7_probs_from_cox.
    """
    cph = bundle["model"]
    feats = safe_feature_list_for_survival(feature_list)
    df_sc = df_all.loc[df_all.index.intersection(idx)].copy()
    X = make_design(df_sc, feats).reindex(columns=bundle["feature_columns"], fill_value=0)
    LT = pd.to_numeric(df_sc[lt_col], errors="coerce")
    r = cph.predict_partial_hazard(X).to_numpy().ravel()
    bch = cph.baseline_cumulative_hazard_
    times, H = bch.index.to_numpy(float), bch.iloc[:, 0].to_numpy(float)
    def H0(t):
        pos = np.searchsorted(times, t, side="right") - 1
        return np.where(pos >= 0, H[np.clip(pos, 0, None)], 0.0)
    lt_ = np.maximum(LT.to_numpy(float), MIN_LEN)
    s = np.clip(LT.to_numpy(float) - offset, 0, None)
    S_s, S_lt = np.exp(-H0(s) * r), np.exp(-H0(lt_) * r)
    p_late7 = np.clip(S_s - S_lt, 0, 1)
    p_cancel = np.clip(1 - S_lt, 0, 1)
    out = pd.DataFrame({
        "LT_days": LT, "S(LT-7)": S_s, "S(LT)": S_lt,
        "P(Late_7)": p_late7, "P(Cancel_before_appt)": p_cancel,
        COL: np.clip(p_late7 / (p_cancel + 1e-12), 0, 1),
    }, index=df_sc.index)
    return out[out["LT_days"].notna()].sort_values("LT_days")

late7_probs_valid_m4fix = predict_late7_probs_cox_step(cox_bundle, preprocessed_df, features_list, surv_valid_idx)

# Sanity check: the step-function M4 with offset 7 reproduces the interpolated values away from t = 0
chk = predict_late7_probs_cox_step(cox_bundle, preprocessed_df, features_list, surv_valid_idx, offset=7.0)
far = cur.index[cur["LT_days"] > 14]
print(f"Check, offset 7 vs interpolated M4 for LT > 14: max |diff| = "
      f"{(chk.loc[far, COL] - cur.loc[far, COL]).abs().max():.4f} (small = same model, only the evaluation differs)\n")

# Calibration by LT bin
cal_old = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid, idx=surv_valid_idx)
cal_new = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid_m4fix, idx=surv_valid_idx)
cal_m4b = summarize_late7_by_lt_bins(df_all=preprocessed_df_ttc, probs_df=late7_probs_valid_fw, idx=surv_valid_idx)
calib = pd.DataFrame({
    "LT bin": cal_old["LT_bin"].astype(str),
    "N cancel": cal_old["N_cancel_before"],
    "Observed": cal_old["Obs_rate_Late7"],
    "M4 current": cal_old["Mean_P(Late7 | Cancel)"],
    "M4 fixed": cal_new["Mean_P(Late7 | Cancel)"],
    "M4b": cal_m4b["Mean_P(Late7 | Cancel)"],
})
print("Mean P(Late_7 | Cancel) against the observed share, validation set:")
display(calib)

# Late_7 AUROC on the Stage 2 population, and joint AUC on all validation appointments
def stage2_auc(probs):
    va = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(surv_valid_idx)]
    m = va["Cancelled"].eq(1) & va["TFC_days"].ge(0) & va["TTC_days"].gt(0) & va[LT_COL].gt(7)
    y = (va.loc[m, "TFC_days"] <= 7).astype(int)
    return roc_auc_score(y, probs.reindex(y.index)[COL]), probs.reindex(y.index)[COL].mean() - y.mean()

rows = []
for name, probs in [("M4 current", late7_probs_valid), ("M4 fixed", late7_probs_valid_m4fix), ("M4b", late7_probs_valid_fw)]:
    auc2, gap = stage2_auc(probs)
    joint = p1_valid * probs[COL].reindex(X_valid.index, fill_value=0).values
    rows.append({"Model": name, "Late_7 AUROC (Stage 2)": round(auc2, 3),
                 "Mean calibration gap (Stage 2)": round(gap, 3),
                 "Joint AUC (all appointments)": round(roc_auc_score(y_va_all_late7, joint), 3),
                 "Joint zeros, LT > 0": int(((joint == 0) & (df_all.loc[X_valid.index, LT_COL].to_numpy() > 0)).sum())})
display(pd.DataFrame(rows))


# %% [initial_thresholds]
# ============================================================
# Joint scores of the models, with initial thresholds
# The next cell replaces the thresholds with thresholds from the training set.
# ============================================================
joint_scores = {
    "M1": p_joint_m1,
    "M2": p_joint_m2,
    "M3": p_m3_joint,
    "M4": p_m4_joint,
    "M4b": p_m4b_joint,
}
joint_thr = {k: roc_threshold(y_va_all_late7, v) for k, v in joint_scores.items()}
joint_pred = {k: (np.asarray(v) >= joint_thr[k]).astype(int) for k, v in joint_scores.items()}


# %% [thresholds_from_training]
# ============================================================
# Decision thresholds selected on the training set only
#
#   M1          out-of-fold Stage 2 predictions on the training cancellations
#   M4, M4b     training predictions of the survival models. A Cox model has few
#               parameters, so its training predictions are close to out-of-sample
#   Joint       out-of-fold Stage 1 probability times an out-of-fold Stage 2
#               probability on the training set
# M2 (argmax) and M3 (predicted TFC <= 7) use no tuned threshold.
# AUROC, joint AUC, C-index and DeLong tests do not depend on a threshold.
# ============================================================
from sklearn.base import clone

skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Out-of-fold Stage 2 predictions on the training cancellations ─────────
def stage2_oof(model, y, method="predict_proba", col=1):
    """Out-of-fold Stage 2 output for the training cancellations (X_tr2)."""
    if method == "predict":
        return cross_val_predict(clone(model), X_tr2, y, cv=5, method="predict")
    return cross_val_predict(clone(model), X_tr2, y, cv=skf5, method=method)[:, col]


def stage2_on_train(full_pred, oof_on_tr2):
    """Stage 2 output for every training appointment: out-of-fold for the training
    cancellations the model was fitted on, ordinary prediction for all others."""
    s = pd.Series(np.asarray(full_pred, dtype=float), index=X_train.index)
    s.loc[X_tr2.index] = oof_on_tr2
    return s.values


p2_oof_m1 = stage2_oof(m1_stage2, y_tr_bin)
p2_oof_m2 = stage2_oof(m2_stage2, y_tr_mc, col=1)        # column 1 is Late_7
tfc_oof_m3 = stage2_oof(m3_stage2, y_tr_reg, method="predict")


# ── M1: threshold on out-of-fold predictions ───────────────────────────────
thr_m1 = roc_threshold(y_tr_bin, p2_oof_m1)
yhat_m1 = (p2_bin_va >= thr_m1).astype(int)


# ── M4 and M4b: thresholds on training predictions ─────────────────────────
late7_probs_train = predict_late7_probs_from_cox(
    cox_bundle, preprocessed_df, features_list, surv_train_idx)
late7_probs_train_fw = predict_late7_probs_final_week(
    cox_fw, preprocessed_df, features_list, surv_train_idx)

common_tr = X_tr2.index.intersection(late7_probs_train.index)
y_true_m4_tr = (df_tr_cancel.loc[common_tr, "TFC_days"] <= 7).astype(int).values
thr_m4 = roc_threshold(y_true_m4_tr, late7_probs_train.loc[common_tr, COL].values)
thr_m4b = roc_threshold(y_true_m4_tr, late7_probs_train_fw.loc[common_tr, COL].values)
yhat_m4_opt = (p_m4 >= thr_m4).astype(int)
yhat_m4b_opt = (p_m4b >= thr_m4b).astype(int)


# ── Joint scores: thresholds on out-of-fold training scores ────────────────
# Stage 1 out-of-fold probabilities on the training set
assert len(p_oof_cal) == len(X_train), "p_oof_cal must cover the training set in order"
p1_oof = np.asarray(p_oof_cal, dtype=float)

y_tr_all_late7 = (
    df_all.loc[X_train.index, "Cancelled"].eq(1) &
    df_all.loc[X_train.index, "TFC_days"].ge(0) &
    df_all.loc[X_train.index, "TFC_days"].le(7)
).astype(int)

# Structural value for LT <= 7, as in the validation joint scores
lt_train_days = df_all.loc[X_train.index, LT_DAYS_COL].values
joint_train = {
    "M1": p1_oof * structural_late7(
        stage2_on_train(m1_stage2.predict_proba(X_train)[:, 1], p2_oof_m1), lt_train_days),
    "M2": p1_oof * structural_late7(
        stage2_on_train(m2_stage2.predict_proba(X_train)[:, 1], p2_oof_m2), lt_train_days),
    "M3": p1_oof * structural_late7(
        stage2_on_train(tfc_to_p.predict(m3_stage2.predict(X_train)),
                        tfc_to_p.predict(tfc_oof_m3)), lt_train_days),
    "M4": p1_oof * late7_probs_train[COL].reindex(X_train.index, fill_value=0).values,
    "M4b": p1_oof * late7_probs_train_fw[COL].reindex(X_train.index, fill_value=0).values,
}
joint_thr = {k: roc_threshold(y_tr_all_late7, v) for k, v in joint_train.items()}
joint_pred = {k: (np.asarray(joint_scores[k]) >= joint_thr[k]).astype(int) for k in joint_scores}


# ── Validation metrics at these thresholds ────────────────────────────────
rows = []
for name, y, yhat in [("M1", y_va_bin, yhat_m1), ("M4", y_true_m4, yhat_m4_opt),
                      ("M4b", y_true_m4, yhat_m4b_opt)]:
    t_new = {"M1": thr_m1, "M4": thr_m4, "M4b": thr_m4b}[name]
    rows.append({"Model": name,
                 "Threshold": round(t_new, 3),
                 "F1": round(f1_score(y, yhat), 3),
                 "Recall": round(recall_score(y, yhat), 3),

                 "Precision": round(precision_score(y, yhat), 3)})
print("STAGE 2: THRESHOLDS FROM THE TRAINING SET (validation metrics)")
display(pd.DataFrame(rows).set_index("Model"))

rows = []
for k in joint_scores:
    yhat = joint_pred[k]
    rows.append({"Model": k,

                 "Threshold": round(joint_thr[k], 4),

                 "Joint F1": round(f1_score(y_va_all_late7, yhat), 3),
                 "Joint Recall": round(recall_score(y_va_all_late7, yhat), 3),
                 "Joint Precision": round(precision_score(y_va_all_late7, yhat), 3)})
print("\nJOINT SCORE: THRESHOLDS FROM THE TRAINING SET (validation metrics)")
display(pd.DataFrame(rows).set_index("Model"))
