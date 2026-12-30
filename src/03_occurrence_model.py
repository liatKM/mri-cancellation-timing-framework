"""Stage 1: probability that a booking is cancelled.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [final_features]
# Final feature set: selected by backward ablation on the modeling population,
# evaluated for both Stage 1 (occurrence) and Stage 2 (Late_7 timing).
# Cancellation_History and NS_History were removed: zero contribution in both stages.
current = ['LastNoShowDateCategory', 'LeadTimeRange', 'ScheduledShift', 'Season', 'Type_Procedure']
features_list = current


# %% [features_list]
# Merge the lists and sort alphabetically
features_list = sorted(set(['Cancelled'] + current))
features_list


# %% [selected_columns]
selected_df = select_features(model_df, features_list)


# %% [training_and_validation_sets]
# (scaler,
#  X_train, y_train,
#  X_valid, y_valid,
#  _, _,                                 # ignore SMOTE outputs
#  feature_summary, index_mapping) = prepare_training_data(
#     preprocessed_df,
#     smote=False,
#     features_keep=features_list,
#     target_col='Cancelled'
# )

(scaler,
 X_train, y_train,
 X_valid, y_valid,
 _, _,                                 # ignore SMOTE outputs
 feature_summary, index_mapping) = prepare_training_data(
    model_df,
    smote=False,
    features_keep=features_list,
    target_col='Cancelled'
)


# %% [class_weights]
def compute_class_weights_from_y(y):
    y_arr = np.asarray(y).astype(int).ravel()
    uniq, cnt = np.unique(y_arr, return_counts=True)
    total = y_arr.shape[0]
    w = {int(k): total / (len(uniq) * int(v)) for k, v in zip(uniq, cnt)}
    w.setdefault(0, 1.0); w.setdefault(1, 1.0)
    return w

def fmt_hms(sec):
    h = int(sec // 3600); m = int((sec % 3600) // 60); s = sec % 60
    return f"{h}:{m:02d}:{s:06.3f}"

def to_1d(y):
    return np.ravel(y.values if isinstance(y, (pd.Series, pd.DataFrame)) else y)

def choose_optimal_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    d = np.sqrt((fpr**2) + (1 - tpr)**2)
    idx = np.argmin(d)
    return float(thr[idx])

def evaluate_split(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    return {
        "AUC": roc_auc_score(y_true, y_prob),
        "Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "Threshold": thr
    }
def row_select(X, idx, dtype=None):
    if isinstance(X, pd.DataFrame):
        out = X.iloc[idx].values
    elif isinstance(X, pd.Series):
        out = X.iloc[idx].values
    else:
        out = np.asarray(X)[idx]
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


# %% [search_functions]
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, ParameterGrid

# --------- Coarse halving runner ---------
def run_coarse_halving(
    name,
    estimator,
    param_distributions,
    X_coarse, y_coarse,
    X_valid, y_valid,
    cv=3, factor=3,
    resource='n_samples',
    min_resources='exhaust',    # final iteration uses the full coarse subset
    n_candidates=None,
    max_resources='auto',
    aggressive_elimination=False,
    random_state=42,
    n_jobs_halving=2
):
    print(f"\n=== FAST Coarse Search (HalvingRandomSearch) :: {name} ===\n")

    Xc = np.asarray(X_coarse, dtype=np.float32)
    yc = np.asarray(y_coarse).astype(int).ravel()
    Xv = np.asarray(X_valid,  dtype=np.float32)
    yv = np.asarray(y_valid).astype(int).ravel()

    # min_resources='exhaust' requires an explicit number of candidates;
    # use the full size of the parameter space
    n_cand = n_candidates if n_candidates is not None else len(ParameterGrid(param_distributions))

    # No eval_set: the validation set must not take part in model selection
    hrs = HalvingRandomSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_candidates=n_cand,
        scoring='f1',
        cv=cv,
        factor=factor,
        resource=resource,
        min_resources=min_resources,
        max_resources=max_resources,
        aggressive_elimination=aggressive_elimination,
        n_jobs=n_jobs_halving,
        random_state=random_state,
        verbose=1
    )

    t0 = time_module.perf_counter()
    hrs.fit(Xc, yc)
    elapsed = time_module.perf_counter() - t0

    best = hrs.best_estimator_
    print(f"Best params: \n {hrs.best_params_}")

    # Threshold chosen on out-of-fold predictions of the coarse (training) subset
    p_oof = cross_val_predict(clone(best), Xc, yc, cv=cv, method='predict_proba')[:, 1]
    thr_opt = choose_optimal_threshold(yc, p_oof)

    # Validation is used only for reporting
    p_va = best.predict_proba(Xv)[:, 1]
    mets = evaluate_split(yv, p_va, thr_opt)

    print(f"Runtime: {elapsed:.1f}s ({fmt_hms(elapsed)}) | "
          f"AUC={mets['AUC']:.3f}, F1={mets['F1']:.3f}, "
          f"Recall={mets['Recall']:.3f}, Precision={mets['Precision']:.3f}, "
          f"Balanced Acc={mets['Accuracy']:.3f}, Thr={mets['Threshold']:.2f}")

    return best, hrs.best_params_, elapsed, mets


# %% [search_setup]
# --------- Setup from prepared splits ---------
X_tr = X_train.astype(np.float32, copy=False)
y_tr = to_1d(y_train).astype(int)
X_va = X_valid.astype(np.float32, copy=False)
y_va = to_1d(y_valid).astype(int)

class_weights = compute_class_weights_from_y(y_tr)
pos_rate = float(np.mean(y_tr))
neg_rate = 1.0 - pos_rate
scale_pos_weight = (neg_rate / pos_rate) if pos_rate > 0 else 1.0

n_jobs = max(1, multiprocessing.cpu_count() - 1)


# %% [search_subset]
# ---------- (A) quick coarse search on a stratified subset ----------
# Use 40% of training for coarse search

sss = StratifiedShuffleSplit(n_splits=1, test_size=0.60, random_state=42)
coarse_idx, _ = next(sss.split(X_tr, y_tr))
X_coarse = row_select(X_tr, coarse_idx, dtype=np.float32)
y_coarse = to_1d(row_select(y_tr, coarse_idx)).astype(int)

cv_coarse = 3  # faster than 5
factor = 3     # resource-halving factor


# %% [search_grids]
MODELS_COARSE = {
    "LogisticRegression": {
        "estimator": LogisticRegression(solver='saga', max_iter=500, n_jobs=n_jobs, random_state=42),
        "param_distributions": {
            "penalty": ["l1","l2"],
            "C": np.logspace(-2, 2, 7),
            "class_weight": [None, "balanced"]
        }
    },
    "RandomForest": {
        "estimator": RandomForestClassifier(random_state=42, n_jobs=n_jobs),
        "param_distributions": {
            "n_estimators": [200, 400, 600],
            "max_depth": [None, 20, 40],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", None],
            "class_weight": [None, "balanced"]
        }
    },
    "DecisionTree": {
        "estimator": DecisionTreeClassifier(random_state=42),
        "param_distributions": {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 30, 50],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "class_weight": [None, "balanced"]
        }
    },
    "AdaBoost": {
        "estimator": AdaBoostClassifier(random_state=42),
        "param_distributions": {
            "n_estimators": [100, 200, 400],
            "learning_rate": [0.05, 0.1, 0.5],
            "algorithm": ["SAMME.R"]
        }
    },
    "XGBoost": {
        "estimator": XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            random_state=42,
            n_jobs=n_jobs
        ),
        "param_distributions": {
            "n_estimators": [300, 600],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 4, 5],
            "subsample": [0.7, 1.0],
            "colsample_bytree": [0.7, 1.0],
            "min_child_weight": [1, 3, 5],
            "gamma": [0, 0.5, 1.0],
            "reg_lambda": [1.0, 1.5],
            "scale_pos_weight": [scale_pos_weight]
        }
    },
    "GradientBoosting": {
        "estimator": GradientBoostingClassifier(random_state=42),
        "param_distributions": {
            "n_estimators": [100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
            "subsample": [0.8, 1.0],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", None]
        }
    }
}


# %% [algorithm_search]
summary_rows = []
best_estimators = {}
best_params_all = {}
runtimes = {}
metrics_all = {}

for name, spec in MODELS_COARSE.items():
    best_est, best_params, elapsed, mets = run_coarse_halving(
        name,
        spec["estimator"],
        spec["param_distributions"],
        X_coarse, y_coarse, X_va, y_va,
        cv=3, factor=3, max_resources='auto',random_state=42
    )


    best_estimators[name] = best_est
    best_params_all[name] = best_params
    runtimes[name] = elapsed
    metrics_all[name] = mets
    summary_rows.append({
        "Model": name, "Runtime_sec": round(elapsed,1),
        "AUC": round(mets["AUC"],3), "F1": round(mets["F1"],3),
        "Recall": round(mets["Recall"],3), "Precision": round(mets["Precision"],3),
        "Accuracy": round(mets["Accuracy"],3), "Optimal_Threshold": round(mets["Threshold"],2),
        "Best_Params": json.dumps(best_params)
    })

coarse_summary_df = (pd.DataFrame(summary_rows)
                     .set_index("Model")
                     .sort_values(["F1","AUC"], ascending=False))


# %% [refit_on_training_set]
# ============================================================
# 3.2.3B Refit best configurations on the full training set
# ============================================================
summary_rows = []

for name, est in best_estimators.items():
    t0 = time_module.perf_counter()

    # Threshold from out-of-fold predictions on the full training set
    p_oof = cross_val_predict(clone(est), X_tr, y_tr, cv=3, method='predict_proba')[:, 1]
    thr_opt = choose_optimal_threshold(y_tr, p_oof)

    model = clone(est)
    model.fit(X_tr, y_tr)
    elapsed = time_module.perf_counter() - t0

    mets = evaluate_split(y_va, model.predict_proba(X_va)[:, 1], thr_opt)

    best_estimators[name] = model
    metrics_all[name] = mets
    summary_rows.append({
        "Model": name, "Runtime_sec": round(elapsed, 1),
        "AUC": round(mets["AUC"], 3), "F1": round(mets["F1"], 3),
        "Recall": round(mets["Recall"], 3), "Precision": round(mets["Precision"], 3),
        "Balanced_Accuracy": round(mets["Accuracy"], 3),
        "Optimal_Threshold": round(mets["Threshold"], 2),
        "Best_Params": json.dumps(best_params_all[name], default=str)
    })
    print(f"{name:<20} AUC={mets['AUC']:.3f} F1={mets['F1']:.3f} "
          f"Recall={mets['Recall']:.3f} Thr={mets['Threshold']:.2f} ({elapsed:.0f}s)")

coarse_summary_df = (pd.DataFrame(summary_rows)
                     .set_index("Model")
                     .sort_values(["F1", "AUC"], ascending=False))
coarse_summary_df


# %% [validation_scores]
rng = np.random.default_rng(42)
p_xgb = best_estimators['XGBoost'].predict_proba(X_va)[:, 1]
p_lr = best_estimators['LogisticRegression'].predict_proba(X_va)[:, 1]

diffs = []
for _ in range(1000):
    idx = rng.integers(0, len(y_va), len(y_va))
    if y_va[idx].min() == y_va[idx].max():
        continue
    diffs.append(roc_auc_score(y_va[idx], p_xgb[idx]) - roc_auc_score(y_va[idx], p_lr[idx]))
diffs = np.array(diffs)

print(f"AUC(XGBoost) - AUC(LogReg) = {roc_auc_score(y_va, p_xgb) - roc_auc_score(y_va, p_lr):+.4f}")
print(f"95% bootstrap CI: [{np.percentile(diffs, 2.5):+.4f}, {np.percentile(diffs, 97.5):+.4f}]")


# %% [algorithm_comparison]
# === Build comparison table from coarse search results ===


def build_comparison_df(best_params_all, runtimes, metrics_all, sort_by=("AUC","F1")):
    rows = []
    for name in metrics_all.keys():
        m = metrics_all[name]
        rows.append({
            "Model": name,
            "Runtime_sec": round(float(runtimes.get(name, float("nan"))), 1),
            "AUC": round(float(m.get("AUC", float("nan"))), 3),
            "F1": round(float(m.get("F1", float("nan"))), 3),
            "Recall": round(float(m.get("Recall", float("nan"))), 3),
            "Precision": round(float(m.get("Precision", float("nan"))), 3),
            "Balanced_Accuracy": round(float(m.get("Accuracy", float("nan"))), 3),
            "Optimal_Threshold": round(float(m.get("Threshold", float("nan"))), 2),
            "Best_Params": json.dumps(best_params_all.get(name, {}), default=str)
        })
    df = pd.DataFrame(rows)
    df = df.sort_values(list(sort_by), ascending=[False, False]).reset_index(drop=True)
    return df

comparison_df = build_comparison_df(best_params_all, runtimes, metrics_all)
display(comparison_df)

comparison_df.to_csv("coarse_search_comparison.csv", index=False)
print("Saved: coarse_search_comparison.csv")


# %% [cross_validation_functions]
# ===== Cross-validated evaluation for top candidates (XGB, GB, LR) =====
# --- Helpers (idempotent) ---
def choose_optimal_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    d = np.sqrt((fpr**2) + (1 - tpr)**2)
    idx = np.argmin(d)
    return float(thr[idx])


def evaluate_split(y_true, y_prob, thr):
    y_pred = (y_prob >= thr).astype(int)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    return dict(
        AUC = roc_auc_score(y_true, y_prob),
        F1 = f1_score(y_true, y_pred, zero_division=0),
        Recall = recall_score(y_true, y_pred, zero_division=0),
        Precision = precision_score(y_true, y_pred, zero_division=0),
        Balanced_Accuracy = bal_acc,
        Accuracy = bal_acc,            # alias kept for code that expects 'Accuracy'
        Brier = brier_score_loss(y_true, y_prob),
        Threshold = thr
    )

def mean_std_ci(vals, alpha=0.05):
    vals = np.asarray(vals, dtype=float)
    m = np.nanmean(vals)
    s = np.nanstd(vals, ddof=1)
    n = np.sum(~np.isnan(vals))
    z = 1.96  # ~95% CI
    ci = z * s / np.sqrt(max(n, 1))
    return m, s, ci

def as_numpy(X):
    # Accepts DataFrame/Series/ndarray
    if hasattr(X, "values"):
        return X.values
    return np.asarray(X)

def pick(d, *keys, default=np.nan):
    for k in keys:
        if k in d:
            return d[k]
    return default


# %% [cross_validation]
import time

# --- Input data (existing train arrays) ---
Xcv = as_numpy(X_tr)
ycv = np.asarray(y_tr).astype(int).ravel()

# --- Pick candidates present in coarse search ---
# candidates = [m for m in ["XGBoost", "GradientBoosting", "LogisticRegression"] if m in best_estimators]
candidates = [m for m in ["XGBoost", "GradientBoosting", "LogisticRegression", "AdaBoost", "RandomForest", "DecisionTree"] if m in best_estimators]

# --- CV routine (per-fold refit, out-of-fold metrics, runtime) ---
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
per_model_details = {}

for name in candidates:
    est0 = best_estimators[name]  # already configured with best params
    fold_metrics = []
    oof_pred = np.zeros_like(ycv, dtype=float)
    fit_times = []
    start_total = time.perf_counter()

    for tr_idx, te_idx in cv.split(Xcv, ycv):
        X_tr_f, X_te_f = Xcv[tr_idx], Xcv[te_idx]
        y_tr_f, y_te_f = ycv[tr_idx], ycv[te_idx]

        est = clone(est0)
        t0 = time.perf_counter()
        est.fit(X_tr_f, y_tr_f)
        fit_times.append(time.perf_counter() - t0)

        p_te = est.predict_proba(X_te_f)[:, 1]
        oof_pred[te_idx] = p_te

        thr_f = choose_optimal_threshold(y_te_f, p_te)
        fold_metrics.append(evaluate_split(y_te_f, p_te, thr_f))

    total_time = time.perf_counter() - start_total

    # Aggregate per-fold metrics
    agg = {}
    for k in ["AUC","F1","Recall","Precision","Balanced_Accuracy","Brier","Threshold"]:
        vals = [fm[k] for fm in fold_metrics]
        m, s, ci = mean_std_ci(vals)
        agg[f"{k}_mean"] = m
        agg[f"{k}_std"] = s
        agg[f"{k}_95ci"] = ci

    # OOF-based single-threshold summary (optional but useful)
    thr_oof = choose_optimal_threshold(ycv, oof_pred)
    oof_mets = evaluate_split(ycv, oof_pred, thr_oof)
    for k, v in oof_mets.items():
        agg[f"OOF_{k}"] = v

    per_model_details[name] = dict(
        fold_metrics=fold_metrics,
        oof_pred=oof_pred,
        oof_threshold=thr_oof,
        per_fold_time_sec=fit_times,
        total_time_sec=total_time,
        best_params=best_params_all.get(name, {})
    )

    rows.append({
        "Model": name,
        "CV_time_sec": round(total_time, 1),
        "AUC_mean": round(agg["AUC_mean"], 3),
        "AUC_95ci": round(agg["AUC_95ci"], 3),
        "F1_mean": round(agg["F1_mean"], 3),
        "F1_95ci": round(agg["F1_95ci"], 3),
        "Recall_mean": round(agg["Recall_mean"], 3),
        "Precision_mean": round(agg["Precision_mean"], 3),
        "BalAcc_mean": round(agg.get("Balanced_Accuracy_mean", agg.get("Accuracy_mean")), 3),
        "Brier_mean": round(agg["Brier_mean"], 3),
        "OOF_AUC": round(agg["OOF_AUC"], 3),
        "OOF_F1": round(agg["OOF_F1"], 3),
        "OOF_Recall": round(agg["OOF_Recall"], 3),
        "OOF_Precision": round(agg["OOF_Precision"], 3),
        "OOF_BalAcc": round(agg.get("OOF_Balanced_Accuracy", agg.get("OOF_Accuracy", np.nan)), 3),
        "OOF_Brier": round(agg["OOF_Brier"], 3),
        "OOF_Thr": round(agg["OOF_Threshold"], 2),
        "Best_Params": best_params_all.get(name, {})
    })

cv_summary_df = pd.DataFrame(rows).sort_values(["F1_mean","AUC_mean"], ascending=False).reset_index(drop=True)
display(cv_summary_df)

# Optional: persist artifacts
cv_summary_df.to_csv("cv_summary_top3.csv", index=False)
print("Saved: cv_summary_top3.csv")


# %% [platt_calibration]
# ==== Toggles ====
RUN_FINE_TUNE_XGB = False   # coarse search already tuned XGBoost without validation leakage
RUN_CALIBRATION   = True    # calibrated probabilities are required by the simulation
RUN_BOOTSTRAP_CI  = True

out = {}
best_xgb = best_estimators["XGBoost"]   # refit on the full training set

# 1) Calibration (Platt), fitted with internal CV on the training set only
if RUN_CALIBRATION:
    cal_xgb = CalibratedClassifierCV(clone(best_xgb), cv=3, method="sigmoid")
    cal_xgb.fit(X_tr, y_tr)
    stage1_model = cal_xgb

    # Threshold from out-of-fold calibrated predictions on the training set
    p_oof_cal = cross_val_predict(
        CalibratedClassifierCV(clone(best_xgb), cv=3, method="sigmoid"),
        X_tr, y_tr, cv=3, method="predict_proba")[:, 1]
    stage1_threshold = choose_optimal_threshold(y_tr, p_oof_cal)
else:
    stage1_model = best_xgb
    stage1_threshold = metrics_all["XGBoost"]["Threshold"]

# 2) Validation metrics (reporting only)
p_va_raw = best_xgb.predict_proba(X_va)[:, 1]
p_va = stage1_model.predict_proba(X_va)[:, 1]
out["XGB_stage1"] = evaluate_split(y_va, p_va, stage1_threshold)

# 3) Calibration check: mean predicted probability should match the observed rate
print(f"Observed cancellation rate (valid):  {np.mean(y_va):.3f}")
print(f"Mean predicted, uncalibrated XGB:    {p_va_raw.mean():.3f} | Brier = {brier_score_loss(y_va, p_va_raw):.4f}")
print(f"Mean predicted, calibrated XGB:      {p_va.mean():.3f} | Brier = {brier_score_loss(y_va, p_va):.4f}")

# 4) Bootstrap CI on the validation set
def bootstrap_ci_auc_f1(y, p, thr, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    aucs, f1s = [], []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        yy, pp = y[idx], p[idx]
        aucs.append(roc_auc_score(yy, pp))
        f1s.append(f1_score(yy, (pp >= thr).astype(int), zero_division=0))
    return np.percentile(aucs, [2.5, 97.5]), np.percentile(f1s, [2.5, 97.5])

if RUN_BOOTSTRAP_CI:
    ci_auc, ci_f1 = bootstrap_ci_auc_f1(y_va, p_va, stage1_threshold)
    out["XGB_bootstrap_CI"] = {"AUC_95CI": ci_auc.round(3), "F1_95CI": ci_f1.round(3)}

out


# %% [model_aliases]
# Compatibility aliases for later cells that used the old variable names
mdl_for_thresh = stage1_model
thr_roc = stage1_threshold


# %% [importance_functions]
def get_feature_names(X):
    if hasattr(X, "columns"):
        return list(X.columns)
    X = np.asarray(X)
    return [f"f{i}" for i in range(X.shape[1])]

feat_names_tr = get_feature_names(X_tr)
feat_names_va = get_feature_names(X_va)

def df_from_mapping(mapping, default_names):
    # mapping: dict like {"f0": gain0, ...} or feature->value
    # ensures we end with a dataframe sorted by value
    if not mapping:
        return pd.DataFrame({"feature": default_names, "value": 0.0})
    df = pd.DataFrame(list(mapping.items()), columns=["feature_key","value"])
    # try to map "f123" -> default_names[123]
    def _map_name(k):
        if k.startswith("f") and k[1:].isdigit():
            idx = int(k[1:])
            if 0 <= idx < len(default_names):
                return default_names[idx]
        return k
    df["feature"] = df["feature_key"].map(_map_name)
    df = df.groupby("feature", as_index=False)["value"].sum().sort_values("value", ascending=False)
    return df[["feature","value"]]

# ===== 2) XGBoost feature importance (gain/cover/weight) =====
xgb_model = best_xgb  # from your pipeline after fine-tune
booster = xgb_model.get_booster()

gain_map  = booster.get_score(importance_type="gain")
cover_map = booster.get_score(importance_type="cover")
weight_map= booster.get_score(importance_type="weight")

gain_df   = df_from_mapping(gain_map,  feat_names_tr).rename(columns={"value":"gain"})
cover_df  = df_from_mapping(cover_map, feat_names_tr).rename(columns={"value":"cover"})
weight_df = df_from_mapping(weight_map,feat_names_tr).rename(columns={"value":"weight"})

xgb_imp = gain_df.merge(cover_df, on="feature", how="outer") \
                 .merge(weight_df, on="feature", how="outer") \
                 .fillna(0.0)

# Normalize a "gain" column to sum to 1 for readability
xgb_imp["gain_norm"] = xgb_imp["gain"] / (xgb_imp["gain"].sum() + 1e-12)
xgb_imp = xgb_imp.sort_values("gain", ascending=False).reset_index(drop=True)

display(xgb_imp.head(30))  # top-30 features by gain

# ===== 3) Permutation Importance on validation (for calibrated XGB or ensemble) =====
# Use the calibrated model if available; else use best_xgb
mdl_for_PI = cal_xgb if "cal_xgb" in locals() else xgb_model

pi = permutation_importance(
    mdl_for_PI, X_va, y_va, scoring="f1", n_repeats=5, random_state=42, n_jobs=2
)
pi_df = pd.DataFrame({
    "feature": feat_names_va,
    "PI_mean": pi.importances_mean,
    "PI_std":  pi.importances_std
}).sort_values("PI_mean", ascending=False).reset_index(drop=True)

display(pi_df.head(30))

# ===== 4) Logistic Regression coefficients (coef + odds ratio) =====
if "LogisticRegression" in best_estimators:
    lr = best_estimators["LogisticRegression"]
    # Handle the case where model was fit on ndarray without feature names
    coef = lr.coef_.ravel()
    lr_df = pd.DataFrame({
        "feature": feat_names_tr,
        "coef": coef,
        "odds_ratio": np.exp(coef),
        "abs_coef": np.abs(coef)
    }).sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"]).reset_index(drop=True)
    display(lr_df.head(30))

# ===== 5) SHAP (TreeExplainer for XGB). With safe fallback if shap missing =====
try:
    import shap
    # Optional: limit sample for speed
    sample_n = min(5000, len(X_va))
    X_va_sample = X_va[:sample_n] if not hasattr(X_va, "sample") else X_va.sample(sample_n, random_state=42)
    # Ensure matrix shape
    if hasattr(X_va_sample, "values"):
        X_va_mat = X_va_sample.values
    else:
        X_va_mat = np.asarray(X_va_sample)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_va_mat)

    # SHAP summary (bar for global ranking)
    shap.summary_plot(shap_values, X_va_mat, feature_names=feat_names_va, plot_type="bar", show=True)
    # Full beeswarm (optional)
    shap.summary_plot(shap_values, X_va_mat, feature_names=feat_names_va, show=True)

    # Tabular top-N by mean |SHAP|
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feat_names_va, "mean_abs_shap": mean_abs}) \
                .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    display(shap_df.head(30))
except Exception as e:
    print("SHAP is not available or failed to run:", repr(e))


# %% [stage1_model]
# Stage 1 model: calibrated XGBoost, selected by validation AUROC (see 3.2.4 and 3.2.5).
# It was refit on the full training set and calibrated in 3.2.5; no further refitting here.
winner_name = "XGBoost"
winner_model = stage1_model            # CalibratedClassifierCV wrapping the refit XGBoost
winner_threshold = stage1_threshold    # chosen on out-of-fold training predictions

p_va = winner_model.predict_proba(X_va)[:, 1]
winner_metrics = evaluate_split(y_va, p_va, winner_threshold)
print(f"Stage 1 model: calibrated {winner_name}")
print(f"Validation: AUC={winner_metrics['AUC']:.3f} | F1={winner_metrics['F1']:.3f} | "
      f"Recall={winner_metrics['Recall']:.3f} | Precision={winner_metrics['Precision']:.3f} | "
      f"Thr={winner_threshold:.3f}")


# %% [save_models]
# 1. Models: calibrated model for probabilities, raw XGBoost for SHAP
joblib.dump(winner_model, f"cancel_model_{winner_name}_calibrated.pkl")
joblib.dump(best_xgb, f"cancel_model_{winner_name}_raw.pkl")

# 2. Scaler and feature order
joblib.dump(scaler, "cancel_scaler.pkl")
feature_order = list(X_train.columns)
with open("cancel_feature_order.json", "w", encoding="utf-8") as f:
    json.dump(feature_order, f, ensure_ascii=False, indent=2)
joblib.dump(features_list, "cancel_features_list.pkl")

# 3. Metadata: threshold and modeling population
meta = {
    "model_name": f"{winner_name} (Platt-calibrated)",
    "threshold": float(winner_threshold),
    "threshold_source": "ROC-optimal on out-of-fold training predictions",
    "booking_window": [str(HISTORY_START.date()), str(booking_end.date())],
    "max_lt": MAX_LT,
    "n_train": int(len(y_tr)),
    "n_valid": int(len(y_va)),
    "valid_auc": float(winner_metrics["AUC"]),
}
with open("cancel_model_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("Saved: calibrated model, raw model, scaler, feature order, feature list, metadata")


# %% [save_prepared_data]
import joblib

# Snapshot of the prepared data, so that later sections can be run without rebuilding the pipeline
joblib.dump({"preprocessed_df": preprocessed_df, "model_df": model_df,
             "X_train": X_train, "X_valid": X_valid,
             "y_train": y_train, "y_valid": y_valid,
             "features_list": features_list},
            "prepared_data.pkl", compress=3)
print("Saved: prepared_data.pkl")


# %% [ttc_and_tfc]
def add_ttc_and_tfc_targets(df):
    """
    Add two targets:
    1) TTC (Time-to-Cancellation from booking): Cancelled_Date - OrderDate
    2) TFC (Time-from-Cancellation to scheduled date): Scheduled_Start_Date - Cancelled_Date
    """
    df = df.copy()

    # Ensure datetime conversion on the actual column values
    for col in ["OrderDate", "Cancelled_Date", "Scheduled_Start_Date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)

    # TTC: time from booking until cancellation
    df["TTC_hours"] = (df["Cancelled_Date"] - df["OrderDate"]).dt.total_seconds() / 3600.0
    df["TTC_days"] = df["TTC_hours"] / 24.0

    # TFC: how long before the appointment the cancellation occurred
    df["TFC_hours"] = (df["Scheduled_Start_Date"] - df["Cancelled_Date"]).dt.total_seconds() / 3600.0
    df["TFC_days"] = df["TFC_hours"] / 24.0

    return df


# %% [timing_table]
# Apply on preprocessed dataframe
preprocessed_df_ttc = add_ttc_and_tfc_targets(preprocessed_df)

# Keep only cancelled appointments with valid positive TTC and non-negative TFC
max_ttc_days = 365  # upper cap (e.g. 365 days)

df_ttc = preprocessed_df_ttc[
    (preprocessed_df_ttc["Cancelled"] == 1) &
    preprocessed_df_ttc["TTC_days"].notna() &
    (preprocessed_df_ttc["TTC_days"] > 0) &
    (preprocessed_df_ttc["TTC_days"] <= max_ttc_days) &
    preprocessed_df_ttc["TFC_days"].notna() &
    (preprocessed_df_ttc["TFC_days"] >= 0)
].copy()

print("Shape of TTC dataset:", df_ttc.shape)
df_ttc[["TTC_days", "TFC_days"]].describe()


# %% [study_flow]
# ============================================================
# Study flow, in percentages of the raw records and patients
# The rules are those of the preprocessing, in the same order, on one row per appointment.
# ============================================================

# Same subset used by drop_duplicates in adding_features_pipeline = one appointment
KEY = ['patient_key', 'Gender_Code', 'Scheduled_Start_Date', 'Type_Procedure', 'NoShow', 'Cancelled']

flow, removed = [], {}

def add_step(step, d):
    flow.append({'Step': step, 'Rows': len(d), 'Patients': d['patient_key'].nunique()})

d = df_MRI.copy()
add_step('0. Raw extract', d)

# 1a. Hospital-based facility with a different referral pathway (same mask as clean_data)
site = d['SiteDescHeader'].fillna('')
m = site.str.contains(LABELS['hospital_facility'])
removed['1a. Hospital-based facility'] = d[m]; d = d[~m]
add_step('1a. Hospital-based facility removed', d)

# 1b. Two mobile units that rotate between locations
m = d['SiteDescHeader'].fillna('').str.contains(LABELS['mobile_units'])
removed['1b. Mobile units'] = d[m]; d = d[~m]
add_step('1b. Mobile units removed', d)

# 2. No identifiable facility / missing key fields (same columns as clean_data)
m = d[['OrderDate', 'Scheduled_Start_Date', 'Type_Procedure', 'SiteDescHeader']].isna().any(axis=1)
removed['2. No identifiable facility'] = d[m]; d = d[~m]
add_step('2. No identifiable facility removed', d)

# 3. Booked and cancelled on the same day (same rule as create_preprocess_dataframe)
order_dt = pd.to_datetime(d['OrderDate'], utc=True)
canc_raw = d['Cancelled_Date'].where(~d['Cancelled_Date'].astype(str).str.contains('Not Cancelled'))
canc_dt = pd.to_datetime(canc_raw, utc=True, errors='coerce')
m = canc_dt.notna() & (order_dt.dt.date == canc_dt.dt.date)
removed['3. Booked and cancelled same day'] = d[m]; d = d[~m]
add_step('3. Booked and cancelled on the same day removed', d)

# 4. Duplicate records of the same appointment consolidated
d = d.drop_duplicates(subset=KEY)
add_step('4. Duplicate records consolidated', d)

# 5. Range and outlier rules (same thresholds and order as adding_features_pipeline)
rules = [('DaysFromOrderDateToScheduledDate', lambda x: (x >= 0) & (x <= 365), '5a. Lead time outside 0-365 days'),
         ('NumOfNoShows',                     lambda x: x <= 203,              '5b. No-show count above 203'),
         ('NumOfAppointments',                lambda x: x <= 150,              '5c. Appointment count above 150'),
         ('NumOfMRI',                         lambda x: x <= 130,              '5d. MRI count above 130')]
for col, rule, label in rules:
    keep = rule(pd.to_numeric(d[col], errors='coerce'))
    removed[label] = d[~keep]; d = d[keep]
    add_step(label + ' removed', d)

retained = d

flow = pd.DataFrame(flow)
raw_rows, raw_pat = flow.loc[0, 'Rows'], flow.loc[0, 'Patients']
flow['% of raw records'] = (flow['Rows'] / raw_rows * 100).round(1)
flow['Removed at this step (% of raw records)'] = (-flow['Rows'].diff() / raw_rows * 100).round(1)
flow['% of raw patients'] = (flow['Patients'] / raw_pat * 100).round(1)
display(flow[['Step', '% of raw records', 'Removed at this step (% of raw records)', '% of raw patients']])

# ------------------------------------------------------------
# Downstream populations: analysis set -> timing -> modeling -> split
# ------------------------------------------------------------
# Build the timing table here if it is not in memory
if 'preprocessed_df_ttc' not in globals():
    preprocessed_df_ttc = preprocessed_df.copy()
    for c in ['OrderDate', 'Cancelled_Date', 'Scheduled_Start_Date']:
        preprocessed_df_ttc[c] = pd.to_datetime(preprocessed_df_ttc[c], errors='coerce', utc=True)
    preprocessed_df_ttc['TTC_days'] = (preprocessed_df_ttc['Cancelled_Date'] - preprocessed_df_ttc['OrderDate']).dt.total_seconds() / 86400
    preprocessed_df_ttc['TFC_days'] = (preprocessed_df_ttc['Scheduled_Start_Date'] - preprocessed_df_ttc['Cancelled_Date']).dt.total_seconds() / 86400
status = preprocessed_df_ttc['Show/NoShow/Cancelled']
ttc = pd.to_numeric(preprocessed_df_ttc['TTC_days'], errors='coerce')
tfc = pd.to_numeric(preprocessed_df_ttc['TFC_days'], errors='coerce')
is_c = status.eq('Cancelled')
valid_timing = is_c & ttc.ge(1) & tfc.ge(0)


n_an = len(preprocessed_df)
HAS_SPLIT = all(v in globals() for v in ['model_df', 'X_train', 'X_valid'])
if not HAS_SPLIT:
    print("model_df / X_train / X_valid not defined yet: modeling-population rows and patient overlap skipped.\n")
if HAS_SPLIT:
    tr_idx, va_idx = X_train.index, X_valid.index
    tr_pat = set(model_df.loc[tr_idx, 'patient_key']); va_pat = set(model_df.loc[va_idx, 'patient_key'])
    y_all = model_df['Show/NoShow/Cancelled'].eq('Cancelled')

    down = pd.DataFrame([
        {'Population': 'Analysis set', '% of analysis set': 100.0,
         '% cancelled': round(status.eq('Cancelled').mean() * 100, 1),
         '% no-show': round(status.eq('NoShow').mean() * 100, 1)},
        {'Population': 'Cancellations with consistent timing (TTC>=1, TFC>=0)',
         '% of analysis set': round(valid_timing.sum() / n_an * 100, 1),
         '% of cancellations': round(valid_timing.sum() / is_c.sum() * 100, 1)},
        {'Population': 'Modeling population (booked Jan-Jul 2022, LT<=365)',
         '% of analysis set': round(len(model_df) / n_an * 100, 1),
         '% cancelled': round(y_all.mean() * 100, 1)},
        {'Population': 'Training', '% of modeling population': round(len(tr_idx) / len(model_df) * 100, 1),
         '% cancelled': round(y_all.loc[tr_idx].mean() * 100, 1)},
        {'Population': 'Validation', '% of modeling population': round(len(va_idx) / len(model_df) * 100, 1),
         '% cancelled': round(y_all.loc[va_idx].mean() * 100, 1)},
    ])
    display(down)

    # Patient overlap between training and validation
    apps_per_patient = model_df['patient_key'].value_counts()
    print(f"Validation patients who also appear in training: {len(va_pat & tr_pat) / len(va_pat):.1%}")
    print(f"Validation appointments whose patient appears in training: "
          f"{model_df.loc[va_idx, 'patient_key'].isin(tr_pat).mean():.1%}")
    print(f"Appointments per patient in the modeling population: median {apps_per_patient.median():.0f}, "
          f"mean {apps_per_patient.mean():.2f}, share of patients with >1 appointment {(apps_per_patient > 1).mean():.1%}\n")

else:
    status_share = lambda k: round(status.eq(k).mean() * 100, 1)
    display(pd.DataFrame([
        {'Population': 'Analysis set', '% of analysis set': 100.0, '% cancelled': status_share('Cancelled'),
         '% no-show': status_share('NoShow')},
        {'Population': 'Cancellations with consistent timing (TTC>=1, TFC>=0)',
         '% of analysis set': round(valid_timing.sum() / n_an * 100, 1),
         '% of cancellations': round(valid_timing.sum() / is_c.sum() * 100, 1)}]))

# ------------------------------------------------------------
# Included vs excluded records
# ------------------------------------------------------------
def profile(x):
    lt = pd.to_numeric(x['DaysFromOrderDateToScheduledDate'], errors='coerce')
    shares = (x['Status_Code'].value_counts(normalize=True) * 100).round(1).to_dict()
    return {'% of raw records': round(len(x) / raw_rows * 100, 1),
            'Median LT (days)': lt.median(),
            'Median age': pd.to_numeric(x['Age'], errors='coerce').median(),
            **{f'% {k}': v for k, v in shares.items()}}

# Rule 5c: how many patients account for the removed records (concentration, not counts)
r5c = removed['5c. Appointment count above 150 removed'] if '5c. Appointment count above 150 removed' in removed else removed.get('5c. Appointment count above 150')
if r5c is not None and len(r5c):
    per_pat = r5c['patient_key'].value_counts()
    print(f"Rule 5c: removed records come from {len(per_pat) / raw_pat:.4%} of raw patients; "
          f"the top patient holds {per_pat.iloc[0] / len(r5c):.1%} of them, the top 10 hold {per_pat.head(10).sum() / len(r5c):.1%}\n")

comparison = pd.DataFrame({'Retained': profile(retained),
                           **{k: profile(v) for k, v in removed.items() if len(v)}}).T
display(comparison)
