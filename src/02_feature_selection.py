"""Feature selection on the training period.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [selection_period]
# Feature selection uses the training period only, with the same temporal cut as prepare_training_data
FS_CUTOFF = pd.Timestamp('2022-06-12', tz='UTC')
order_day_fs = pd.to_datetime(model_df['OrderDate'], utc=True).dt.normalize()
model_df_train = model_df[order_day_fs < FS_CUTOFF].copy()
print(f"Feature selection on bookings before {FS_CUTOFF:%Y-%m-%d}: "
      f"{len(model_df_train) / len(model_df):.1%} of the modeling population")


# %% [mrmr_functions]
#Function to Calculate Mutual Information between Features and Target

def calculate_mutual_information(X, y):
    mi = mutual_info_classif(X, y)
    mi_series = pd.Series(mi, index=X.columns)
    return mi_series

#Function to Calculate Mutual Information between Each Pair of Features

def calculate_feature_pairwise_mi(X):
    pairwise_mi = pd.DataFrame(index=X.columns, columns=X.columns)

    for col1 in X.columns:
        for col2 in X.columns:
            if col1 == col2:
                pairwise_mi.loc[col1, col2] = 0.0
            else:
                try:
                    mi_score = mutual_info_classif(X[[col1]], X[col2])
                    pairwise_mi.loc[col1, col2] = mi_score[0] if mi_score.size > 0 else 0.0
                except ValueError:
                    pairwise_mi.loc[col1, col2] = 0.0

    return pairwise_mi
#Function to Select Features Based on mRMR Criteria

def mrmr_feature_selection(X, y, K):
    mi_series = calculate_mutual_information(X, y)
    pairwise_mi = calculate_feature_pairwise_mi(X)

    selected_features = []
    remaining_features = list(X.columns)

    while len(selected_features) < K and remaining_features:
        max_relevance = float('-inf')
        min_redundancy = float('inf')
        best_feature = None

        for feature in remaining_features:
            relevance = mi_series[feature]
            redundancy = pairwise_mi.loc[feature, selected_features].mean() if selected_features else 0

            score = relevance - redundancy  # mRMR criterion

            if score > max_relevance or (score == max_relevance and redundancy < min_redundancy):
                max_relevance = score
                min_redundancy = redundancy
                best_feature = feature

        if best_feature:
            selected_features.append(best_feature)
            remaining_features.remove(best_feature)

    return selected_features


# %% [mrmr]
# 1) Drop timestamp columns
df_mrmr = model_df_train.copy()
timestamp_cols = df_mrmr.select_dtypes(include=['datetime64[ns]', 'datetime64[ns, UTC]']).columns
df_mrmr = df_mrmr.drop(columns=timestamp_cols, errors='ignore')

# 2) Define explicit keep-list (whitelist) for the features to feed into mRMR
KEEP = [
    'Age_Gender','ScheduledShift','Day_Shift','Type_Procedure','LargestHealthFund',
    'Order_Hour','LeadTimeRange','NS_History','Cancellation_History',
     # Scheduling context
    'Season',
    # Patient history (cumulative up to OrderDate)
    'NumCancelledTillOrderDate','NumCancelledTillOrderDateCategory',
    'LastNoShowDateCategory'
    ]

# 3) Define the target
target_column = 'Cancelled'

# 4) Build X and y using whitelist to avoid accidental drops due to 'startswith'
missing_keep = [c for c in KEEP if c not in df_mrmr.columns]
if missing_keep:
    print("WARNING - missing keep columns:", missing_keep)

X = df_mrmr[[c for c in KEEP if c in df_mrmr.columns]].copy()
y = df_mrmr[target_column].astype(int).copy()

# 5) Basic NA handling for categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns
for col in categorical_cols:
     # Convert to object, fill, then back to category (no add_categories needed)
    X[col] = X[col].astype('object').fillna('NoRecord').astype('category')

# 6) Encode categoricals (fit on the sampled training used for feature selection to reduce leakage)
from sklearn.preprocessing import LabelEncoder
X_use, _, y_use, _ = train_test_split(X, y, train_size=0.5, random_state=42, stratify=y)

encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X_use[col] = le.fit_transform(X_use[col].astype(str))
    encoders[col] = le

# Apply the same encoders to the full X (handle unseen with fallback)
for col, le in encoders.items():
    X[col] = X[col].astype(str).map(lambda v: v if v in le.classes_ else None)
    # extend classes with 'NoRecord' if needed
    if None in X[col].values:
        import numpy as np
        le.classes_ = np.append(le.classes_, 'NoRecord')
        X[col] = X[col].fillna('NoRecord')
    X[col] = le.transform(X[col])

# 7) Optional: downcast float32 to float16 to save memory
for col in X.columns:
    if X[col].dtype == np.float32:
        X[col] = X[col].astype(np.float16)

# 8) Guard K
K = 50
K = min(K, X_use.shape[1])

# 9) mRMR on the encoded sample
selected_features = mrmr_feature_selection(X_use, y_use, K)
print(f"Selected features: {selected_features}")

# 10) Mutual Information on full X (encoded)
mi_scores = calculate_mutual_information(X, y)
mi_scores_series = pd.Series(mi_scores, index=X.columns)

selected_mi_scores = mi_scores_series.reindex(selected_features)
selected_features_df = X[selected_features].copy()

# 11) Correlation among selected features
correlation_matrix = selected_features_df.corr()


# %% [correlation_filter]
# keep one from highly-correlated pairs (|rho|>0.85) – greedy
corr = correlation_matrix.abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
reduced_features = [f for f in selected_features if f not in to_drop]
print("Drop due to high redundancy:", to_drop)
print("Reduced feature set:", reduced_features)


# %% [forward_selection]
BASE = [
    "Cancellation_History",
    "LastNoShowDateCategory",
    "LeadTimeRange",
    'ScheduledShift',
    "Season",
    "Type_Procedure"
    ]

# evaluate step-by-step

CANDIDATES = ["NumCancelledTillOrderDate",
              "LargestHealthFund",
              "NS_History",
              "Day_Shift",
              "Age_Gender",
              "Order_Hour"]
TOPK = 0.30            # 30% top-scored
IMPROVE_THR = 0.01     # require ≥ +0.01 in at least one metric
EPS_NO_HARM = 0.002    # allow tiny drops (≤ 0.2%) to absorb CV noise; set 0.0 to be strict

def make_clf():
    return XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        n_jobs=8, eval_metric="auc", random_state=42
    )

def cv_auc(Xdf, y, cols, n_splits=5):
    clf = make_clf()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_val_score(clf, Xdf[cols], y, cv=skf, scoring="roc_auc", n_jobs=1)
    return float(np.mean(scores)), float(np.std(scores))

def cv_recall_05(Xdf, y, cols, n_splits=5):
    clf = make_clf()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    # 'recall' scorer uses clf.predict() (implicit 0.5 threshold)
    scores = cross_val_score(clf, Xdf[cols], y, cv=skf, scoring="recall", n_jobs=1)
    return float(np.mean(scores)), float(np.std(scores))

def cv_recall_at_topk(Xdf, y, cols, topk=TOPK, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    recalls = []
    for tr_idx, va_idx in skf.split(Xdf[cols], y):
        X_tr, X_va = Xdf.iloc[tr_idx][cols], Xdf.iloc[va_idx][cols]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        clf = make_clf()
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_va)[:, 1]
        k = max(1, int(np.ceil(len(p) * topk)))
        thresh = np.partition(p, -k)[-k]
        y_hat_topk = (p >= thresh).astype(int)
        recalls.append(recall_score(y_va, y_hat_topk, zero_division=0))
    return float(np.mean(recalls)), float(np.std(recalls))

def evaluate_subset(Xdf, y, cols):
    auc, auc_std   = cv_auc(Xdf, y, cols)
    r05, r05_std   = cv_recall_05(Xdf, y, cols)
    r30, r30_std   = cv_recall_at_topk(Xdf, y, cols, topk=TOPK)
    return (auc, auc_std, r05, r05_std, r30, r30_std)

# --- 1) Evaluate BASE once ---
base_auc, base_auc_std, base_r05, base_r05_std, base_r30, base_r30_std = evaluate_subset(X, y, BASE)
print(f"BASE ({len(BASE)} feats)  "
      f"AUC={base_auc:.3f}±{base_auc_std:.3f} | "
      f"Recall@0.5={base_r05:.3f}±{base_r05_std:.3f} | "
      f"Recall@Top{int(TOPK*100)}%={base_r30:.3f}±{base_r30_std:.3f}")

# --- 2) Greedy forward add with 'improve ≥ 0.01 AND no-harm' gate ---
current = BASE[:]
added_features = []

for f in CANDIDATES:
    if f not in X.columns:
        print(f"+ {f:<22} → [SKIPPED: not in data]")
        continue

    auc, auc_std, r05, r05_std, r30, r30_std = evaluate_subset(X, y, current + [f])
    d_auc, d_r05, d_r30 = auc - base_auc, r05 - base_r05, r30 - base_r30

    improve_enough = max(d_auc, d_r05, d_r30) >= IMPROVE_THR
    # 'no harm' with small epsilon tolerance for CV noise
    no_harm = (d_auc >= -EPS_NO_HARM) and (d_r05 >= -EPS_NO_HARM) and (d_r30 >= -EPS_NO_HARM)

    decision = "[ADDED]" if (improve_enough and no_harm) else "[SKIPPED]"
    reason   = "≥0.01 improvement & no-harm" if decision == "[ADDED]" else "fails threshold or harms a metric"

    print(f"+ {f:<22} → "
          f"AUC={auc:.3f} (Δ={d_auc:+.003f}) | "
          f"Recall@0.5={r05:.3f} (Δ={d_r05:+.003f}) | "
          f"Recall@Top{int(TOPK*100)}%={r30:.3f} (Δ={d_r30:+.003f})  {decision} ({reason})")

    if decision == "[ADDED]":
        current.append(f)
        added_features.append(f)
        # update the BASE reference to the improved metrics
        base_auc, base_auc_std = auc, auc_std
        base_r05, base_r05_std = r05, r05_std
        base_r30, base_r30_std = r30, r30_std

print("\nFinal selected set:", current)
print("Newly added beyond BASE:", added_features)


# %% [ablation_occurrence]
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, recall_score
from xgboost import XGBClassifier

BASE = ['Cancellation_History', 'LastNoShowDateCategory', 'LeadTimeRange',
        'ScheduledShift', 'Season', 'Type_Procedure']
y_abl = model_df_train['Cancelled'].astype(int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def cv_scores(feats):
    X_abl = pd.get_dummies(model_df_train[feats].astype(str), dtype=float)
    # Fixed settings for ablation only; not the tuned model
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric='logloss', n_jobs=-1, random_state=42)
    p = cross_val_predict(clf, X_abl, y_abl, cv=skf, method='predict_proba')[:, 1]
    return roc_auc_score(y_abl, p), recall_score(y_abl, (p >= 0.5).astype(int))

auc_full, rec_full = cv_scores(BASE)
print(f"BASE (6 feats): AUC={auc_full:.3f} | Recall@0.5={rec_full:.3f}\n")
for f in BASE:
    auc_f, rec_f = cv_scores([c for c in BASE if c != f])
    print(f"- {f:<25} AUC={auc_f:.3f} (Δ={auc_f - auc_full:+.3f}) | "
          f"Recall@0.5={rec_f:.3f} (Δ={rec_f - rec_full:+.3f})")


# %% [ablation_timing]
# Stage 2 population: true cancellations with LT > 7, valid timing
canc = model_df_train[model_df_train['Cancelled'] == 1].copy()
cancel_dt = pd.to_datetime(canc['Cancelled_Date'], errors='coerce', utc=True)
canc['TFC_days'] = (pd.to_datetime(canc['Scheduled_Start_Date'], utc=True) - cancel_dt).dt.days
canc['TTC_days'] = (cancel_dt - pd.to_datetime(canc['OrderDate'], utc=True)).dt.days
canc = canc[(canc[LT_COL] > 7) & (canc['TFC_days'] >= 0) & (canc['TTC_days'] > 0)]

y_late7 = (canc['TFC_days'] <= 7).astype(int)
print(f"Stage 2 population: {len(canc):,} cancellations, Late_7 rate = {y_late7.mean():.3f}\n")

CANDIDATES = BASE + ['NS_History']

def cv_scores_on(df_, y_, feats):
    X_ = pd.get_dummies(df_[feats].astype(str), dtype=float)
    # Fixed settings for ablation only; not the tuned model
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric='logloss', n_jobs=-1, random_state=42)
    p = cross_val_predict(clf, X_, y_, cv=skf, method='predict_proba')[:, 1]
    return roc_auc_score(y_, p), recall_score(y_, (p >= 0.5).astype(int))

auc_full, rec_full = cv_scores_on(canc, y_late7, CANDIDATES)
print(f"All ({len(CANDIDATES)} feats): AUC={auc_full:.3f} | Recall@0.5={rec_full:.3f}\n")
for f in CANDIDATES:
    auc_f, rec_f = cv_scores_on(canc, y_late7, [c for c in CANDIDATES if c != f])
    print(f"- {f:<25} AUC={auc_f:.3f} (Δ={auc_f - auc_full:+.3f}) | "
          f"Recall@0.5={rec_f:.3f} (Δ={rec_f - rec_full:+.3f})")
