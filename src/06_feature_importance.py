"""Feature importance of the models.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [shap_all_models]
# ============================================================
# SHAP analysis: all models
# ============================================================
def shap_class(sv, k):
    """SHAP values for class k, for both list and 3D-array outputs of shap."""
    if isinstance(sv, list):
        return sv[k]
    return sv[:, :, k] if np.ndim(sv) == 3 else sv

def mean_abs(values, columns):
    return (pd.DataFrame({"Feature": columns, "Mean_SHAP": np.abs(values).mean(axis=0)})
            .sort_values("Mean_SHAP", ascending=False).reset_index(drop=True))

mean_shap_m1 = mean_abs(shap.TreeExplainer(m1_stage2).shap_values(X_va2), X_va2.columns)
mean_shap_m2 = mean_abs(shap_class(shap.TreeExplainer(m2_stage2).shap_values(X_va2), 1), X_va2.columns)
mean_shap_m3 = mean_abs(shap.TreeExplainer(m3_stage2).shap_values(X_va2), X_va2.columns)

# Cox models: coefficient magnitude as an importance proxy
cox_coefs = (cox_bundle["model"].params_.abs().rename("Coef_abs").reset_index()
             .rename(columns={"covariate": "Feature"}).sort_values("Coef_abs", ascending=False))
fw_params = cox_fw["model"].params_
fw_params = fw_params[[c for c in fw_params.index
                       if c != "final_week" and not c.endswith("_x_FW")]]   # baseline covariates only
cox_fw_coefs = (fw_params.abs().rename("Coef_abs").reset_index()
                .rename(columns={"covariate": "Feature"}).sort_values("Coef_abs", ascending=False))

for label, df_ in [("M1", mean_shap_m1), ("M2 (Late 7)", mean_shap_m2), ("M3", mean_shap_m3),
                   ("M4", cox_coefs), ("M4b", cox_fw_coefs)]:
    print(f"\n{label}: top 10")
    display(df_.head(10))


# %% [normalized_importance]
# ============================================================
# Unified normalized importance comparison (0 to 1 within each model)
# ============================================================
def normalize(series):
    return series / series.max()


def get_importance(df, feat_col="Feature", val_col="Mean_SHAP"):
    return df.set_index(feat_col)[val_col]


importances = {
    "Occurrence":  normalize(get_importance(mean_shap)),          # Stage 1, from part 3
    "M1_Binary":   normalize(get_importance(mean_shap_m1)),
    "M2_Late7":    normalize(get_importance(mean_shap_m2)),
    "M3_Regress":  normalize(get_importance(mean_shap_m3)),
    "M4_Cox":      normalize(get_importance(cox_coefs, "Feature", "Coef_abs")),
    "M4b_Cox_FW":  normalize(get_importance(cox_fw_coefs, "Feature", "Coef_abs")),
}

# Features in the top 15 of at least one model
all_features = sorted(set().union(*[imp.sort_values(ascending=False).head(15).index
                                    for imp in importances.values()]))

importance_table = pd.DataFrame({name: [imp.get(f, 0) for f in all_features]
                                 for name, imp in importances.items()},
                                index=all_features).sort_values("Occurrence")
display(importance_table.round(3))
importance_table.to_csv("shap_importance_all_models.csv")


# %% [importance_figures]
# ============================================================
# Figure: how each model ranks the features
#
# Importance is normalized to 0-1 within each model, so the bars compare the ranking
# of features inside a model rather than their magnitude across models. For the tree
# models the measure is the mean absolute SHAP value; for the Cox models it is the
# absolute coefficient, which measures the effect per unit rather than the realized
# contribution, so the two are not comparable in magnitude.
# ============================================================
import matplotlib.patches as mpatches

N_TOP = 15                      # features to show in the main figure


def clean_name(f):
    return (f.replace("LastNoShowDateCategory_", "History: ")
             .replace("LeadTimeRange_", "LT: ")
             .replace("ScheduledShift_", "Shift: ")
             .replace("Type_Procedure_", "Proc: ")
             .replace("Season_", "Season: "))


models = [
    ("Occurrence",  "Occurrence (Stage 1)",       "#1a2e4a"),
    ("M1_Binary",   "M1: Binary",                 "#2e6da4"),
    ("M2_Late7",    "M2: Multiclass (Late 7)",    "#4a90c4"),
    ("M3_Regress",  "M3: Regression",             "#7ab3d4"),
    ("M4_Cox",      "M4: Cox PH",                 "#aacce4"),
    ("M4b_Cox_FW",  "M4b: Cox PH + final week",   "#d0e3f0"),
]


def importance_figure(table, filename, title=None):
    n_feat, n_models = len(table), len(models)
    y_pos = np.arange(n_feat)
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(11, max(5, n_feat * 0.42)))
    for i, (col, label, color) in enumerate(models):
        ax.barh(y_pos + (i - (n_models - 1) / 2) * width, table[col].values,
                height=width, label=label, color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([clean_name(f) for f in table.index], fontsize=9)
    ax.set_xlabel("Normalized importance (0 to 1 within each model)", fontsize=10)
    ax.set_xlim(0, 1.05)
    if title:
        ax.set_title(title, fontsize=11)
    ax.grid(False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(handles=[mpatches.Patch(color=c, label=l) for _, l, c in models],
              loc="lower right", fontsize=8.5, frameon=False)

    plt.tight_layout()
    plt.savefig(f"{filename}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(f"{filename}.pdf", bbox_inches="tight", facecolor="white")
    plt.show()


# ── Main figure: the features that matter most in any model ────────────────
top = importance_table.max(axis=1).nlargest(N_TOP).index
importance_figure(importance_table.loc[top].sort_values("Occurrence"),
                  "Fig_Feature_Importance_Top")
print(f"The {N_TOP} features with the highest normalized importance in any model.")

# ── Appendix figure: every feature ─────────────────────────────────────────
importance_figure(importance_table, "Fig_SHAP_AllModels_Comparison",
                  title=f"All {len(importance_table)} features")

# ── Table: the five leading features per model ──────────
leaders = pd.DataFrame({
    label: [clean_name(f) for f in importance_table[col].nlargest(5).index]
    for col, label, _ in models}, index=[str(i + 1) for i in range(5)])

print("\nLEADING FEATURES BY MODEL")
print("=" * 90)
display(leaders)
leaders.to_excel("Table_Leading_Features.xlsx")

# ── What separates occurrence from timing ──────────────────────────────────
families = {
    "Lead time": "LeadTimeRange_",
    "History": "LastNoShowDateCategory_",
    "Procedure": "Type_Procedure_",
    "Season": "Season_",
    "Shift": "ScheduledShift_",
}
family = pd.DataFrame({
    name: importance_table.loc[[f for f in importance_table.index if f.startswith(prefix)]].sum()
    for name, prefix in families.items()}).T

print("\nSHARE OF TOTAL NORMALIZED IMPORTANCE, BY FEATURE FAMILY (%)")
print("=" * 90)
display((family / family.sum() * 100).round(1))


# %% [tree_model_importance]
# ============================================================
# Feature importance of the tree models (0 to 1 within each model)
#
# The comparison uses the mean absolute SHAP value of the four tree models:
# Stage 1 (occurrence), M1, M2 (Late 7 class) and M3 (predicted TFC).
# The Cox models are left out: an absolute coefficient measures the effect per unit,
# not the realized contribution, so it inflates rare categories and is not
# comparable with SHAP values. Their final-week effects are reported in Table 8.
# ============================================================
full_table = pd.DataFrame({
    "Occurrence": get_importance(mean_shap),
    "M1_Binary":  get_importance(mean_shap_m1),
    "M2_Late7":   get_importance(mean_shap_m2),
    "M3_Regress": get_importance(mean_shap_m3),
}).fillna(0)

# Share of the total mean |SHAP| by feature family, over all features
family = pd.DataFrame({
    name: full_table.loc[[f for f in full_table.index if f.startswith(prefix)]].sum()
    for name, prefix in families.items()}).T
print("SHARE OF TOTAL MEAN |SHAP|, BY FEATURE FAMILY (%), ALL FEATURES")
print("=" * 70)
display((family / family.sum() * 100).round(1))

# Normalized importance; the figure shows the features in the top 6 of at least one model
norm_table = full_table / full_table.max()
N_PER_MODEL = 6
top = sorted(set().union(*[norm_table[c].nlargest(N_PER_MODEL).index
                           for c in norm_table.columns]))

models = [
    ("Occurrence", "Occurrence (Stage 1)",    "#1a2e4a"),
    ("M1_Binary",  "M1: Binary",              "#2e6da4"),
    ("M2_Late7",   "M2: Multiclass (Late 7)", "#4a90c4"),
    ("M3_Regress", "M3: Regression",          "#9cc3df"),
]
importance_figure(norm_table.loc[top].sort_values("Occurrence"), "Fig_Feature_Importance_Top")
norm_table.round(3).to_csv("shap_importance_tree_models.csv")


# %% [importance_by_family]
# ============================================================
# Figure 7: share of the total mean |SHAP| by feature family, one panel per model,
# with 95% CIs from a patient-clustered bootstrap, and the direction of each feature.
# m2_stage2, m3_stage2, X_va2, shap_class, families).
# Shares sum to 100% within each model. The bootstrap resamples patients among the explained
# validation appointments; the models are not refitted.
# Direction: mean signed SHAP value among the appointments in which a category is present.
# For the occurrence model, M1 and M2 a positive value raises the predicted risk; for M3 it
# lengthens the predicted TFC, so it lowers the risk of a late cancellation.
# ============================================================
import shap
import matplotlib.pyplot as plt

N_BOOT_SHAP = 200
rng_s = np.random.default_rng(11)

FAMILY_ORDER = ["Lead time", "Season", "Procedure", "Shift", "History"]
FAMILY_LABELS = {"Lead time": "Lead time", "Season": "Season", "Procedure": "Procedure type",
                 "Shift": "Scheduled shift", "History": "Last NS category"}
FAMILY_COLORS = {"Lead time": "#2a78d6", "Season": "#eda100", "Procedure": "#1baf7a",
                 "Shift": "#8a5cc2", "History": "#d6452a"}
PANELS = [("Occurrence", "Occurrence (Stage 1)"), ("M1_Binary", "M1: binary"),
          ("M2_Late7", "M2: Late 7 class"), ("M3_Regress", "M3: regression")]

# Signed SHAP values and the matching design matrices
shap_sets = {
    "Occurrence": (np.asarray(shap.TreeExplainer(best_xgb).shap_values(X_valid)), X_valid),
    "M1_Binary": (np.asarray(shap.TreeExplainer(m1_stage2).shap_values(X_va2)), X_va2),
    "M2_Late7": (np.asarray(shap_class(shap.TreeExplainer(m2_stage2).shap_values(X_va2), 1)), X_va2),
    "M3_Regress": (np.asarray(shap.TreeExplainer(m3_stage2).shap_values(X_va2)), X_va2),
}


def family_of(col):
    for name, prefix in families.items():
        if col.startswith(prefix):
            return name
    return None


def family_shares(abs_mean, columns):
    s = pd.Series(abs_mean, index=columns)
    fam = s.groupby([family_of(c) for c in columns]).sum()
    return (fam / fam.sum() * 100).reindex(FAMILY_ORDER).fillna(0)


share_rows, direction_rows = [], []
for model, (sv, X) in shap_sets.items():
    cols = list(X.columns)
    point = family_shares(np.abs(sv).mean(axis=0), cols)
    # Patient-clustered bootstrap of the family shares
    pats = preprocessed_df.loc[X.index, "patient_key"].to_numpy()
    groups = pd.Series(np.arange(len(X))).groupby(pats).indices
    keys = np.array(list(groups))
    boots = []
    for _ in range(N_BOOT_SHAP):
        rows = np.concatenate([groups[k] for k in rng_s.choice(keys, len(keys), replace=True)])
        boots.append(family_shares(np.abs(sv[rows]).mean(axis=0), cols))
    boots = pd.DataFrame(boots)
    for f in FAMILY_ORDER:
        share_rows.append({"model": model, "family": f, "share": point[f],
                           "lo": boots[f].quantile(0.025), "hi": boots[f].quantile(0.975)})
    # Direction of each category: mean signed SHAP where the category is present
    Xv = X.to_numpy(dtype=float)
    for j, c in enumerate(cols):
        present = Xv[:, j] == 1
        if present.sum() >= 30:
            direction_rows.append({"model": model, "feature": c, "family": family_of(c),
                                   "mean_abs_shap": np.abs(sv[:, j]).mean(),
                                   "mean_shap_when_present": sv[present, j].mean(),
                                   "share_present_pct": 100 * present.mean()})

shares = pd.DataFrame(share_rows)
direction = pd.DataFrame(direction_rows)

# ── Figure ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
y = np.arange(len(FAMILY_ORDER))
for ax, (model, title) in zip(axes, PANELS):
    d = shares[shares["model"] == model].set_index("family").loc[FAMILY_ORDER]
    ax.barh(y, d["share"], color=[FAMILY_COLORS[f] for f in FAMILY_ORDER], height=0.65)
    ax.errorbar(d["share"], y, xerr=[d["share"] - d["lo"], d["hi"] - d["share"]],
                fmt="none", ecolor="#333333", elinewidth=1, capsize=3)
    for yi, (v, hi) in enumerate(zip(d["share"], d["hi"])):
        ax.text(hi + 1.5, yi, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 85)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("Share of total mean |SHAP| (%)", fontsize=9)
    ax.grid(False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_yticks(y)
axes[0].set_yticklabels([FAMILY_LABELS[f] for f in FAMILY_ORDER], fontsize=9)
axes[0].invert_yaxis()
plt.tight_layout()
plt.savefig("Fig_Feature_Importance_Top.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.savefig("Fig_Feature_Importance_Top.pdf", bbox_inches="tight", facecolor="white")
plt.show()

# ── Tables ────────────────────────────────────────────────────────────────
shares["cell"] = [f"{r.share:.1f} [{r.lo:.1f}, {r.hi:.1f}]" for r in shares.itertuples()]
print("Share of total mean |SHAP| by family (%), 95% CI from a patient-clustered bootstrap")
display(shares.pivot(index="family", columns="model", values="cell").loc[FAMILY_ORDER]
        [[p for p, _ in PANELS]])

print("\nFive leading features per model, with the direction of their effect")
lead = (direction.sort_values("mean_abs_shap", ascending=False).groupby("model").head(5)
        .assign(direction=lambda d: np.where(d["mean_shap_when_present"] > 0, "+", "-")))
display(lead[["model", "feature", "mean_abs_shap", "mean_shap_when_present", "direction",
              "share_present_pct"]].round(3).sort_values(["model", "mean_abs_shap"],
                                                           ascending=[True, False]))

print("\nDirection by category within each family (mean signed SHAP when present)")
display(direction.pivot_table(index=["family", "feature"], columns="model",
                              values="mean_shap_when_present").round(3))

shares.to_csv("shap_family_shares_ci.csv", index=False)
direction.to_csv("shap_direction_by_category.csv", index=False)
