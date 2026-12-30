"""
Validation of the models trained on the information available at the cut-off date.

Question: do the results hold when the models are trained only on what was known on the
cut-off date (2022-06-12), instead of on the final outcome of every training booking?

Configurations, all evaluated on the same validation bookings (12 June to 31 July 2022):
  O  original : bookings 1 Jan to 11 Jun 2022, final outcomes (reproduces the paper)
  A  frozen   : same bookings, information up to the cut-off only
  B  frozen_1y: bookings 12 Jun 2021 to 11 Jun 2022, information up to the cut-off only
  D  final_1y : bookings of B with final outcomes (separates the longer window from the freeze)

Freezing rule
  Cox models : a booking still open on the cut-off date is censored on that date.
  Classifiers: only bookings whose exam date precedes the cut-off are used. The rule depends on
               the booking date and the LT only, never on the outcome, so it adds no outcome bias.
Needs the results of run.py (step models) in the output folder.
Usage: python cutoff_validation.py --out results --labels config/labels_synthetic.json
"""
import argparse, json, os, time, traceback, warnings
import numpy as np, pandas as pd, joblib
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer
from xgboost import XGBClassifier, XGBRegressor
warnings.filterwarnings("ignore")

import framework

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True, help="output folder of run.py")
parser.add_argument("--labels", help="not used here, accepted for a uniform command line")
RUN = os.path.abspath(parser.parse_args().out)
OUT = os.path.join(RUN, "cutoff_validation")
os.makedirs(OUT, exist_ok=True)
LT_COL = "DaysFromOrderDateToScheduledDate"
COL = "P(Late_7 | Cancel_before_appt)"
PEN = 0.001
def log(*a):
    print(time.strftime("%T"), *a, flush=True)

# ---------------------------------------------------------------- functions of the main run
MIN_LEN = 0.25


def load_functions():
    for name in ["ttc_and_tfc", "design_matrix", "survival_targets", "survival_features", "clean_design_matrix",
                 "cox_functions", "cox_late_probabilities", "final_week_functions"]:
        # robust=False gives the same coefficients faster; only the standard errors differ
        framework.run_cell(globals(), name, lambda code: code.replace("robust=True", "robust=False"))


# ---------------------------------------------------------------- metrics
def slope(y, p):
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return LogisticRegression(C=1e6, max_iter=1000).fit(np.log(q / (1 - q)).reshape(-1, 1), y).coef_[0, 0]

def auc_fast(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def td_concordance(dur, evt, r0, r1, s):
    conc = tot = 0.0
    for i in np.where(evt == 1)[0]:
        t = dur[i]; risk = dur > t
        if not risk.any(): continue
        h = np.where(t >= s, r1, r0); hj = h[risk]
        conc += np.sum(h[i] > hj) + 0.5 * np.sum(h[i] == hj); tot += len(hj)
    return conc / tot

def paired_ci(y, p_new, p_old, pat, B=500, seed=100):
    rng = np.random.default_rng(seed)
    groups = list(pd.Series(np.arange(len(y))).groupby(np.asarray(pat)).indices.values())
    d = []
    for _ in range(B):
        rows = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        d.append(auc_fast(y[rows], p_new[rows]) - auc_fast(y[rows], p_old[rows]))
    return [round(float(v), 4) for v in (auc_fast(y, p_new) - auc_fast(y, p_old), *np.quantile(d, [.025, .975]))]

def main():
    load_functions()
    S = joblib.load(os.path.join(RUN, "prepared_data.pkl"))
    P, Xtr0, Xva, feats = S["preprocessed_df"], S["X_train"], S["X_valid"], S["features_list"]
    raw_xgb = joblib.load(os.path.join(RUN, "cancel_model_XGBoost_raw.pkl"))
    del S
    # The cut-off date is the day of the first validation booking (12 June 2022 in the paper)
    CUT = P.loc[Xva.index, "OrderDate"].min().normalize()
    model_feats = [f for f in feats if f != "Cancelled"]
    need = list(dict.fromkeys(model_feats + ["OrderDate", "Cancelled_Date", "Scheduled_Start_Date", "Cancelled",
                                             "Show/NoShow/Cancelled", LT_COL, "patient_key"]))
    P = add_ttc_and_tfc_targets(P[need])
    order = P["OrderDate"].dt.normalize()

    # Design matrix with the encoding of the main run; must equal the saved training matrix
    W = P[order.between(CUT - pd.Timedelta(days=365), pd.Timestamp("2022-07-31", tz="UTC"))]
    W = P.loc[W.index.union(Xtr0.index).union(Xva.index)]
    Xall = pd.get_dummies(W[model_feats].apply(lambda c: c.astype(str)), dtype="uint8").reindex(columns=Xtr0.columns, fill_value=0)
    same = (Xall.loc[Xtr0.index].to_numpy() == Xtr0.to_numpy()).all() and (Xall.loc[Xva.index].to_numpy() == Xva.to_numpy()).all()
    log("Design matrix identical to the main run:", bool(same)); assert same

    lt = pd.to_numeric(W[LT_COL], errors="coerce")
    exam_known = W["Scheduled_Start_Date"] < CUT
    canc_known = W["Cancelled"].eq(1) & (W["Cancelled_Date"] < CUT)
    pending = ~(exam_known | canc_known)

    # Data as known on the cut-off date: open bookings are censored on that date
    Wf = W.copy()
    Wf.loc[pending, "Cancelled"] = 0
    Wf.loc[pending, "Scheduled_Start_Date"] = CUT

    tr_o = Xtr0.index
    ordw = W["OrderDate"].dt.normalize()
    win1y = W.index[(ordw >= CUT - pd.Timedelta(days=365)) & (ordw < CUT) & lt.le(365)]
    log("Open on the cut-off date, % of training bookings:", round(pending[tr_o].mean() * 100, 1),
        "| one-year window:", round(pending[win1y].mean() * 100, 1),
        "| size of the one-year window relative to the original:", round(len(win1y) / len(tr_o), 2))
    log("LT > 7 cancellations usable by Stage 2 after freezing, relative to the original:",
        {k: round((W.loc[ix, "Cancelled"].eq(1) & lt[ix].gt(7) & exam_known[ix]).sum()
                  / (W.loc[tr_o, "Cancelled"].eq(1) & lt[tr_o].gt(7)).sum(), 2) for k, ix in (("A", tr_o), ("B", win1y))})
    configs = {"O": (tr_o, False), "A": (tr_o, True), "B": (win1y, True), "D": (win1y, False)}

    # Validation populations (final outcomes, identical for all configurations)
    va = Xva.index
    y1 = W.loc[va, "Cancelled"].eq(1).astype(int).to_numpy()
    def stage2(idx):
        v = W.loc[idx]
        return idx[(v["Cancelled"].eq(1) & v["TFC_days"].ge(0) & v["TTC_days"].gt(0) & v["TTC_days"].le(365) & v[LT_COL].gt(7)).to_numpy()]
    va2 = stage2(va)
    tfc2 = W.loc[va2, "TFC_days"].to_numpy(float); y2 = (tfc2 <= 7).astype(int)
    pat1, pat2 = W.loc[va, "patient_key"].to_numpy(), W.loc[va2, "patient_key"].to_numpy()
    bins2 = pd.cut(lt[va2], [7, 14, 30, 60, 90, 365], labels=["8-14", "15-30", "31-60", "61-90", "91-365"]).astype(str).to_numpy()
    sva = va[lt[va].ge(1).to_numpy()]
    surv_va = build_survival_targets_ttc(W.loc[sva])
    dur, evt = surv_va["duration_days"].to_numpy(float), surv_va["event"].to_numpy(int)
    s_fw = lt[surv_va.index].to_numpy(float) - 7.5

    PAR = dict(tree_method="hist", max_depth=3, n_estimators=200, learning_rate=0.05,
               subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=2)
    raw_xgb.set_params(n_jobs=2)
    scores, res = {}, {}

    for name, (idx, frozen) in configs.items():
        t0 = time.time()
        use = idx[exam_known[idx].to_numpy()] if frozen else idx
        s = {}
        # Stage 1
        y = W.loc[use, "Cancelled"].astype(int).to_numpy()
        m = CalibratedClassifierCV(clone(raw_xgb), cv=3, method="sigmoid").fit(Xall.loc[use], y)
        s["Stage1"] = m.predict_proba(Xva)[:, 1]
        # Stage 2
        t2 = stage2(use); X2 = Xall.loc[t2]
        tfc, ttc = W.loc[t2, "TFC_days"].to_numpy(float), W.loc[t2, "TTC_days"].to_numpy(float)
        yb = (tfc <= 7).astype(int); pr = yb.mean()
        s["M1"] = XGBClassifier(objective="binary:logistic", eval_metric="auc", min_child_weight=1, reg_lambda=1.5,
                                scale_pos_weight=(1 - pr) / pr, **PAR).fit(X2, yb).predict_proba(Xva.loc[va2])[:, 1]
        ymc = np.where(tfc <= 7, 1, np.where(ttc <= 21, 0, 2))
        s["M2"] = XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **PAR).fit(X2, ymc).predict_proba(Xva.loc[va2])[:, 1]
        tfc_hat = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **PAR).fit(X2, tfc).predict(Xva.loc[va2])
        s["M3"] = -tfc_hat
        sp = make_pipeline(SplineTransformer(n_knots=6, degree=3, include_bias=False), LogisticRegression(max_iter=2000))
        f = lambda ix: np.log1p(lt[ix].to_numpy(float)).reshape(-1, 1)
        s["LT_spline"] = sp.fit(f(t2), yb).predict_proba(f(va2))[:, 1]
        log(name, "classifiers done", round(time.time() - t0), "s")

        # Survival models
        base = Wf if frozen else W
        tr_s = idx[lt[idx].ge(1).to_numpy()]
        t0 = time.time()
        D = base.loc[tr_s.union(sva)]
        D = pd.concat([base.loc[tr_s], W.loc[sva]])           # validation rows keep their real outcomes
        cb = train_cox_ttc_survival_robust(D, model_feats, tr_s, sva, penalizer=PEN, min_prevalence=10)
        p4 = predict_late7_probs_from_cox(cb, W, model_feats, sva)
        s["M4"] = p4.reindex(va2)[COL].to_numpy()
        log(name, "M4 done", round(time.time() - t0), "s")
        t0 = time.time()
        fw = train_cox_final_week(D, model_feats, tr_s, penalizer=PEN)
        p4b = predict_late7_probs_final_week(fw, W, model_feats, sva)
        s["M4b"] = p4b.reindex(va2)[COL].to_numpy()
        ctv = fw["model"]
        Xd = make_design(W.loc[surv_va.index], model_feats).reindex(columns=fw["feature_columns"], fill_value=0)
        X0, X1 = Xd.copy(), Xd.copy(); X0["final_week"], X1["final_week"] = 0, 1
        for ic in fw["interaction_columns"]:
            X0[ic] = 0; X1[ic] = Xd[ic.replace("_x_FW", "")]
        r0 = ctv.predict_partial_hazard(X0[ctv.params_.index]).to_numpy().ravel()
        r1 = ctv.predict_partial_hazard(X1[ctv.params_.index]).to_numpy().ravel()
        log(name, "M4b done", round(time.time() - t0), "s")

        out = {"Stage1": {"AUROC": roc_auc_score(y1, s["Stage1"]), "gap": s["Stage1"].mean() - y1.mean(), "Brier": brier_score_loss(y1, s["Stage1"])}}
        for k in ["M1", "M2", "M3", "LT_spline", "M4", "M4b"]:
            p = s[k]; out[k] = {"AUROC": roc_auc_score(y2, p)}
            if k != "M3":
                out[k].update(gap=p.mean() - y2.mean(), slope=slope(y2, p), Brier=brier_score_loss(y2, p),
                              gap_by_LT={b: round(float(p[bins2 == b].mean() - y2[bins2 == b].mean()), 3) for b in ["8-14", "15-30", "31-60", "61-90", "91-365"]},
                              auc_91plus=roc_auc_score(y2[bins2 == "91-365"], p[bins2 == "91-365"]))
        out["M3"].update(RMSE=float(np.sqrt(np.mean((tfc_hat - tfc2) ** 2))), MAE=float(np.mean(np.abs(tfc_hat - tfc2))))
        r4 = cb["model"].predict_partial_hazard(make_design(W.loc[surv_va.index], model_feats).reindex(columns=cb["feature_columns"], fill_value=0)).to_numpy().ravel()
        out["M4"]["C"] = td_concordance(dur, evt, r4, r4, s_fw); out["M4b"]["C"] = td_concordance(dur, evt, r0, r1, s_fw)
        par = ctv.params_
        out["M4b"]["HR_final_week_by_LT"] = {ic.replace("LeadTimeRange_", "").replace("_x_FW", ""): round(float(np.exp(par["final_week"] + par[ic])), 1) for ic in fw["interaction_columns"]}
        out["M4b"]["HR_final_week_reference"] = round(float(np.exp(par["final_week"])), 1)
        out["last_event_day"] = float(ctv.baseline_cumulative_hazard_.index.max())
        if name != "O":
            for k in ["M1", "M2", "M3", "LT_spline", "M4", "M4b"]:
                out[k]["dAUROC_vs_O"] = paired_ci(y2, s[k], scores["O"][k], pat2)
            out["Stage1"]["dAUROC_vs_O"] = paired_ci(y1, s["Stage1"], scores["O"]["Stage1"], pat1)
        scores[name], res[name] = s, out
        json.dump(res, open(os.path.join(OUT, "cutoff_validation.json"), "w"), indent=1, default=float)
        log(name, json.dumps(out, default=lambda v: round(float(v), 4)))

if __name__ == "__main__":
    main()
