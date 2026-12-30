"""Simulation with models trained only on the information available at the cut-off date.

Question: do the operational conclusions hold when every model that a policy uses is trained
only on what was known on 12 June 2022, when the validation period starts?

Only the probabilities used by the policies change. The recorded schedule, the capacity, the
reserve for short-notice bookings, the scheduling rule, the outcome generator and the random
draws are those of the main run, so any difference comes from the training information.
S0 and SF use no prediction, so their results do not change.

Configurations
  O  main training set and final outcomes. Used as a test: it must reproduce the main runs.
  B  bookings of the year before the cut-off, with the information known on that date.
     Cox model: a booking still open on the cut-off date is censored on that date.
     Classifiers: only bookings whose exam date precedes the cut-off are used.
     No-show rate of the policies: exams before the cut-off only.

Needs the results of run.py (steps models and simulation) in the output folder.
Usage
  python cutoff_simulation.py --out results --labels config/labels_synthetic.json
  python cutoff_simulation.py ... --config O        the test
"""
import argparse, ast, glob, json, os, subprocess, sys, time, traceback

import framework

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True, help="output folder of run.py")
parser.add_argument("--labels", required=True)
parser.add_argument("--config", choices=["O", "B"], default="B")
parser.add_argument("--workers", type=int, default=4)
parser.add_argument("--limit-runs", type=int, default=None)
parser.add_argument("--task", nargs="*", default=["launch"], help=argparse.SUPPRESS)
ARGS = parser.parse_args()
SRC = os.path.abspath(ARGS.out)
LABELS = framework.load_labels(ARGS.labels)
HERE = os.path.join(SRC, "cutoff_simulation")
os.makedirs(HERE, exist_ok=True)
N_WORKERS = ARGS.workers
CURVE_SEEDS = [2026, 2027, 2028, 2029, 2030]
EXTRA_SEEDS = [2031, 2032, 2033, 2034, 2035]
T0 = time.time()


def full_plan(config):
    """(scenario, threshold, seed) of every run, in order of importance."""
    if config == "O":
        return [(s, 0.15, 2026) for s in ["S5", "S1", "S2", "S3", "SLT", "S2LT"]]
    everyone = ["S4", "S5", "S1", "S2", "S3", "S2LT", "SLT"]
    plan = [(s, 0.15, seed) for seed in CURVE_SEEDS for s in everyone]
    curve = ["S5", "S2", "S2LT", "SLT"]
    pairs = [(seed, thr) for seed in CURVE_SEEDS for thr in [0.20, 0.25, 0.10, 0.30, 0.35]]
    for i, (seed, thr) in enumerate(pairs):       # rotated, so the slow S5 runs are shared by the processes
        plan += [(s, thr, seed) for s in curve[i % 4:] + curve[:i % 4]]
    plan += [(s, 0.15, seed) for seed in EXTRA_SEEDS for s in everyone]
    return plan


def make_plan(config):
    return full_plan(config)[:ARGS.limit_runs]


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_json(path, d):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, default=float)
    os.replace(path + ".tmp", path)


def stay_awake():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


# ── Setup: the cells of the main run ─────────────────────────────────────────────
def run_cell(name, edit=None):
    print(f"\n@@@ {name}, {(time.time() - T0) / 60:.1f} min", flush=True)
    framework.run_cell(globals(), name, edit)


def defs_only(names):
    """Keep the functions and the listed assignments of a cell."""
    def f(s):
        t = ast.parse(s)
        t.body = [n for n in t.body if isinstance(n, ast.FunctionDef)
                  or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in names)]
        return t
    return f


def generator_edit(s):
    """The m4b alternative of the generator is not used (TIMING_GENERATOR = 'empirical')."""
    assert 'TIMING_GENERATOR = "empirical"' in s
    s = s.split("# Checks\nfor d in")[0]
    for old, new in [('if "cox_fw_lt" not in globals():', "if False:"),
                     ("TTC_CDF = build_ttc_cdf_table(cox_fw_lt)", "TTC_CDF = {}")]:
        assert s.count(old) == 1, f"text not found once: {old}"
        s = s.replace(old, new)
    return s


def setup():
    """Rebuild the simulation of the main run, with its models and generator."""
    import warnings
    warnings.filterwarnings("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from xgboost import XGBClassifier
    globals().update(np=np, pd=pd, joblib=joblib, display=print, XGBClassifier=XGBClassifier,
                     roc_auc_score=roc_auc_score, brier_score_loss=brier_score_loss,
                     limit_runs=lambda runs: runs, LT_COL="DaysFromOrderDateToScheduledDate",
                     LT_DAYS_COL="DaysFromOrderDateToScheduledDate", STRUCTURAL_LT_DAYS=7)
    globals().update(joblib.load(os.path.join(SRC, "prepared_data.pkl")))
    globals()["winner_model"] = joblib.load(os.path.join(SRC, "cancel_model_XGBoost_calibrated.pkl"))
    assert {"Scheduled_Start_Date_exact", "OrderDate_exact",
            "Cancelled_Date_exact"} <= set(preprocessed_df.columns)

    run_cell("ttc_and_tfc")
    run_cell("timing_table")
    run_cell("design_matrix")
    run_cell("survival_targets")
    run_cell("survival_features")
    run_cell("clean_design_matrix")
    run_cell("final_week_functions")
    df_all = preprocessed_df_ttc.copy()
    for c in ["TFC_days", "TTC_days", LT_COL, "Cancelled"]:
        df_all[c] = pd.to_numeric(df_all[c], errors="coerce")
    globals().update(df_all=df_all, train_idx=X_train.index, valid_idx=X_valid.index)
    run_cell("stage2_population")
    run_cell("stage2_parameters")
    run_cell("m2", lambda s: s.split("p_mc_va    =")[0])

    for name in ["step_01_scenarios", "step_03_historical_outcomes", "step_04_cancellation_probabilities",
                 "step_05_attendance_model", "step_06_arrival_probabilities", "step_08_changed_lead_time",
                 "step_09_population", "step_09a_scanners", "step_09b_durations", "step_09c_multi_region",
                 "step_10_capacity"]:
        run_cell(name)
    run_cell("step_10b_survival_inputs", defs_only({"M4B_SCENARIOS", "M4B_HELD_SCENARIOS", "LT_GROUPS",
                                         "LT_GROUP_INDEX", "APPT_POS"}))
    run_cell("step_10c_clinical_needs")
    run_cell("step_11_overload_risk")
    run_cell("step_12_outcome_generator", generator_edit)
    run_cell("step_12a_changed_lead_time")
    for name in ["step_13_initial_schedule", "step_13b_reserve", "step_14_event_queue",
                 "step_15_schedule_functions", "step_16_find_slot", "step_17_apply_move",
                 "step_18_evaluation", "step_19_run_scenario", "step_26a_definitions"]:
        run_cell(name)
    run_cell("step_26d_s2lt_policy")


def structural_late7(p_late7, lt_days):
    return np.where(np.asarray(lt_days, dtype=float) <= STRUCTURAL_LT_DAYS, 1.0,
                    np.asarray(p_late7, dtype=float))


def population_key():
    """Identifies the simulation population, so that inputs and runs cannot be mixed."""
    a = appointments_df
    values = pd.util.hash_pandas_object(a[["appt_id", "OrderDate", "Scheduled_Start_Date"]], index=False)
    return [len(a), int(values.to_numpy().sum())]


POLICY_COLUMNS = [f"p_arrival_{s}{x}" for s in ["S1", "S2", "S3"]
                  for x in ["", "_lt_1_7", "_lt_8_21", "_lt_22_60"]]


# ── Models and policy probabilities of one configuration ─────────────────────────
def policy_inputs(config):
    from sklearn.base import clone
    from sklearn.calibration import CalibratedClassifierCV
    P = df_all
    # The cut-off date is the day of the first validation booking (12 June 2022 in the paper)
    cut = P.loc[X_valid.index, "OrderDate"].min().normalize()
    lt = P[LT_COL]
    exam_known = P["Scheduled_Start_Date"] < cut
    at_cutoff = config == "B"
    if at_cutoff:
        day = P["OrderDate"].dt.normalize()
        idx = P.index[(day >= cut - pd.Timedelta(days=365)) & (day < cut) & lt.le(365)].sort_values()
        use = idx[exam_known[idx].to_numpy()]              # bookings for the classifiers
    else:
        idx = use = X_train.index
    model_feats = [f for f in features_list if f != "Cancelled"]
    design = lambda d: make_design(d, features_list).reindex(columns=list(X_train.columns), fill_value=0)
    X_use = design(preprocessed_df.loc[use])
    if not at_cutoff:
        assert (X_use.to_numpy() == X_train.to_numpy()).all(), "the design matrix differs from the main run"

    # Stage 1, the late-cancellation model M2 and the attendance model of S1
    raw = joblib.load(os.path.join(SRC, "cancel_model_XGBoost_raw.pkl"))
    stage1 = CalibratedClassifierCV(clone(raw), cv=3, method="sigmoid").fit(
        X_use, P.loc[use, "Cancelled"].astype(int).to_numpy())
    late = make_cancel_subset(P, use)
    m2 = XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **STAGE2_PARAMS)
    m2.fit(design(preprocessed_df.loc[late.index]),
           np.array([assign_3class(t, tc) for t, tc in zip(late["TFC_days"], late["TTC_days"])]))
    mask = simulation_data.index.isin(use)
    show = clone(show_clf).fit(X_show_all[mask], y_show_all[mask])
    print(config, "classifiers trained", flush=True)

    # LT-only references of SLT and S2LT
    known = P.loc[use]
    ok = known[LT_COL].notna()
    s2 = known["Cancelled"].eq(1) & known["TFC_days"].ge(0) & known["TTC_days"].gt(0) & known[LT_COL].gt(7)
    slt_cancel = _spline_logit(known.loc[ok, LT_COL].to_numpy(float), known.loc[ok, "Cancelled"].astype(int).to_numpy())
    slt_late = _spline_logit(known.loc[s2, LT_COL].to_numpy(float), (known.loc[s2, "TFC_days"] <= 7).astype(int).to_numpy())

    # No-show rate of the policies
    if at_cutoff:
        o = simulation_data.loc[simulation_data["Scheduled_Start_Date"] < cut, "actual_outcome"]
        ns = float(o.eq("NoShow").sum() / o.isin(["Show", "NoShow"]).sum())
    else:
        ns = float(NS_GIVEN_NOT_CANCELLED)

    # M4b
    D = P.loc[idx[lt[idx].ge(1).to_numpy()]].copy()
    if at_cutoff:
        pending = ~(D["Scheduled_Start_Date"].lt(cut) | (D["Cancelled"].eq(1) & D["Cancelled_Date"].lt(cut)))
        D.loc[pending, "Cancelled"] = 0
        D.loc[pending, "Scheduled_Start_Date"] = cut          # censored on the cut-off date
    bundle = train_cox_final_week(D, model_feats, D.index, penalizer=0.001)
    print(config, "M4b trained", flush=True)

    # Probabilities of every appointment of the simulation, at its own and at a changed LT
    def score(d):
        X = design(d)
        X_s = pd.get_dummies(d[show_cols].astype(str), columns=show_cols, dtype=float
                             ).reindex(columns=X_show_all.columns, fill_value=0.0)
        return stage1.predict_proba(X)[:, 1], m2.predict_proba(X)[:, 1], show.predict_proba(X_s)[:, 1]

    cols = {}
    for group, suffix in [(None, ""), ("1-7", "_lt_1_7"), ("8-21", "_lt_8_21"), ("22-60", "_lt_22_60")]:
        d = appointments_df if group is None else appointments_df.assign(LeadTimeRange=group)
        p_c, p_l, p_sh = score(d)
        if group is None:
            p_l = structural_late7(p_l, d[LT_COL])
            p_own = p_c
        elif group == "1-7":
            p_l = np.ones_like(p_l)
        cols["p_arrival_S1" + suffix] = np.clip(p_sh, 0, 1)
        cols["p_arrival_S2" + suffix] = np.clip((1 - p_c) * (1 - ns), 0, 1)
        cols["p_arrival_S3" + suffix] = np.clip(1 - p_c * p_l - (1 - p_c) * ns, 0, 1)

    r0, r1 = np.zeros((len(appointments_df), len(LT_GROUPS))), np.zeros((len(appointments_df), len(LT_GROUPS)))
    for g, k in LT_GROUP_INDEX.items():
        r0[:, k], r1[:, k] = m4b_relative_hazards(appointments_df, bundle, g)
    H = bundle["model"].baseline_cumulative_hazard_
    grid = np.log1p(SLT_GRID).reshape(-1, 1)
    p_c, p_l = slt_cancel.predict_proba(grid)[:, 1], slt_late.predict_proba(grid)[:, 1]
    p_l = np.where(SLT_GRID <= 7, 1.0, p_l)
    out = {"config": config, "population": population_key(), "columns": cols, "NS": ns,
           "M4B_R0": r0, "M4B_R1": r1, "M4B_T": H.index.to_numpy(float), "M4B_H": H.iloc[:, 0].to_numpy(float),
           "SLT_TABLE": np.clip(1 - p_c * p_l - (1 - p_c) * ns, 0, 1),
           "S2LT_TABLE": np.clip((1 - p_c) * (1 - ns), 0, 1)}

    # Checks: rates and metrics only
    va = X_valid.index
    y, p = P.loc[va, "Cancelled"].astype(int).to_numpy(), stage1.predict_proba(X_valid)[:, 1]
    a = appointments_df
    live = ((a["OrderDate"] >= SIM_START) & (a["original_LT"] > 21)).to_numpy()
    check = {"validation AUROC, Stage 1": roc_auc_score(y, p), "validation gap, Stage 1": p.mean() - y.mean(),
             "simulation requests with LT > 21 days, gap of Stage 1": p_own[live].mean()
             - a.loc[live, "actual_outcome"].eq("Cancelled").mean(),
             "no-show rate given not cancelled": ns, "last event day of M4b": float(H.index.max()),
             "final-week hazard ratio by LT": {
                 c.replace("LeadTimeRange_", "").replace("_x_FW", ""): float(np.exp(
                     bundle["model"].params_["final_week"] + bundle["model"].params_[c]))
                 for c in bundle["interaction_columns"]}}
    frozen = read_json(os.path.join(SRC, "cutoff_validation", "cutoff_validation.json")).get(config, {}).get("Stage1", {})
    if frozen:
        check["difference from cutoff_validation.py, AUROC"] = check["validation AUROC, Stage 1"] - frozen["AUROC"]
        check["difference from cutoff_validation.py, gap"] = check["validation gap, Stage 1"] - frozen["gap"]
        assert abs(check["difference from cutoff_validation.py, AUROC"]) < 0.002, "Stage 1 differs from cutoff_validation.py"
        assert abs(check["difference from cutoff_validation.py, gap"]) < 0.005, "Stage 1 differs from cutoff_validation.py"
    if not at_cutoff:
        check["largest difference from the probabilities of the main run"] = {
            c: float(np.abs(cols[c] - appointments_df[c].to_numpy(float)).max()) for c in POLICY_COLUMNS}
        check["largest difference from the SLT table of the main run"] = float(np.abs(out["SLT_TABLE"] - SLT_TABLE).max())
    return out, check


def prepare():
    setup()
    checks = {}
    for config in ["O", "B"]:
        out, checks[config] = policy_inputs(config)
        path = os.path.join(HERE, f"policy_inputs_{config}.pkl")
        joblib.dump(out, path + ".tmp", compress=1)
        os.replace(path + ".tmp", path)
        write_json(os.path.join(HERE, "model_checks.json"), checks)
        print(config, json.dumps(checks[config], indent=1, default=float), flush=True)


# ── Simulation runs ──────────────────────────────────────────────────────────────
def worker(config, k, n):
    status_file = os.path.join(HERE, f"status_{config}_{k}.json")
    write_json(status_file, {"state": "setup"})
    os.chdir(HERE)
    stay_awake()
    try:
        setup()
        inp = joblib.load(os.path.join(HERE, f"policy_inputs_{config}.pkl"))
        assert inp["population"] == population_key(), "the policy inputs belong to another population"
        G = globals()
        # The generator keeps p_cancel and its own tables; only the policy probabilities change
        for c in POLICY_COLUMNS:
            assert c in appointments_df.columns, c
            appointments_df[c] = inp["columns"][c]
        G.update({x: inp[x] for x in ["M4B_R0", "M4B_R1", "M4B_T", "M4B_H", "SLT_TABLE", "S2LT_TABLE"]})
        assert set(EMP_CANCEL_RATE) >= set(NS_BY_LT), "a lead-time group has no no-show rate"
        G["NS_GIVEN_NOT_CANCELLED"] = inp["NS"]

        # The run loop of STEP 26b, with the plan of this script
        run_cell("step_26b_settings")
        G.update(STEP26_CSV=f"runs_{config}_{k}.csv", ITT_CSV=f"itt_{config}_{k}.csv",
                 SHIFT_CSV=f"shifts_{config}_{k}.csv")
        for s, thr, seed in make_plan(config):
            add26("cut-off_" + config, s, "Models trained on the information at the cut-off" if config == "B"
                  else "Reproduction of a main run", threshold=thr, seed=seed)
        G["plan26"] = plan26[k::n]
        write_json(status_file, {"state": "running", "planned": len(G["plan26"]),
                                 "setup_minutes": round((time.time() - T0) / 60, 1)})
        run_cell("step_26b_run")
        write_json(status_file, {"state": "finished"})
    except BaseException as e:
        write_json(status_file, {"state": "error", "error": f"{type(e).__name__}: {e}"[:500],
                                 "trace": traceback.format_exc()[-1500:]})
        raise


# ── Comparison with the main results ─────────────────────────────────────────────
def measures(d, s0):
    d = d.copy()
    d["waiting"] = 100 * d["mean_LT_reduction_all_eligible"] / d["mean_original_LT_all_eligible"]
    d["overload"] = 100 * (d["actual_overload_slots"] / s0["actual_overload_slots"] - 1)
    d["actual_risk"] = 100 * d["actual_overload_rate_policy_slots"]
    d["predicted_risk"] = 100 * d["mean_predicted_overload"]
    d["on_prediction"] = 100 * d["overbooking_reschedules"] / d["eligible_requests"]
    return d


def first_crossing(d, target):
    """Waiting reduction where the curve of one seed first reaches the target overload change."""
    d = d.sort_values("threshold")
    x, y = d["overload"].to_numpy(), d["waiting"].to_numpy()
    for k in range(len(x) - 1):
        if (x[k] - target) * (x[k + 1] - target) <= 0 and x[k] != x[k + 1]:
            return y[k] + (target - x[k]) * (y[k + 1] - y[k]) / (x[k + 1] - x[k])
    return float("nan")


def main_runs():
    import pandas as pd
    a = pd.read_csv(os.path.join(SRC, "final_simulation_runs.csv"))
    b = pd.read_csv(os.path.join(SRC, "step26_runs.csv"))
    c = pd.read_csv(os.path.join(SRC, "s2lt_runs.csv"))
    a = a[(a["window"] == 90) & (a["reserve_mode"] == "buffer") & (a["buffer_q"].astype(str) == "0.75")
          & (a["lt_effect"] == 1.0) & (a["window_min_days"] == 7)]
    keep = [x for x in a.columns if x in b.columns and x in c.columns]
    m = pd.concat([a[keep], b.loc[b["block"].isin(["C_slt_curve", "D_seeds"]), keep],
                   c.loc[(c["scenario"] == "S2LT") & ~c["itt"].astype(bool), keep]])
    return m.drop_duplicates(["scenario", "threshold", "seed"])


def new_runs(config):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(HERE, f"runs_{config}_*.csv")))
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True) if files else None


def summary():
    """Cutoff_Simulation_Results.xlsx, from the runs finished so far."""
    import pandas as pd
    order = ["SF", "S1", "S2", "S2LT", "S3", "S4", "S5", "SLT"]
    sub = main_runs()
    s0 = sub[sub["scenario"] == "S0"].iloc[0]
    sub = measures(sub, s0)
    key = ["scenario", "threshold", "seed"]
    sheets = {}

    test = new_runs("O")
    if test is not None:
        t = measures(test, s0).merge(sub, on=key, suffixes=(" test", " main"))
        t = t[key + ["waiting main", "waiting test", "overload main", "overload test"]].copy()
        t["same"] = ((t["waiting main"] - t["waiting test"]).abs().lt(0.15)
                     & (t["overload main"] - t["overload test"]).abs().lt(0.5))
        sheets["Test"] = t
        print("\nTEST: the main runs reproduced with refitted models\n" + t.round(3).to_string(index=False))
        print("TEST " + ("PASSED" if t["same"].all() and len(t) >= len(make_plan("O")) else "NOT PASSED (or not finished)"))

    late = new_runs("B")
    if late is not None:
        late = measures(late, s0)
        both = late.merge(sub, on=key, suffixes=(" cut-off", " main"))     # the same seeds in both
        names = ["waiting", "overload", "on_prediction", "predicted_risk", "actual_risk"]
        columns = [f"{m} {v}" for m in names for v in ["main", "cut-off"]]
        g = both[both["threshold"] == 0.15].groupby("scenario")
        t = g[columns].mean()
        t.insert(0, "seeds", g.size())
        t = t.reindex([s for s in order if s in t.index])
        t.insert(3, "waiting difference", t["waiting cut-off"] - t["waiting main"])
        sf = sub[(sub["scenario"] == "SF") & (sub["threshold"] == 0.15)]
        t.loc["SF", ["seeds", "waiting main", "waiting cut-off", "overload main", "overload cut-off"]] = [
            sf["seed"].nunique()] + [sf["waiting"].mean()] * 2 + [sf["overload"].mean()] * 2
        t = t.reindex([s for s in order if s in t.index])
        sheets["Threshold 15%"] = t.reset_index()
        print("\nTHRESHOLD 15%: % change in waiting days and overloaded hours\n"
              + t[["seeds", "waiting main", "waiting cut-off", "waiting difference",
                   "overload main", "overload cut-off"]].round(2).to_string())
        c = both[both["seed"].isin(CURVE_SEEDS)]
        c = c.groupby(["scenario", "threshold"])[["waiting main", "waiting cut-off", "overload main",
                                                  "overload cut-off"]].mean().reset_index()
        sheets["Threshold curve"] = c
        rows = []
        for s in ["S2", "S2LT", "S5", "SLT"]:
            for seed in CURVE_SEEDS:
                d = both[(both["scenario"] == s) & (both["seed"] == seed)]
                if len(d) < 6:
                    continue
                rows.append({"scenario": s, "seed": seed, **{v: first_crossing(d[["threshold"]].assign(
                    waiting=d["waiting " + v], overload=d["overload " + v]), 0) for v in ["main", "cut-off"]}})
        if rows:
            e = pd.DataFrame(rows).groupby("scenario").agg(seeds=("seed", "size"), main=("main", "mean"),
                                                           **{"cut-off": ("cut-off", "mean")}).reset_index()
            sheets["Equal overload"] = e
            print("\nWAITING-DAY REDUCTION (%) AT THE OVERLOAD OF THE RECORDED SCHEDULE\n" + e.round(2).to_string(index=False))
    checks = read_json(os.path.join(HERE, "model_checks.json"))
    if checks:
        sheets["Model checks"] = pd.DataFrame([{"check": k, **{c: json.dumps(checks[c].get(k)) for c in checks}}
                                               for k in dict.fromkeys(k for c in checks for k in checks[c])])
    if sheets:
        path = os.path.join(HERE, "Cutoff_Simulation_Results.xlsx")
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as w:
                for name, t in sheets.items():
                    t.to_excel(w, sheet_name=name, index=False)
            print(f"\nSaved: {path}")
        except PermissionError:
            print("\nThe results file is open in Excel. Close it and run the script again.")


# ── Launcher ─────────────────────────────────────────────────────────────────────
def start(args, log_name, threads=None):
    env = dict(os.environ, PYTHONUTF8="1")
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    flags = 0x08000000 | 0x00004000 if sys.platform == "win32" else 0   # no window, below-normal priority
    with open(os.path.join(HERE, log_name), "a", encoding="utf-8") as f:
        return subprocess.Popen([sys.executable, "-u", "-X", "utf8", os.path.abspath(__file__), "--out", SRC,
                                 "--labels", os.path.abspath(ARGS.labels), "--workers", str(N_WORKERS)]
                                + (["--limit-runs", str(ARGS.limit_runs)] if ARGS.limit_runs else [])
                                + ["--task"] + args, cwd=HERE,
                                env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=flags)


def say(text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(os.path.join(HERE, "launcher_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait(processes, progress):
    last = None
    try:
        while any(p.poll() is None for p in processes):
            now = progress()
            if now != last:
                say("   " + now)
                last = now
            for _ in range(60):
                if all(p.poll() is not None for p in processes):
                    break
                time.sleep(1)
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()
        raise SystemExit("\nStopped. Finished runs are kept; start again to continue.")


def finished_runs(config):
    n = 0
    for p in glob.glob(os.path.join(HERE, f"runs_{config}_*.csv")):
        with open(p, encoding="utf-8") as f:
            n += max(0, sum(1 for _ in f) - 1)
    return n


def launch(config):
    stay_awake()
    if not all(os.path.exists(os.path.join(HERE, f"policy_inputs_{c}.pkl")) for c in "OB"):
        say("Training the models of both configurations")
        p = start(["prepare"], "prepare_log.txt")
        wait([p], lambda: "training")
        if p.returncode != 0:
            raise SystemExit("The training stopped with an error. See prepare_log.txt")
    total = len(make_plan(config))
    say(f"Simulation, configuration {config}: {total} runs in {N_WORKERS} parallel processes")
    for k in range(N_WORKERS):
        write_json(os.path.join(HERE, f"status_{config}_{k}.json"), {"state": "starting"})
    processes = []
    for k in range(N_WORKERS):
        processes.append(start(["worker", config, str(k), str(N_WORKERS)], f"log_{config}_{k}.txt", threads=2))
        time.sleep(5)
    states = lambda: [read_json(os.path.join(HERE, f"status_{config}_{k}.json")).get("state", "?") for k in range(N_WORKERS)]
    wait(processes, lambda: f"{finished_runs(config)} of {total} runs finished, processes: " + ", ".join(states()))
    summary()
    if states() != ["finished"] * N_WORKERS:
        say("NOT every process finished. Start again to continue from the last finished run.")
        raise SystemExit(1)
    say(f"Finished: {finished_runs(config)} of {total} runs")


if __name__ == "__main__":
    task = ARGS.task
    if task[0] == "prepare":
        prepare()
    elif task[0] == "worker":
        worker(task[1], int(task[2]), int(task[3]))
    elif task[0] == "summary":
        summary()
    else:
        launch(ARGS.config)
