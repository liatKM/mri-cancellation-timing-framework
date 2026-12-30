"""Simulation runs: main results and sensitivity analyses.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [main_run]
results_df, logs, schedules, common_draws = run_all_scenarios(
    appointments_df=appointments_df, simulation_start="2023-01-01",
    process_days=90, followup_days=30, seed=2026)

comparison = display_scenario_comparison(results_df)
comparison.to_excel("Table_Simulation_Benefit_Risk.xlsx")

# Excel cannot store timezone-aware datetimes
export = results_df.copy()
for c in ["simulation_start", "request_end", "evaluation_end"]:
    export[c] = pd.to_datetime(export[c]).dt.tz_localize(None)
export.to_excel("simulation_results_by_scenario.xlsx", index=False)

print("\nBookings and committed minutes in a scanner-hour after a move:")
for code, log in logs.items():
    if len(log):
        print(f"  {code}: up to {log['active_bookings_after'].max()} bookings "
              f"(cap {MAX_BOOKINGS_PER_SLOT}) and "
              f"{log['committed_minutes_after'].max():.0f} committed minutes "
              f"(capacity {SCANNER_MINUTES_PER_HOUR})")

print("\nHistorical bookings displaced or left unplaced:")
display(results_df.set_index("Scenario")[
    ["displaced_historical_bookings", "unplaced_historical_bookings", "calendar_only_requests"]])


# %% [step_24_main_and_sensitivity]
# ============================================================
# STEP 24: main threshold analysis and sensitivity analyses, resumable
#
# Central design: buffer q75 for the free-minute search (part A); prediction-based moves
# (part B) checked against the short-notice demand still to arrive as a random load,
# from attended short-notice minutes in 2022. Central threshold 15%.
#
# Block 1  90-day window, seed 2026: benefit-risk curve over the overload threshold,
#          S1, S2, S3, S5 at every threshold, S4 at 15% and 25%,
#          S0 and SF once (they do not use the threshold).
# Block 2  30-day window, seed 2026, threshold 15%: sensitivity analyses
#          (reserve mode and buffer level; LT_EFFECT; earliest offered
#          slot WINDOW_MIN_DAYS).
# Block 3  90-day window, threshold 15%: four more seeds for the central results.
#
# Every finished run is appended to FINAL_CSV at once. If it stops, run the step
# again: finished runs are skipped. Expected total: about 9 hours.
# ============================================================
import os
import time

FINAL_CSV = "final_simulation_runs.csv"
CENTRAL = {"window": 90, "threshold": 0.15, "seed": 2026, "reserve_mode": "buffer",
           "buffer_q": 0.75, "lt_effect": 1.0, "window_min_days": 7}
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
CURVE_POLICIES = ["S1", "S2", "S3", "S5"]
EXTRA_SEEDS = [2027, 2028, 2029, 2030]
SEED_POLICIES = ["S0", "SF", "S1", "S2", "S3", "S5"]
SENS_POLICIES = ["S0", "SF", "S1", "S3", "S5"]
SENSITIVITIES = [
    ("30-day reference", {}),
    ("Reserve: preplaced (perfect foresight)", {"reserve_mode": "preplaced"}),
    ("Reserve: realtime (no reserve)", {"reserve_mode": "realtime"}),
    ("Buffer at the mean", {"buffer_q": "mean"}),
    ("Buffer at q90", {"buffer_q": 0.90}),
    ("LT effect 0.5", {"lt_effect": 0.5}),
    ("LT effect 0", {"lt_effect": 0.0}),
    ("Earliest offered slot 1 day", {"window_min_days": 1}),
    ("Earliest offered slot 3 days", {"window_min_days": 3}),
]
KEY_FIELDS = ["scenario", "window", "threshold", "seed", "reserve_mode", "buffer_q",
              "lt_effect", "window_min_days"]


def run_key(r):
    """Settings that change the result. S0 depends only on window and seed, SF ignores the threshold."""
    r = dict(r)
    if r["scenario"] == "S0":
        for f in ["threshold", "reserve_mode", "buffer_q", "lt_effect", "window_min_days"]:
            r[f] = CENTRAL[f]
    if r["scenario"] == "SF":
        r["threshold"] = CENTRAL["threshold"]
    return "|".join(str(r[f]) for f in KEY_FIELDS)


plan = []
def add(block, scenario, sensitivity="central", **changes):
    r = {**CENTRAL, **changes, "block": block, "scenario": scenario, "sensitivity": sensitivity}
    r["run_key"] = run_key(r)
    if r["run_key"] not in {p["run_key"] for p in plan}:
        plan.append(r)

for sc in ["S0", "SF"]:
    add("1_curve", sc)
for thr in THRESHOLDS:
    for sc in CURVE_POLICIES:
        add("1_curve", sc, threshold=thr)
for thr in [0.15, 0.25]:
    add("1_curve", "S4", threshold=thr)
for name, changes in SENSITIVITIES:
    for sc in SENS_POLICIES:
        add("2_sensitivity", sc, sensitivity=name, window=30, **changes)
for seed in EXTRA_SEEDS:
    for sc in SEED_POLICIES:
        add("3_seeds", sc, seed=seed)

# Block 4  90-day window: the threshold curve and S4 repeated for the extra seeds
for seed in EXTRA_SEEDS:
    for thr in THRESHOLDS:
        for sc in CURVE_POLICIES:
            add("4_curve_seeds", sc, threshold=thr, seed=seed)
    for thr in [0.15, 0.25]:
        add("4_curve_seeds", "S4", threshold=thr, seed=seed)

done = set(pd.read_csv(FINAL_CSV)["run_key"]) if os.path.exists(FINAL_CSV) else set()
todo = [r for r in plan if r["run_key"] not in done]
todo = limit_runs(todo)
print(f"Planned runs: {len(plan)} | already done: {len(plan) - len(todo)} | to run: {len(todo)}")

RESULT_FIELDS = ["eligible_requests", "successful_reschedules", "success_rate_eligible",
                 "capacity_fill_reschedules", "overbooking_reschedules",
                 "mean_original_LT_all_eligible", "mean_LT_reduction_all_eligible",
                 "median_LT_reduction_all_eligible", "mean_relative_LT_reduction_all_eligible",
                 "capacity_utilization_rate", "simulated_arrivals", "utilized_capacity_units",
                 "actual_overload_slots", "actual_overload_in_policy_slots",
                 "actual_overload_rate_policy_slots", "excess_arrivals_beyond_capacity",
                 "mean_predicted_overload", "same_day_shifts"]

draws_cache, current_buffer_q = {}, None
t_start = time.time()
try:
    for k, r in enumerate(todo, 1):
        # Settings of this run
        MAX_OVERLOAD_PROB = r["threshold"]
        RESERVE_MODE = r["reserve_mode"]
        LT_EFFECT = r["lt_effect"]
        WINDOW_MIN_DAYS = r["window_min_days"]
        if r["buffer_q"] != current_buffer_q:
            BUFFER_QUANTILE = r["buffer_q"]
            SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
            current_buffer_q = r["buffer_q"]
        if r["seed"] not in draws_cache:
            draws_cache[r["seed"]] = create_common_random_draws(appointments_df, seed=r["seed"])

        t0 = time.time()
        res, log, _ = run_scenario(appointments_df, r["scenario"], draws_cache[r["seed"]],
                                   simulation_start="2023-01-01",
                                   process_days=r["window"], followup_days=30)
        ob = log[log["placement_type"] == "overbook"] if len(log) else pd.DataFrame()
        true_ob = int((ob["committed_minutes_after"] > SCANNER_MINUTES_PER_HOUR).sum()) if len(ob) else 0

        row = {**{f: r[f] for f in ["block", "sensitivity", "run_key"] + KEY_FIELDS},
               **{f: res.get(f, np.nan) for f in RESULT_FIELDS},
               "into_reserve_moves": len(ob) - true_ob, "true_overbooking_moves": true_ob,
               "runtime_s": round(time.time() - t0)}
        if r["scenario"] == "S0" and pd.isna(row["capacity_utilization_rate"]):
            row["capacity_utilization_rate"] = res.get("baseline_capacity_utilization", np.nan)
        pd.DataFrame([row]).to_csv(FINAL_CSV, mode="a", index=False,
                                   header=not os.path.exists(FINAL_CSV))
        print(f"\n>>> [{k}/{len(todo)}] {r['block']} | {r['sensitivity']} | {r['scenario']} | "
              f"threshold {r['threshold']} | seed {r['seed']} | {row['runtime_s']} s | "
              f"elapsed {(time.time() - t_start) / 3600:.1f} h")
finally:
    # Always return to the central settings
    MAX_OVERLOAD_PROB = CENTRAL["threshold"]
    RESERVE_MODE = CENTRAL["reserve_mode"]
    LT_EFFECT = CENTRAL["lt_effect"]
    WINDOW_MIN_DAYS = CENTRAL["window_min_days"]
    BUFFER_QUANTILE = CENTRAL["buffer_q"]
    SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
    print("\nCentral settings restored.")


# %% [step_24d_linkage_window]
# ============================================================
# STEP 24d: sensitivity to the clinical-need linkage window
# A record continues an earlier need when it follows a cancelled or missed request of
# the same patient and procedure within REBOOK_WINDOW_DAYS. The central value is 90.
# 30-day processing window, threshold 15%, buffer q75, seed 2026.
# Run after STEP 24. Takes about an hour.
# ============================================================
import time


def build_need_links(window_days):
    """Same rule as STEP 10c, with a given linkage window. Returns LATER_IN_NEED and the share linked."""
    nd = (appointments_df[["appt_id", "patient_id", "Type_Procedure", "OrderDate", "actual_outcome"]]
          .sort_values(["patient_id", "Type_Procedure", "OrderDate", "appt_id"]))
    g = nd.groupby(["patient_id", "Type_Procedure"], sort=False)
    gap = g["OrderDate"].diff().dt.total_seconds() / 86400
    prev = g["actual_outcome"].shift()
    cont = (gap <= window_days) & prev.isin(["Cancelled", "NoShow"])
    nd["need_id"] = (~cont).cumsum()
    later = {}
    multi = nd[nd.duplicated("need_id", keep=False)]
    for _, ids in multi.groupby("need_id", sort=False)["appt_id"]:
        ids = [int(x) for x in ids]
        for k, a in enumerate(ids[:-1]):
            later[a] = ids[k + 1:]
    return later, cont.mean()


CENTRAL_LINK = 90
draws_2026 = create_common_random_draws(appointments_df, seed=2026)
MAX_OVERLOAD_PROB, RESERVE_MODE, LT_EFFECT, WINDOW_MIN_DAYS = 0.15, "buffer", 1.0, 7
rows = []
try:
    for w in limit_runs([30, 60, 90, 120, 180]):
        LATER_IN_NEED, linked_share = build_need_links(w)
        print(f"\nLinkage window {w} days: {linked_share:.1%} of records continue an earlier need")
        for sc in ["S0", "SF", "S1", "S3", "S5"]:
            t0 = time.time()
            res, log, _ = run_scenario(appointments_df, sc, draws_2026, simulation_start="2023-01-01",
                                       process_days=30, followup_days=30)
            rows.append({"Linkage window (days)": w, "Policy": sc,
                         "Records continuing a need (%)": 100 * linked_share,
                         "Moved earlier (% eligible)": 100 * res.get("success_rate_eligible", 0),
                         "Reduction in waiting days (%)": 100 * res.get("mean_LT_reduction_all_eligible", 0)
                                                     / res["mean_original_LT_all_eligible"],
                         "overloaded_hours": res["actual_overload_slots"],
                         "Runtime (s)": round(time.time() - t0)})
finally:
    LATER_IN_NEED, _ = build_need_links(CENTRAL_LINK)      # restore the central definition
    print("\nCentral linkage window (90 days) restored.")

lk = pd.DataFrame(rows)
s0 = lk[lk["Policy"] == "S0"].set_index("Linkage window (days)")["overloaded_hours"]
lk["Overloaded hours, change vs S0 (%)"] = 100 * (lk["overloaded_hours"]
                                                  / lk["Linkage window (days)"].map(s0) - 1)
lk = lk[lk["Policy"] != "S0"].drop(columns="overloaded_hours")
tab_lk = lk.pivot_table(index="Linkage window (days)", columns="Policy",
                        values=["Reduction in waiting days (%)", "Overloaded hours, change vs S0 (%)"]).round(1)
tab_lk[("Records continuing a need (%)", "all")] = (
    lk.groupby("Linkage window (days)")["Records continuing a need (%)"].first().round(1))
print("\nLINKAGE WINDOW SENSITIVITY, 30-day window, threshold 15%")
display(tab_lk)
tab_lk.to_csv("Table_Final_E_linkage_window.csv")


# %% [step_25_additional_runs]
# ============================================================
# STEP 25: additional simulation runs, resumable
#
# Block A  90-day processing window with 120 days of follow-up (evaluation to the
#          end of July 2023), threshold 15%, seed 2026, all policies. Tests whether the
#          extra exams in the window are additional exams or exams brought forward.
# Block B  no rounding of arrival probabilities in the tail-risk calculation,
#          90-day window, threshold 15%, seed 2026, S1 to S5.
# Block C  exam durations scaled by 0.85 and 1.15, 30-day window, threshold 15%,
#          seed 2026, S0, SF, S1, S3, S5.
#
# Every finished run is appended to EXTRA_CSV at once. If it stops, run the step
# again: finished runs are skipped. STEP 24 and its file are not changed.
# ============================================================
import os
import time

EXTRA_CSV = "extra_simulation_runs.csv"
BASE_SETTINGS = {"threshold": 0.15, "seed": 2026, "reserve_mode": "buffer", "buffer_q": 0.75,
                 "lt_effect": 1.0, "window_min_days": 7}

plan_x = []
for sc in ["S0", "SF", "S1", "S2", "S3", "S4", "S5"]:
    plan_x.append({"block": "A_followup_120", "scenario": sc, "window": 90, "followup": 120,
                   "rounding": True, "duration_scale": 1.0})
for sc in ["S1", "S2", "S3", "S4", "S5"]:
    plan_x.append({"block": "B_no_rounding", "scenario": sc, "window": 90, "followup": 30,
                   "rounding": False, "duration_scale": 1.0})
for scale in [0.85, 1.15]:
    for sc in ["S0", "SF", "S1", "S3", "S5"]:
        plan_x.append({"block": f"C_duration_{scale}", "scenario": sc, "window": 30, "followup": 30,
                       "rounding": True, "duration_scale": scale})
for r in plan_x:
    r["run_key"] = f"{r['block']}|{r['scenario']}"

done_x = set(pd.read_csv(EXTRA_CSV)["run_key"]) if os.path.exists(EXTRA_CSV) else set()
todo_x = [r for r in plan_x if r["run_key"] not in done_x]
todo_x = limit_runs(todo_x)
print(f"Planned runs: {len(plan_x)} | already done: {len(plan_x) - len(todo_x)} | to run: {len(todo_x)}")

# Keep the originals so that every run can restore them
appointments_df_base = appointments_df
probability_conservative_base = probability_conservative


def probability_exact(p, bin_size=0.1):
    """No rounding: the arrival probability itself."""
    return float(np.clip(p, 0, 1))


MAX_OVERLOAD_PROB = BASE_SETTINGS["threshold"]
RESERVE_MODE = BASE_SETTINGS["reserve_mode"]
LT_EFFECT = BASE_SETTINGS["lt_effect"]
WINDOW_MIN_DAYS = BASE_SETTINGS["window_min_days"]
BUFFER_QUANTILE = BASE_SETTINGS["buffer_q"]

draws_x, current_scale = {}, None
t_start = time.time()
try:
    for k, r in enumerate(todo_x, 1):
        # Exam durations of this run; the buffer is rebuilt from the same durations
        if r["duration_scale"] != current_scale:
            if r["duration_scale"] == 1.0:
                appointments_df = appointments_df_base
            else:
                appointments_df = appointments_df_base.copy()
                appointments_df["slot_minutes"] = (appointments_df["slot_minutes"]
                                                   * r["duration_scale"]).round().clip(10, 90).astype(int)
            SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
            draws_x = {}
            current_scale = r["duration_scale"]
        # Rounding rule of this run
        probability_conservative = (probability_conservative_base if r["rounding"]
                                    else probability_exact)
        if BASE_SETTINGS["seed"] not in draws_x:
            draws_x[BASE_SETTINGS["seed"]] = create_common_random_draws(appointments_df,
                                                                         seed=BASE_SETTINGS["seed"])
        t0 = time.time()
        res, log, _ = run_scenario(appointments_df, r["scenario"], draws_x[BASE_SETTINGS["seed"]],
                                   simulation_start="2023-01-01",
                                   process_days=r["window"], followup_days=r["followup"])
        row = {**{f: r[f] for f in ["block", "run_key", "scenario", "window", "followup",
                                    "rounding", "duration_scale"]},
               **{f: res.get(f, np.nan) for f in RESULT_FIELDS},
               "runtime_s": round(time.time() - t0)}
        if r["scenario"] == "S0" and pd.isna(row["capacity_utilization_rate"]):
            row["capacity_utilization_rate"] = res.get("baseline_capacity_utilization", np.nan)
        pd.DataFrame([row]).to_csv(EXTRA_CSV, mode="a", index=False,
                                   header=not os.path.exists(EXTRA_CSV))
        print(f"\n>>> [{k}/{len(todo_x)}] {r['block']} | {r['scenario']} | {row['runtime_s']} s | "
              f"elapsed {(time.time() - t_start) / 3600:.1f} h")
finally:
    # Always return to the original durations, rounding rule and central settings
    appointments_df = appointments_df_base
    probability_conservative = probability_conservative_base
    SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
    print("\nOriginal durations, rounding rule and central settings restored.")


# %% [step_26a_definitions]
# ============================================================
# STEP 26a: definitions for the additional policies and sensitivity analyses. Nothing changes
# until STEP 26b switches a setting on, and every setting returns to the central value
# when STEP 26b ends.
#
#   1. SLT, the lead-time-only policy: the formula of S3, with P(Cancel) and
#      P(Late_7 | Cancel) from logistic regressions on a cubic spline of log(1 + LT),
#      fitted on the training set (the LT spline references of the model comparison)
#   2. ACCEPT_RATE: an eligible patient accepts an earlier slot with this probability,
#      from one common draw per request, shared by all policies of a seed. A patient who
#      declines keeps the recorded appointment and the offered hour stays free
#   3. SHIFT_MODE "retain": a historical booking whose hour was filled by a moved patient
#      keeps its recorded hour, and the resulting overload is counted (no same-day shift)
#   4. GENERATOR_MODE for the outcome of a moved booking:
#        "model"        Stage 1 at the new LT (central)
#        "empirical"    training cancellation rate of the LT group, no Stage 1
#        "recalibrated" Stage 1 shifted on the logit scale to the 2023 cancellation rate
#   5. CAP_DIAG: counts the searches in which the 100-hour limit of the prediction-based
#      search stopped before an acceptable hour that lies beyond the limit
#   6. SHIFT_LOG: distance in hours of every same-day shift, with the procedure type
# ============================================================
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.preprocessing import SplineTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression

# Keep the original functions only once
if "_ORIG26" not in globals():
    _ORIG26 = {"get_policy_probability": get_policy_probability,
               "find_earlier_slot": find_earlier_slot,
               "find_same_day_free_slot": find_same_day_free_slot,
               "add_historical_booking": add_historical_booking,
               "cancellation_probabilities": cancellation_probabilities}

LT_COL = "DaysFromOrderDateToScheduledDate"

# ── 1. SLT: lead-time-only policy ──────────────────────────────────────────────
_tr = preprocessed_df.loc[X_train.index]
_lt_tr = pd.to_numeric(_tr[LT_COL], errors="coerce").to_numpy(float)
_y_c = _tr["Cancelled"].astype(int).to_numpy()
_ok = ~np.isnan(_lt_tr)

_v = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(X_train.index)]
_lt_v = pd.to_numeric(_v[LT_COL], errors="coerce")
_s2 = (_v["Cancelled"].eq(1) & _v["TFC_days"].ge(0) & _v["TTC_days"].gt(0) & _lt_v.gt(7)).to_numpy()
_lt_s2 = _lt_v.to_numpy(float)[_s2]
_y_l = (pd.to_numeric(_v["TFC_days"]).to_numpy(float)[_s2] <= 7).astype(int)


def _spline_logit(lt, y):
    model = make_pipeline(SplineTransformer(n_knots=6, degree=3, include_bias=False),
                          LogisticRegression(max_iter=2000))
    model.fit(np.log1p(lt).reshape(-1, 1), y)
    return model


_slt_cancel = _spline_logit(_lt_tr[_ok], _y_c[_ok])
_slt_late = _spline_logit(_lt_s2, _y_l)

# Lookup table on a 0.1-day grid, so a policy call does not run the models
SLT_GRID = np.round(np.arange(0, 366.01, 0.1), 1)
_pc = _slt_cancel.predict_proba(np.log1p(SLT_GRID).reshape(-1, 1))[:, 1]
_pl = np.where(SLT_GRID <= 7, 1.0,                      # within a week every cancellation is late
               _slt_late.predict_proba(np.log1p(SLT_GRID).reshape(-1, 1))[:, 1])
SLT_TABLE = np.clip(1 - _pc * _pl - (1 - _pc) * NS_GIVEN_NOT_CANCELLED, 0, 1)


def slt_probability(lt_days):
    """Probability that the slot is used, from the LT alone (same formula as S3)."""
    i = int(np.clip(round(float(lt_days) * 10), 0, len(SLT_GRID) - 1))
    return float(SLT_TABLE[i])


def get_policy_probability(row, scenario, new_lt=None):
    if scenario == "SLT":
        lt = float(row["original_LT"]) if new_lt is None else float(new_lt)
        return slt_probability(lt)
    return _ORIG26["get_policy_probability"](row, scenario, new_lt)


SCENARIO_LABELS["SLT"] = "SLT: lead time only (LT spline references, formula of S3)"
SCENARIO_COLORS["SLT"] = "#4a4a4a"

# ── 2 and 5. Acceptance and the search-limit diagnostic ─────────────────────────
ACCEPT_RATE = 1.0
CAP_DIAG = False
ACCEPT_U = None
DIAG = {"declined": 0, "cap_searches": 0, "cap_bound": 0, "retained": 0}


def set_accept_draws(seed):
    """One uniform draw per request, shared by all policies of the seed."""
    global ACCEPT_U
    rng_a = np.random.default_rng(seed + 100_000)
    ids = appointments_df["appt_id"].to_numpy()
    ACCEPT_U = pd.Series(rng_a.random(len(ids)), index=ids)


def find_earlier_slot(row, scenario, current_time, schedule, slots_by_resource, **kw):
    orig = _ORIG26["find_earlier_slot"]
    cand = orig(row, scenario, current_time, schedule, slots_by_resource, **kw)
    if CAP_DIAG and cand is None and scenario not in ("S0", "SF"):
        DIAG["cap_searches"] += 1
        if orig(row, scenario, current_time, schedule, slots_by_resource,
                max_overbook_slots_to_try=10**6) is not None:
            DIAG["cap_bound"] += 1
    if cand is not None and ACCEPT_RATE < 1:
        if ACCEPT_U[int(row["appt_id"])] >= ACCEPT_RATE:
            DIAG["declined"] += 1
            return None
    return cand


# ── 3 and 6. Same-day shifts: retain mode and shift distance ───────────────────
SHIFT_MODE = "shift"
SHIFT_LOG = []


def find_same_day_free_slot(row, current_time, schedule, slots_by_resource):
    if SHIFT_MODE == "retain":
        DIAG["retained"] += 1          # the booking keeps its hour, which is now overfull
        return None
    return _ORIG26["find_same_day_free_slot"](row, current_time, schedule, slots_by_resource)


def add_historical_booking(*args, **kw):
    res = _ORIG26["add_historical_booking"](*args, **kw)
    if res.get("same_day_shift"):
        row = kw["row"] if "row" in kw else args[0]
        shift_h = abs((pd.Timestamp(res["assigned_datetime"])
                       - pd.Timestamp(row["Scheduled_Start_Date"])).total_seconds()) / 3600
        SHIFT_LOG.append({"hours": shift_h, "Type_Procedure": row["Type_Procedure"],
                          "resource": row["resource"]})
    return res


# ── 4. Outcome generator variants ──────────────────────────────────────────────
GENERATOR_MODE = "model"

_lt_lab = pd.to_numeric(_tr[LT_COL], errors="coerce").dropna().astype(int).map(_lt_label)
EMP_CANCEL_RATE = _tr.loc[_lt_lab.index, "Cancelled"].groupby(_lt_lab).mean().to_dict()

# Logit shift that brings the generator to the cancellation rate observed in the first
# 120 days of 2023, the period of the generator validation
_from = pd.Timestamp("2023-01-01", tz="UTC")
_win = appointments_df[(appointments_df["Scheduled_Start_Date"] >= _from)
                       & (appointments_df["Scheduled_Start_Date"] < _from + pd.Timedelta(days=120))]
_p_win = _win["p_cancel"].clip(1e-6, 1 - 1e-6).to_numpy(float)
_obs_win = _win["actual_outcome"].eq("Cancelled").mean()
RECAL_DELTA = brentq(lambda d: expit(logit(_p_win) + d).mean() - _obs_win, -3, 3)


def cancellation_probabilities(row, lead_days):
    if GENERATOR_MODE == "empirical":
        p_old = EMP_CANCEL_RATE[_lt_label(int(np.ceil(float(row["original_LT"]))))]
        p_new = EMP_CANCEL_RATE.get(_lt_label(int(np.ceil(lead_days))), p_old)
        return p_old + LT_EFFECT * (p_new - p_old), float(row["p_tfc_late7"])
    p, late = _ORIG26["cancellation_probabilities"](row, lead_days)
    if GENERATOR_MODE == "recalibrated":
        p = float(expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + RECAL_DELTA))
    return p, late


def probability_exact(p, bin_size=0.1):
    """No rounding of the arrival probability in the tail-risk calculation."""
    return float(np.clip(p, 0, 1))


def reset_step26():
    global ACCEPT_RATE, SHIFT_MODE, GENERATOR_MODE, CAP_DIAG
    ACCEPT_RATE, SHIFT_MODE, GENERATOR_MODE, CAP_DIAG = 1.0, "shift", "model", False


reset_step26()

# ── Checks ────────────────────────────────────────────────────────────────────
print("SLT, probability that the slot is used, by LT:")
print({lt: round(slt_probability(lt), 3) for lt in [3, 10, 21, 45, 90, 180]})
_slt_all = appointments_df["original_LT"].map(slt_probability)
print(f"Mean over the appointments: SLT {_slt_all.mean():.3f} | "
      f"S3 {appointments_df['p_arrival_S3'].mean():.3f}" if "p_arrival_S3" in appointments_df
      else f"Mean over the appointments: SLT {_slt_all.mean():.3f}")
print("\nEmpirical training cancellation rate by LT group:",
      {k: round(v, 3) for k, v in EMP_CANCEL_RATE.items()})
print(f"\nRecalibration, first 120 days of 2023: observed cancellation rate {_obs_win:.3f}, "
      f"mean Stage 1 probability {_p_win.mean():.3f}, logit shift {RECAL_DELTA:+.3f}")


# %% [step_26b_settings]
# ============================================================
# STEP 26b: SLT, extra seeds and further sensitivity analyses, resumable
# Every finished run is appended to STEP26_CSV at once, and finished runs are skipped when
# the step is started again. Expected total: about 13 hours.
#
# Block A  30-day window, seed 2026, threshold 15% (as Supplementary Table S4):
#          acceptance 75% and 50%, same-day shift replaced by retaining the booking,
#          generator without Stage 1, generator recalibrated to 2023 (SF, S1, S3, S5, SLT),
#          and SLT for every sensitivity analysis already run (STEP 24 and STEP 25)
# Block E  fixed cohort (intent to treat): 90-day window, follow-up to the end of the data
#          (120 days), seed 2026, threshold 15%, all policies. Needs of the cohort and their
#          service are saved to ITT_CSV
# Block C  SLT at every threshold and the five seeds of the threshold curve, 90-day window
# Block B  90-day window, seed 2026, threshold 15%: how often the 100-hour search limit
#          binds, and the distance of the same-day shifts (rows saved to SHIFT_CSV)
# Block D  five more seeds (2031 to 2035) of the main configuration, all policies
# ============================================================
import os
import time

STEP26_CSV, ITT_CSV, SHIFT_CSV = "step26_runs.csv", "step26_itt.csv", "step26_shifts.csv"
BASE26 = {"window": 90, "followup": 30, "threshold": 0.15, "seed": 2026,
          "reserve_mode": "buffer", "buffer_q": 0.75, "lt_effect": 1.0, "window_min_days": 7,
          "duration_scale": 1.0, "rounding": True, "accept": 1.0, "shift_mode": "shift",
          "generator": "model", "cap_diag": False, "itt": False}
KEY26 = list(BASE26)
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35]

plan26 = []
def add26(block, scenario, label, **changes):
    r = {**BASE26, **changes, "block": block, "scenario": scenario, "label": label}
    r["run_key"] = "|".join(str(r[f]) for f in ["scenario"] + KEY26)
    if r["run_key"] not in {p["run_key"] for p in plan26}:
        plan26.append(r)


# %% [step_26b_plan]
SENS_POL = ["SF", "S1", "S3", "S5", "SLT"]
NEW_SENS = [("Acceptance 75%", {"accept": 0.75}),
            ("Acceptance 50%", {"accept": 0.50}),
            ("Booking retained, no same-day shift", {"shift_mode": "retain"}),
            ("Generator without Stage 1", {"generator": "empirical"}),
            ("Generator recalibrated to 2023", {"generator": "recalibrated"})]
OLD_SENS = [("30-day reference", {}),
            ("Reserve: preplaced (perfect foresight)", {"reserve_mode": "preplaced"}),
            ("Reserve: realtime (no reserve)", {"reserve_mode": "realtime"}),
            ("Buffer at the mean", {"buffer_q": "mean"}),
            ("Buffer at q90", {"buffer_q": 0.90}),
            ("LT effect 0.5", {"lt_effect": 0.5}),
            ("LT effect 0", {"lt_effect": 0.0}),
            ("Earliest offered slot 1 day", {"window_min_days": 1}),
            ("Earliest offered slot 3 days", {"window_min_days": 3}),
            ("Durations x0.85", {"duration_scale": 0.85}),
            ("Durations x1.15", {"duration_scale": 1.15})]

# Block A
for name, ch in NEW_SENS:
    for sc in SENS_POL:
        add26("A_sensitivity", sc, name, window=30, **ch)
for name, ch in OLD_SENS:
    add26("A_sensitivity", "SLT", name, window=30, **ch)
add26("A_sensitivity", "SLT", "No rounding (90-day window)", rounding=False)
# Block E
for sc in ["S0", "SF", "S1", "S2", "S3", "S4", "S5", "SLT"]:
    add26("E_itt", sc, "Fixed cohort, follow-up to the end of the data", followup=120, itt=True)
# Block C
for seed in [2026, 2027, 2028, 2029, 2030]:
    for thr in THRESHOLDS:
        add26("C_slt_curve", "SLT", "Threshold curve", threshold=thr, seed=seed)
# Block B
for sc in ["SF", "S1", "S2", "S3", "S5", "SLT"]:
    add26("B_diagnostics", sc, "Search limit and shift distance", cap_diag=True)
# Block D
for seed in [2031, 2032, 2033, 2034, 2035]:
    for sc in ["SF", "S1", "S2", "S3", "S4", "S5", "SLT"]:
        add26("D_seeds", sc, "Extra seed", seed=seed)


# %% [step_26b_run]
done26 = set(pd.read_csv(STEP26_CSV)["run_key"]) if os.path.exists(STEP26_CSV) else set()
todo26 = [r for r in plan26 if r["run_key"] not in done26]
todo26 = limit_runs(todo26)
print(f"Planned runs: {len(plan26)} | already done: {len(plan26) - len(todo26)} | "
      f"to run: {len(todo26)}")

RESULT_FIELDS = ["eligible_requests", "successful_reschedules", "success_rate_eligible",
                 "capacity_fill_reschedules", "overbooking_reschedules",
                 "mean_original_LT_all_eligible", "mean_LT_reduction_all_eligible",
                 "median_LT_reduction_all_eligible", "mean_relative_LT_reduction_all_eligible",
                 "capacity_utilization_rate", "simulated_arrivals", "utilized_capacity_units",
                 "actual_overload_slots", "actual_overload_in_policy_slots",
                 "actual_overload_rate_policy_slots", "excess_arrivals_beyond_capacity",
                 "mean_predicted_overload", "same_day_shifts", "removed_rebookings"]

# Intent-to-treat measures of a fixed cohort of clinical needs
assert "need_df" in globals(), "need_df (STEP 10c) is needed for the fixed-cohort analysis"
NEED_OF = dict(zip(need_df["appt_id"].astype(int), need_df["need_id"]))
NEED_START26 = need_df.groupby("need_id")["OrderDate"].min()
COHORT_FROM = pd.Timestamp("2023-01-01", tz="UTC")


def itt_metrics(sched, window_days, evaluation_end):
    """Needs whose first request falls in the processing window, followed to evaluation_end."""
    cohort_to = COHORT_FROM + pd.Timedelta(days=window_days)
    cohort = NEED_START26[(NEED_START26 >= COHORT_FROM) & (NEED_START26 < cohort_to)]
    in_cohort = set(cohort.index)
    served = {}
    for bs in sched.values():
        for b in bs:
            if int(b.get("sim_arrival", 0)) != 1:
                continue
            n = NEED_OF.get(int(b["appt_id"]))
            if n not in in_cohort:
                continue
            t = pd.Timestamp(b["Scheduled_Start_Date"])
            if t <= evaluation_end and (n not in served or t < served[n]):
                served[n] = t
    s = pd.Series(served, dtype="object")
    days = pd.Series({n: (t - cohort[n]).total_seconds() / 86400 for n, t in served.items()},
                     dtype=float)
    N = len(cohort)
    out = {"cohort_needs": N,
           "served_by_end_pct": 100 * len(s) / N,
           "not_served_by_end_pct": 100 * (N - len(s)) / N,
           "median_days_to_service_served": days.median(),
           "mean_days_to_service_served": days.mean()}
    for d in [21, 60, 90]:
        out[f"served_within_{d}d_pct"] = 100 * (days < d).sum() / N
    for d in [0, 30, 60, 90]:
        cut = cohort_to + pd.Timedelta(days=d)
        out[f"unserved_at_window_end_plus_{d}d_pct"] = 100 * (1 - sum(t <= cut for t in served.values()) / N)
    return out


appointments_df_base26 = appointments_df
prob_cons_base26 = probability_conservative
state26 = {"scale": None, "buffer_q": None}
draws26 = {}
t_start = time.time()
try:
    for k, r in enumerate(todo26, 1):
        # Exam durations and reserve of this run; the reserve is rebuilt from the same durations
        if r["duration_scale"] != state26["scale"] or r["buffer_q"] != state26["buffer_q"]:
            if r["duration_scale"] == 1.0:
                appointments_df = appointments_df_base26
            else:
                appointments_df = appointments_df_base26.copy()
                appointments_df["slot_minutes"] = (appointments_df["slot_minutes"]
                                                   * r["duration_scale"]).round().clip(10, 90).astype(int)
            BUFFER_QUANTILE = r["buffer_q"]
            SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
            state26.update(scale=r["duration_scale"], buffer_q=r["buffer_q"])
            draws26 = {}
        # Other settings of this run
        MAX_OVERLOAD_PROB = r["threshold"]
        RESERVE_MODE = r["reserve_mode"]
        LT_EFFECT = r["lt_effect"]
        WINDOW_MIN_DAYS = r["window_min_days"]
        probability_conservative = prob_cons_base26 if r["rounding"] else probability_exact
        ACCEPT_RATE, SHIFT_MODE = r["accept"], r["shift_mode"]
        GENERATOR_MODE, CAP_DIAG = r["generator"], r["cap_diag"]
        if r["seed"] not in draws26:
            draws26[r["seed"]] = create_common_random_draws(appointments_df, seed=r["seed"])
        set_accept_draws(r["seed"])
        for key in DIAG:
            DIAG[key] = 0
        SHIFT_LOG.clear()

        t0 = time.time()
        res, log, sched = run_scenario(appointments_df, r["scenario"], draws26[r["seed"]],
                                       simulation_start="2023-01-01",
                                       process_days=r["window"], followup_days=r["followup"])
        ob = log[log["placement_type"] == "overbook"] if len(log) else pd.DataFrame()
        true_ob = int((ob["committed_minutes_after"] > SCANNER_MINUTES_PER_HOUR).sum()) if len(ob) else 0
        sh = pd.DataFrame(SHIFT_LOG)

        row = {**{f: r[f] for f in ["block", "label", "run_key", "scenario"] + KEY26},
               **{f: res.get(f, np.nan) for f in RESULT_FIELDS},
               "into_reserve_moves": len(ob) - true_ob, "true_overbooking_moves": true_ob,
               **{f"diag_{key}": v for key, v in DIAG.items()},
               "shift_hours_median": sh["hours"].median() if len(sh) else np.nan,
               "shift_hours_p90": sh["hours"].quantile(0.9) if len(sh) else np.nan,
               "shift_hours_max": sh["hours"].max() if len(sh) else np.nan,
               "runtime_s": round(time.time() - t0)}
        if r["scenario"] == "S0":
            for f, b in [("capacity_utilization_rate", "baseline_capacity_utilization"),
                         ("actual_overload_slots", "baseline_overloaded_slots")]:
                if pd.isna(row[f]):
                    row[f] = res.get(b, np.nan)
        pd.DataFrame([row]).to_csv(STEP26_CSV, mode="a", index=False,
                                   header=not os.path.exists(STEP26_CSV))

        if r["itt"]:
            itt = {"run_key": r["run_key"], "scenario": r["scenario"],
                   **itt_metrics(sched, r["window"], pd.Timestamp(res["evaluation_end"]))}
            pd.DataFrame([itt]).to_csv(ITT_CSV, mode="a", index=False,
                                       header=not os.path.exists(ITT_CSV))
        if r["cap_diag"] and len(sh):
            sh.assign(run_key=r["run_key"], scenario=r["scenario"]).to_csv(
                SHIFT_CSV, mode="a", index=False, header=not os.path.exists(SHIFT_CSV))

        print(f"\n>>> [{k}/{len(todo26)}] {r['block']} | {r['label']} | {r['scenario']} | "
              f"threshold {r['threshold']} | seed {r['seed']} | {row['runtime_s']} s | "
              f"elapsed {(time.time() - t_start) / 3600:.1f} h")
finally:
    # Always return to the central settings
    appointments_df = appointments_df_base26
    probability_conservative = prob_cons_base26
    MAX_OVERLOAD_PROB, RESERVE_MODE, LT_EFFECT, WINDOW_MIN_DAYS = 0.15, "buffer", 1.0, 7
    BUFFER_QUANTILE = 0.75
    SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)
    reset_step26()
    print("\nCentral settings restored.")


# %% [step_26c_no_search_limit]
# ============================================================
# STEP 26c: sensitivity to the 100-hour limit of the prediction-based search
# Run after STEP 26a (and STEP 26b). 90-day window, seed 2026, threshold 15%, central
# settings, with the limit removed. SF does not use the limit and S0 does not search,
# so both keep their results from the main run. Resumable, about 3 hours.
# ============================================================
import os
import time

NOCAP_CSV = "step26_nocap.csv"
SEARCH_CAP = 100          # central value; set to a very large number only inside the loop


def find_earlier_slot(row, scenario, current_time, schedule, slots_by_resource, **kw):
    kw.setdefault("max_overbook_slots_to_try", SEARCH_CAP)
    orig = _ORIG26["find_earlier_slot"]
    cand = orig(row, scenario, current_time, schedule, slots_by_resource, **kw)
    if CAP_DIAG and cand is None and scenario not in ("S0", "SF"):
        DIAG["cap_searches"] += 1
        if orig(row, scenario, current_time, schedule, slots_by_resource,
                max_overbook_slots_to_try=10**6) is not None:
            DIAG["cap_bound"] += 1
    if cand is not None and ACCEPT_RATE < 1:
        if ACCEPT_U[int(row["appt_id"])] >= ACCEPT_RATE:
            DIAG["declined"] += 1
            return None
    return cand


NOCAP_POLICIES = ["S1", "S2", "S3", "S5", "SLT", "S4"]      # S4 last, it is the slowest
done_nc = set(pd.read_csv(NOCAP_CSV)["scenario"]) if os.path.exists(NOCAP_CSV) else set()
todo_nc = [sc for sc in NOCAP_POLICIES if sc not in done_nc]
todo_nc = limit_runs(todo_nc)
print(f"To run: {todo_nc}")

draws_nc = create_common_random_draws(appointments_df, seed=2026)
t_start = time.time()
try:
    reset_step26()
    MAX_OVERLOAD_PROB, RESERVE_MODE, LT_EFFECT, WINDOW_MIN_DAYS = 0.15, "buffer", 1.0, 7
    SEARCH_CAP = 10**6
    for k, sc in enumerate(todo_nc, 1):
        t0 = time.time()
        res, log, _ = run_scenario(appointments_df, sc, draws_nc, simulation_start="2023-01-01",
                                   process_days=90, followup_days=30)
        ob = log[log["placement_type"] == "overbook"] if len(log) else pd.DataFrame()
        true_ob = int((ob["committed_minutes_after"] > SCANNER_MINUTES_PER_HOUR).sum()) if len(ob) else 0
        row = {"scenario": sc, "search_cap": "none",
               **{f: res.get(f, np.nan) for f in RESULT_FIELDS},
               "into_reserve_moves": len(ob) - true_ob, "true_overbooking_moves": true_ob,
               "mean_new_LT_overbook": ob["new_LT"].mean() if len(ob) else np.nan,
               "runtime_s": round(time.time() - t0)}
        pd.DataFrame([row]).to_csv(NOCAP_CSV, mode="a", index=False,
                                   header=not os.path.exists(NOCAP_CSV))
        print(f"\n>>> [{k}/{len(todo_nc)}] {sc} without the search limit | {row['runtime_s']} s | "
              f"elapsed {(time.time() - t_start) / 3600:.1f} h")
finally:
    SEARCH_CAP = 100
    reset_step26()
    print("\nSearch limit restored to 100 hours.")


# %% [step_26d_s2lt_policy]
# ============================================================
# STEP 26d: S2LT, the lead-time-only counterpart of S2, resumable
# S2LT uses the formula of S2, (1 - P(Cancel)) x (1 - q), with P(Cancel) from the logistic
# regression on a cubic spline of the lead time that SLT uses (STEP 26a).
# ============================================================
S2LT_TABLE = np.clip((1 - _pc) * (1 - NS_GIVEN_NOT_CANCELLED), 0, 1)
if "_POLICY_BEFORE_S2LT" not in globals():
    _POLICY_BEFORE_S2LT = get_policy_probability


def get_policy_probability(row, scenario, new_lt=None):
    if scenario == "S2LT":
        lt = float(row["original_LT"]) if new_lt is None else float(new_lt)
        return float(S2LT_TABLE[int(np.clip(round(lt * 10), 0, len(SLT_GRID) - 1))])
    return _POLICY_BEFORE_S2LT(row, scenario, new_lt)


SCENARIO_LABELS["S2LT"] = "S2 with P(Cancel) from the lead time only"
SCENARIO_COLORS["S2LT"] = "#7f7f7f"


# %% [step_26d_s2lt_runs]
# Threshold curve and seeds of S2LT, with the run loop of STEP 26b
run_cell("step_26b_settings")
STEP26_CSV, ITT_CSV, SHIFT_CSV = "s2lt_runs.csv", "s2lt_itt.csv", "s2lt_shifts.csv"
for seed in [2026, 2027, 2028, 2029, 2030]:
    add26("main15", "S2LT", "Threshold curve", threshold=0.15, seed=seed)
for seed in [2031, 2032, 2033, 2034, 2035]:
    add26("D_seeds", "S2LT", "Extra seed", seed=seed)
for thr in [0.10, 0.20, 0.25, 0.30, 0.35]:
    for seed in [2026, 2027, 2028, 2029, 2030]:
        add26("curve", "S2LT", "Threshold curve", threshold=thr, seed=seed)
add26("E_itt", "S2LT", "Fixed cohort, follow-up to the end of the data", followup=120, itt=True)
run_cell("step_26b_run")

# Check: the limit of six bookings per hour never binds under S2LT
run_cell("step_26b_settings")
STEP26_CSV, ITT_CSV, SHIFT_CSV = "s2lt_no_booking_limit.csv", "s2lt_no_booking_limit_itt.csv", "s2lt_no_booking_limit_shifts.csv"
_central_limit = MAX_BOOKINGS_PER_SLOT
MAX_BOOKINGS_PER_SLOT = 10**6
for seed in [2026, 2027, 2028, 2029]:
    add26("no_booking_limit", "S2LT", "No limit on the bookings per hour", threshold=0.35, seed=seed)
run_cell("step_26b_run")
MAX_BOOKINGS_PER_SLOT = _central_limit
