"""Discrete-event simulation.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [step_11_overload_risk]
# ============================================================
# STEP 11: Overbooking-risk functions in scanner minutes
# ============================================================
def probability_conservative(p, bin_size=0.1):
    """Round an arrival probability up, used only in the tail-risk calculation."""
    p = float(np.clip(p, 0, 1))
    return p if p >= 0.8 else min(1.0, round(np.ceil(p / bin_size) * bin_size, 1))


def calculate_overload_probability(arrival_probs, durations, capacity_minutes, base_dist=None):
    """
    P(total scanned minutes exceed the capacity of the hour). Each booking either
    consumes its full duration, with its arrival probability, or nothing.
    base_dist adds load that is not booked yet, as {minutes: probability}
    (the short-notice demand still to arrive, STEP 13b). Without it the load starts at 0.
    """
    probs = np.asarray(arrival_probs, dtype=float)
    mins = np.asarray(durations, dtype=int)
    dist = dict(base_dist) if base_dist else {0: 1.0}
    if mins.sum() + max(dist) <= capacity_minutes:
        return 0.0

    for p, m in zip(probs, mins):
        nxt = defaultdict(float)
        for total, prob in dist.items():
            nxt[total] += prob * (1 - p)
            nxt[total + m] += prob * p
        dist = nxt

    return float(sum(prob for total, prob in dist.items() if total > capacity_minutes))


def get_policy_probability(row, scenario, new_lt=None):
    """Arrival probability under the policy, at the lead time the candidate slot implies."""
    if scenario == "S0":
        return float("nan")

    if scenario == "SF":
        # SF makes no decision with this value; it is only logged (expected minutes),
        # so it reuses the Stage 1 arrival probability of S2
        scenario = "S2"

    if scenario in M4B_SCENARIOS:
        # At booking the appointment has not been held yet, so S4 and S5 coincide here;
        # S4 is re-evaluated at each decision in booking_probabilities_now
        lt = float(row["original_LT"]) if new_lt is None else float(new_lt)
        return m4b_probability_for(row["appt_id"], lt, 0.0)

    base = f"p_arrival_{scenario}"
    if new_lt is not None:
        # Continuous lead time mapped to its LeadTimeRange group (defined in STEP 12)
        suffix = _lt_suffix(new_lt)
        col = f"{base}_lt_{suffix}" if suffix else None
        if col and col in row.index:
            return float(row[col])
    return float(row[base])


# %% [step_12_outcome_generator]
# ============================================================
# STEP 12: common counterfactual outcome generation
#
#   1. Whether an appointment is cancelled comes from the Stage 1 model at the lead time
#      that the appointment actually receives.
#   2. The time of a cancellation ("empirical", central): the TFC is resampled from the
#      training cancellations with a similar LT and rescaled to the LT of the appointment,
#      which keeps the observed shape. Alternative ("m4b"): drawn from the LT-only M4b.
#   3. LT_EFFECT is the share of the change in P(Cancel) caused by a new lead time that is
#      applied: 1 = full effect (central), 0.5 = partial, 0 = none. The model is
#      predictive, not causal, so this share is varied in the sensitivity analyses.
#   4. P(NS | not cancelled) depends on the lead-time group (training rates). The policies
#      use one historical rate.
#
# The generator is separate from the decision models.
# ============================================================
LT_EFFECT = 1.0          # 1.0 = full lead-time effect on P(Cancel); run also 0.5 and 0.0
MAX_LT_TABLE = 365
TIMING_GENERATOR = "empirical"   # "empirical": resample observed TFC of training cancellations with a similar LT
                                 # "m4b": draw from the LT-only M4b survival curve

# The LT-only M4b must exist; train it here if it is not in memory
if "cox_fw_lt" not in globals():
    cox_fw_lt = train_cox_final_week(preprocessed_df, ["LeadTimeRange"], X_train.index, penalizer=BEST_PEN)


def _lt_label(lt_days_int):
    """LeadTimeRange label of an integer lead time, same bins as days_leadtime_bins."""
    if lt_days_int <= 0:
        return "Less than 1 day"
    for upper, label in [(7, "1-7"), (21, "8-21"), (60, "22-60"), (90, "61-90")]:
        if lt_days_int <= upper:
            return label
    return "91+"


def build_ttc_cdf_table(bundle, max_lt=MAX_LT_TABLE):
    """
    For every integer lead time L = 1..max_lt, the distribution of the cancellation day
    given that the appointment is cancelled before the exam:
        F_L(d) = [1 - S(d)] / [1 - S(L)],  d = 0..L,
    with S from the LT-only M4b (final week = (L - 7.5, L]).
    """
    ctv = bundle["model"]
    cols = ctv.params_.index
    bch = ctv.baseline_cumulative_hazard_
    times, H = bch.index.to_numpy(float), bch.iloc[:, 0].to_numpy(float)

    def H0(t):
        pos = np.searchsorted(times, t, side="right") - 1
        return np.where(pos >= 0, H[np.clip(pos, 0, None)], 0.0)

    table = {}
    for L in range(1, max_lt + 1):
        x = pd.DataFrame(0.0, index=[0], columns=bundle["feature_columns"])
        dummy = f"LeadTimeRange_{_lt_label(L)}"
        if dummy in x.columns:
            x[dummy] = 1.0
        x0, x1 = x.copy(), x.copy()
        x0["final_week"], x1["final_week"] = 0, 1
        for ic in bundle["interaction_columns"]:
            x0[ic] = 0
            x1[ic] = x[ic.replace("_x_FW", "")]
        r0 = float(ctv.predict_partial_hazard(x0[cols]).iloc[0])
        r1 = float(ctv.predict_partial_hazard(x1[cols]).iloc[0])
        s = max(L - SPLIT_OFFSET, 0.0)
        d = np.arange(0, L + 1, dtype=float)
        Hd = np.where(d <= s, H0(d) * r0, H0(s) * r0 + (H0(d) - H0(s)) * r1)
        S = np.exp(-Hd)
        denom = max(1.0 - S[-1], 1e-12)
        table[L] = np.clip((1.0 - S) / denom, 0, 1)   # nondecreasing, F(0) = 0, F(L) = 1
    return table


TTC_CDF = build_ttc_cdf_table(cox_fw_lt)


def build_empirical_tfc_pools(max_lt=MAX_LT_TABLE, min_pool=200):
    """
    For every integer lead time L = 1..max_lt, the observed TFC (whole days) of the training
    cancellations whose LT is close to L. The neighbourhood widens until it holds at least
    min_pool cancellations, so long lead times, which are rarer, still get a stable pool.
    Only training appointments are used, so the validation period stays unseen.
    """
    v = preprocessed_df_ttc.loc[preprocessed_df_ttc.index.intersection(X_train.index)]
    ok = v["Cancelled"].eq(1) & v["TTC_days"].ge(1) & v["TFC_days"].ge(0)
    lt = pd.to_numeric(v.loc[ok, "DaysFromOrderDateToScheduledDate"]).to_numpy(int)
    tfc = pd.to_numeric(v.loc[ok, "TFC_days"]).round().to_numpy(int)
    pools = {}
    for L in range(1, max_lt + 1):
        k = max(1, int(round(0.05 * L)))
        while True:
            m = np.abs(lt - L) <= k
            if m.sum() >= min_pool or k > max_lt:
                break
            k += 1
        # Express each pooled TFC as a share of its own LT, then rescale to L,
        # so a pool spanning several lead times keeps the shape of the wait
        share = np.sort(tfc[m] / np.maximum(lt[m], 1))
        pools[L] = share
    return pools


TFC_POOLS = build_empirical_tfc_pools()


def build_ns_rate_by_lt():
    """
    P(NS | not cancelled) by lead-time group, from the training appointments.
    Among appointments that are not cancelled, NS is far more frequent after a long wait,
    so a single rate understates NS at long LTs and overstates it at short ones.
    """
    v = preprocessed_df.loc[X_train.index]
    kept = v["Show/NoShow/Cancelled"].isin(["Show", "NoShow"])
    lt = pd.to_numeric(v.loc[kept, "DaysFromOrderDateToScheduledDate"])
    ns = v.loc[kept, "Show/NoShow/Cancelled"].eq("NoShow")
    labels = lt.apply(lambda x: _lt_label(int(x)))
    return ns.groupby(labels).mean().to_dict()


NS_BY_LT = build_ns_rate_by_lt()
print("P(NS | not cancelled) by LT group, training:", {k: round(v, 3) for k, v in NS_BY_LT.items()})


def create_common_random_draws(appointments_df, seed=2026):
    """Shared random draws, so that all policies face the same realized outcomes."""
    assert appointments_df["appt_id"].is_unique
    rng = np.random.default_rng(seed)
    ids = appointments_df["appt_id"].to_numpy()
    return pd.DataFrame({"u_cancel": rng.random(len(ids)),
                         "u_noshow": rng.random(len(ids)),
                         "u_late": rng.random(len(ids)),   # time of day of the cancellation
                         "u_when": rng.random(len(ids))}, index=ids)


def _lt_suffix(lead_days):
    """
    The lead-time group of a candidate slot, matching the columns built in Step 8 and
    the bins of LeadTimeRange. Lead times are continuous, so the groups are half-open:
    a slot 7.5 days ahead belongs to 8-21, not to the original lead-time group.
    """
    if 0 < lead_days <= 7:
        return "1_7"
    if 7 < lead_days <= 21:
        return "8_21"
    if 21 < lead_days <= 60:
        return "22_60"
    return None


def cancellation_probabilities(row, lead_days):
    """
    P(Cancel) under the lead time the appointment actually receives, shrunk towards the
    probability at the original lead time by LT_EFFECT. The second value (P(Late 7 | Cancel)
    from M2) is kept for the policies; the generator no longer uses it.
    """
    p_orig, l_orig = float(row["p_cancel"]), float(row["p_tfc_late7"])
    suffix = _lt_suffix(lead_days)
    col = f"p_cancel_lt_{suffix}" if suffix else None
    if col and col in row.index and pd.notna(row[col]):
        p_new = float(row[col])
        return p_orig + LT_EFFECT * (p_new - p_orig), float(row[f"p_tfc_late7_lt_{suffix}"])
    return p_orig, l_orig


def simulate_patient_outcome(row, scheduled_datetime, common_draws):
    """
    Draw the counterfactual outcome of an appointment at a given scheduled datetime.
    The draws are shared across policies; only the scheduled datetime differs.
    """
    draw = common_draws.loc[row["appt_id"]]
    scheduled_datetime = pd.Timestamp(scheduled_datetime)
    order_datetime = pd.Timestamp(row["OrderDate"])
    lead_hours = max(0, int((scheduled_datetime - order_datetime).total_seconds() / 3600))
    p_cancel, _ = cancellation_probabilities(row, lead_hours / 24)

    if draw["u_cancel"] < p_cancel:
        if lead_hours <= 24:
            cancel_datetime = max(scheduled_datetime - pd.Timedelta(hours=1), order_datetime)
        else:
            L = int(min(np.ceil(lead_hours / 24), MAX_LT_TABLE))
            if TIMING_GENERATOR == "empirical":
                pool = TFC_POOLS[L]
                share = pool[min(int(draw["u_when"] * len(pool)), len(pool) - 1)]
                tfc_day = int(np.clip(np.round(share * L), 0, L - 1))
            else:
                cdf = TTC_CDF[L]
                day = int(np.searchsorted(cdf, draw["u_when"], side="left"))   # cancellation day, 1..L
                tfc_day = L - min(max(day, 1), L)

            # Calendar-day TFC d spans about d - 0.5 to d + 0.5 days in hours,
            # depending on the time of day of the cancellation and of the exam
            tfc_hours = (tfc_day + draw["u_late"] - 0.5) * 24
            tfc_hours = max(tfc_hours, 1.0)                                    # at least one hour before the exam
            cancel_datetime = scheduled_datetime - pd.Timedelta(hours=tfc_hours)
            cancel_datetime = max(cancel_datetime, order_datetime)
        return {"sim_outcome": "Cancelled", "sim_arrival": 0,
                "sim_cancel_datetime": cancel_datetime,
                "sim_late_cancel": int(scheduled_datetime - cancel_datetime <= pd.Timedelta(days=7))}
    p_ns = NS_BY_LT.get(_lt_label(int(np.ceil(lead_hours / 24))), NS_GIVEN_NOT_CANCELLED)
    if draw["u_noshow"] < p_ns:
        return {"sim_outcome": "NoShow", "sim_arrival": 0,
                "sim_cancel_datetime": pd.NaT, "sim_late_cancel": 0}
    return {"sim_outcome": "Show", "sim_arrival": 1,
            "sim_cancel_datetime": pd.NaT, "sim_late_cancel": 0}


# Checks
for d in [6.5, 7.0, 7.4, 7.9, 8.0, 21.0, 21.3]:
    print(f"{d:>5} days -> {_lt_suffix(d)}")
for L in [10, 30, 90, 200]:
    f = TTC_CDF[L]
    late_share = 1 - f[int(np.floor(L - SPLIT_OFFSET))]
    early_21 = f[min(21, L)]
    print(f"LT {L:>3}: P(cancel in final week | cancel) = {late_share:.3f} | "
          f"P(cancel within 21 days of booking | cancel) = {early_21:.3f}")


# %% [step_12a_changed_lead_time]
print("PROBABILITIES UNDER A CHANGED LEAD TIME")
print("=" * 80)
for lt_group in ["1-7", "8-21", "22-60"]:
    suffix = lt_group.replace("-", "_")
    out = arrival_under_lt(simulation_data, lt_group)
    simulation_data[f"p_cancel_lt_{suffix}"] = out["p_cancel"]
    simulation_data[f"p_tfc_late7_lt_{suffix}"] = out["p_tfc_late7"]
    for code in ["S1", "S2", "S3"]:
        simulation_data[f"p_arrival_{code}_lt_{suffix}"] = out[code]

    obs_c = simulation_data.loc[simulation_data["LeadTimeRange"] == lt_group,
                                "actual_outcome"].eq("Cancelled").mean()
    print(f"\nLT {lt_group}: mean P(Cancel) = {out['p_cancel'].mean():.3f} "
          f"(observed in that group: {obs_c:.3f})")
    for code in ["S1", "S2", "S3"]:
        print(f"  {code} arrival: {out[code].mean():.3f}")

# ── Carry the re-predicted probabilities into the simulation population ─────
# appointments_df is built in STEP 9, before these predictions. Without this block it
# lacks the p_cancel_lt_* and p_tfc_late7_lt_* columns, and the outcome draws for
# moved appointments silently fall back to the probabilities at the original lead time.
for lt_group in ["1-7", "8-21", "22-60"]:
    suffix = lt_group.replace("-", "_")
    out = arrival_under_lt(appointments_df, lt_group)
    appointments_df[f"p_cancel_lt_{suffix}"] = out["p_cancel"]
    appointments_df[f"p_tfc_late7_lt_{suffix}"] = out["p_tfc_late7"]
    for code in ["S1", "S2", "S3"]:
        appointments_df[f"p_arrival_{code}_lt_{suffix}"] = out[code]

needed = [f"{p}_lt_{s}" for p in ["p_cancel", "p_tfc_late7"] for s in ["1_7", "8_21", "22_60"]]
missing = [c for c in needed if c not in appointments_df.columns
           or appointments_df[c].isna().any()]
assert not missing, f"Re-predicted probabilities missing in appointments_df: {missing}"
print(f"\nRe-predicted probabilities added to appointments_df ({len(appointments_df):,} rows)")


# %% [step_12b_generator_validation]
# ============================================================
# STEP 12b: validation of the outcome generator without any policy
# Every appointment keeps its historical slot; its outcome is drawn by
# simulate_patient_outcome and compared with what was observed.
# ============================================================
VAL_START = pd.Timestamp(SIM_START)
VAL_END = VAL_START + pd.Timedelta(days=120)
if VAL_START.tzinfo is None:
    VAL_START, VAL_END = VAL_START.tz_localize("UTC"), VAL_END.tz_localize("UTC")

val = appointments_df[(appointments_df["Scheduled_Start_Date"] >= VAL_START)
                      & (appointments_df["Scheduled_Start_Date"] < VAL_END)].copy()
val = val.sample(n=min(len(val), 20000), random_state=1)
draws_val = create_common_random_draws(appointments_df, seed=2026)

sim = pd.DataFrame([simulate_patient_outcome(r, r["Scheduled_Start_Date"], draws_val)
                    for _, r in val.iterrows()], index=val.index)

lt_days = (val["Scheduled_Start_Date"] - val["OrderDate"]).dt.total_seconds() / 86400
grp = pd.cut(lt_days, [-0.5, 7.5, 21.5, 60.5, 90.5, 10_000],
             labels=["0-7", "8-21", "22-60", "61-90", "91+"])

obs_cancel = val["actual_outcome"].eq("Cancelled")
obs_tfc = (val["Scheduled_Start_Date"] - val["Historical_Cancelled_Date"]).dt.total_seconds() / 86400
obs_ttc = (val["Historical_Cancelled_Date"] - val["OrderDate"]).dt.total_seconds() / 86400
sim_cancel = sim["sim_outcome"].eq("Cancelled")
sim_tfc = (val["Scheduled_Start_Date"] - sim["sim_cancel_datetime"]).dt.total_seconds() / 86400
sim_ttc = (sim["sim_cancel_datetime"] - val["OrderDate"]).dt.total_seconds() / 86400

def summary(mask):
    oc, sc = obs_cancel & mask, sim_cancel & mask
    return {
        "Share of appointments": mask.mean(),
        "Cancel rate, observed": oc.sum() / mask.sum(),
        "Cancel rate, simulated": sc.sum() / mask.sum(),
        "NS rate, observed": (val["actual_outcome"].eq("NoShow") & mask).sum() / mask.sum(),
        "NS rate, simulated": (sim["sim_outcome"].eq("NoShow") & mask).sum() / mask.sum(),
        "Late share, observed": (obs_tfc[oc] <= 7).mean(),
        "Late share, simulated": (sim_tfc[sc] <= 7).mean(),
        "Within 21 d of booking, observed": (obs_ttc[oc] <= 21).mean(),
        "Within 21 d of booking, simulated": (sim_ttc[sc] <= 21).mean(),
        "Median TFC, observed": obs_tfc[oc].median(),
        "Median TFC, simulated": sim_tfc[sc].median(),
    }

rows = {"All": summary(pd.Series(True, index=val.index))}
for g in grp.cat.categories:
    rows[f"LT {g}"] = summary(grp.eq(g))
check = pd.DataFrame(rows).T
print(f"Outcome generator, no policy: {len(val):,} appointments with exams from "
      f"{VAL_START:%Y-%m-%d} to {VAL_END:%Y-%m-%d}, LT_EFFECT = {LT_EFFECT}")
display(check.round(3))

# Timing shape: distribution of TFC among cancellations, observed against simulated (no horizontal lines)
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.arange(0, 121, 3)
ax.hist(obs_tfc[obs_cancel].clip(upper=120), bins=bins, density=True, alpha=0.5, label="Observed")
ax.hist(sim_tfc[sim_cancel].clip(upper=120), bins=bins, density=True, alpha=0.5, label="Simulated")
ax.set_xlabel("TFC (days before the exam, capped at 120)")
ax.set_ylabel("Density")
ax.grid(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig("Fig_Generator_Validation_TFC.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.show()


# %% [step_13_initial_schedule]
# ============================================================
# STEP 13: Initial schedule at the simulation start
# Bookings active at the start + protected short-notice bookings
# ============================================================
from collections import defaultdict
import bisect
import heapq

MAX_BOOKINGS_PER_SLOT = 6        # operational ceiling on parallel bookings in one hour
#RESERVE_LT_DAYS = 7              # bookings made at most a week ahead are protected
RESERVED_APPT_IDS = set()        # filled by build_historical_baseline_schedule

WINDOW_MIN_DAYS = 7     # a moved patient is offered a slot at least this many days after the request
WINDOW_MAX_DAYS = 21    # and at most this many days after it
RESERVE_LT_DAYS = WINDOW_MAX_DAYS   # bookings made at most this far ahead are protected
RESERVE_MODE = "buffer"     # central scenario; "preplaced" = perfect foresight, "realtime" = no foresight
if RESERVE_LT_DAYS < WINDOW_MAX_DAYS:
    print(f"Note: bookings made {RESERVE_LT_DAYS + 1} to {WINDOW_MAX_DAYS} days ahead are not "
          "protected and may meet a moved patient in their hour")


def _historical_entry(row, scenario, booking_type):
    """A booking at its historical slot, with its observed outcome."""
    hist_cancel = row["Historical_Cancelled_Date"]
    return {
        "appt_id": int(row["appt_id"]), "patient_id": row["patient_id"],
        "OrderDate": row["OrderDate"],
        "Scheduled_Start_Date": row["Scheduled_Start_Date"],
        "original_date": row["Scheduled_Start_Date"],
        "Type_Procedure": row["Type_Procedure"], "resource": row["resource"],
        "slot_minutes": int(row["slot_minutes"]),
        "policy_prob": get_policy_probability(row, scenario, row["original_LT"]),
        "sim_outcome": row["actual_outcome"], "sim_arrival": int(row["actual_arrival"]),
        "sim_cancel_datetime": hist_cancel if row["actual_outcome"] == "Cancelled" else pd.NaT,
        "booking_type": booking_type, "is_moved": False,
    }


def build_historical_baseline_schedule(appointments_df, scenario, simulation_start,
                                       evaluation_end, capacity_slots=None):
    global RESERVED_APPT_IDS
    simulation_start = pd.Timestamp(simulation_start)
    evaluation_end = pd.Timestamp(evaluation_end)
    if simulation_start.tzinfo is None:
        simulation_start = simulation_start.tz_localize("UTC")
    if evaluation_end.tzinfo is None:
        evaluation_end = evaluation_end.tz_localize("UTC")

    schedule = defaultdict(list)
    appt_slot_map, cancel_datetime_by_appt = {}, {}

    # 1. Bookings already active when the simulation starts
    initial = appointments_df[(appointments_df["OrderDate"] < simulation_start)
                              & (appointments_df["Scheduled_Start_Date"] >= simulation_start)]

    # 2. Protected short-notice demand: appointments booked during the simulation at most
    #    RESERVE_LT_DAYS ahead hold their historical slot from the start, as capacity kept
    #    for urgent demand. No policy can take that slot.
    reserved = appointments_df[(appointments_df["OrderDate"] >= simulation_start)
                               & (appointments_df["OrderDate"] <= evaluation_end)
                               & (appointments_df["Scheduled_Start_Date"] <= evaluation_end)
                               & (appointments_df["original_LT"] <= RESERVE_LT_DAYS)]
    if RESERVE_MODE in ("realtime", "buffer"):
        reserved = reserved.iloc[0:0]   # no future knowledge: they arrive later as ordinary bookings

    RESERVED_APPT_IDS = set()
    for group, booking_type in [(initial, "historical"), (reserved, "reserved")]:
        for _, row in group.iterrows():
            hist_cancel = row["Historical_Cancelled_Date"]
            if (row["actual_outcome"] == "Cancelled" and pd.notna(hist_cancel)
                    and hist_cancel < simulation_start):
                continue                   # already released before the simulation begins

            appt_id = int(row["appt_id"])
            slot_key = make_slot_key(row["resource"], row["Scheduled_Start_Date"])
            schedule[slot_key].append(_historical_entry(row, scenario, booking_type))
            appt_slot_map[appt_id] = slot_key
            if booking_type == "reserved":
                RESERVED_APPT_IDS.add(appt_id)
            if row["actual_outcome"] == "Cancelled" and pd.notna(hist_cancel):
                cancel_datetime_by_appt[appt_id] = hist_cancel

    over = [committed_minutes(v) for v in schedule.values()
            if committed_minutes(v) > SCANNER_MINUTES_PER_HOUR]
    print("INITIAL SCHEDULE AT SIMULATION START")
    print("=" * 80)
    print(f"Appointments already booked and active: {len(appt_slot_map) - len(RESERVED_APPT_IDS):,}")
    print(f"Protected short-notice bookings (LT <= {RESERVE_LT_DAYS} days): {len(RESERVED_APPT_IDS):,}")
    print(f"Scanner-hours committed beyond 60 minutes: {len(over):,}"
          + (f" | worst {max(over)} minutes" if over else ""))

    return schedule, appt_slot_map, cancel_datetime_by_appt


# %% [step_13b_reserve]
# ============================================================
# STEP 13b: forecast capacity buffer for short-notice demand
#
# RESERVE_MODE = "buffer": short-notice bookings (LT <= RESERVE_LT_DAYS) are NOT placed in
# advance. Instead, every scanner-hour keeps free the minutes that short-notice bookings
# are still expected to take, estimated from 2022 only:
#
#   reserve(slot, now) = B[scanner, weekday, shift] x G(days from now to the slot)
#
#   B = mean minutes booked at short notice per operating hour of that scanner, weekday
#       and shift in 2022 (all short-notice bookings, including those cancelled later,
#       since a cancelled booking still held the hour when it was made)
#   G(d) = share of short-notice bookings made less than d days before their exam,
#       i.e. the part of that demand that has not arrived yet when the slot is d days away
#
# The policies may use only the minutes left after this reserve. Short-notice bookings
# then arrive at their booking time, as in "realtime".
# ============================================================
BUFFER_START = pd.Timestamp("2022-01-01", tz="UTC")
BUFFER_END = pd.Timestamp("2023-01-01", tz="UTC")     # nothing from the simulation period
BUFFER_QUANTILE = 0.75   # reserve per hour: "mean", or a quantile such as 0.75 or 0.90


def shift_of_hour(h):
    """Same shifts as ScheduledShift: morning 07-15, evening 16-23, night 00-06."""
    if 7 <= h <= 15:
        return "Morning"
    if 16 <= h <= 23:
        return "Evening"
    return "Night"


def build_short_notice_buffer(appointments_df):
    a = appointments_df[(appointments_df["Scheduled_Start_Date"] >= BUFFER_START)
                        & (appointments_df["Scheduled_Start_Date"] < BUFFER_END)].copy()
    if len(a) == 0:
        raise ValueError("appointments_df holds no 2022 exams; the buffer needs them")
    a["hour"] = a["Scheduled_Start_Date"].dt.floor("h")
    a["weekday"] = a["hour"].dt.dayofweek
    a["shift"] = a["hour"].dt.hour.map(shift_of_hour)
    short = a["original_LT"] <= RESERVE_LT_DAYS

    # Minutes booked at short notice in each operating scanner-hour (0 when none)
    per_hour = (a.assign(sn_minutes=np.where(short, a["slot_minutes"], 0))
                 .groupby(["resource", "hour", "weekday", "shift"], as_index=False)["sn_minutes"].sum())
    grouped = per_hour.groupby(["resource", "weekday", "shift"])["sn_minutes"]
    B = (grouped.mean() if BUFFER_QUANTILE == "mean" else grouped.quantile(BUFFER_QUANTILE)).to_dict()

    # Full distribution of short-notice minutes per operating hour, for the tail-risk
    # check of the prediction-based moves (STEP 16)
    global SHORT_NOTICE_DIST
    SHORT_NOTICE_DIST = {}
    # The risk check counts scanned minutes, so only short-notice bookings that were
    # attended count here (the buffer B above counts booked minutes, which hold the slot)
    arrived = (a.assign(sn_arrived=np.where(short & a["actual_outcome"].eq("Show"),
                                            a["slot_minutes"], 0))
                .groupby(["resource", "hour", "weekday", "shift"])["sn_arrived"].sum())
    for key, v in arrived.groupby(level=["resource", "weekday", "shift"]):
        counts = v.value_counts(normalize=True)
        SHORT_NOTICE_DIST[key] = (counts.index.to_numpy(float), counts.to_numpy(float))

    # G(d): share of short-notice bookings made less than d days before the exam
    lt_short = np.sort(a.loc[short, "original_LT"].to_numpy(float))
    def G(days_ahead):
        return np.searchsorted(lt_short, days_ahead, side="left") / len(lt_short)

    print(f"Short-notice buffer from {len(a):,} exams in 2022 "
          f"({short.mean():.1%} booked at most {RESERVE_LT_DAYS} days ahead)")
    tab = (per_hour.groupby(["shift"])["sn_minutes"].mean().reindex(["Morning", "Evening", "Night"]))
    print("Mean short-notice minutes per operating hour, by shift:", tab.round(1).to_dict())
    print("Share of short-notice demand still to arrive, G(d):",
          {d: round(float(G(d)), 2) for d in [7, 10, 14, 21]})
    return B, G


SHORT_NOTICE_B, SHORT_NOTICE_G = build_short_notice_buffer(appointments_df)


def short_notice_reserve(slot_key, current_time):
    """Minutes of a scanner-hour kept for short-notice bookings that have not arrived yet."""
    if RESERVE_MODE != "buffer":
        return 0.0
    resource, hour = slot_key
    hour = pd.Timestamp(hour)
    b = SHORT_NOTICE_B.get((resource, hour.dayofweek, shift_of_hour(hour.hour)), 0.0)
    days_ahead = (hour - pd.Timestamp(current_time)).total_seconds() / 86400
    return float(b * SHORT_NOTICE_G(days_ahead))


def short_notice_distribution(slot_key, current_time, step=5):
    """
    Short-notice minutes still to arrive in a scanner-hour, as {minutes: probability}.
    The 2022 distribution of that scanner, weekday and shift, scaled by G(days ahead).
    """
    if RESERVE_MODE != "buffer":
        return {0: 1.0}
    resource, hour = slot_key
    hour = pd.Timestamp(hour)
    key = (resource, hour.dayofweek, shift_of_hour(hour.hour))
    if key not in SHORT_NOTICE_DIST:
        return {0: 1.0}
    values, probs = SHORT_NOTICE_DIST[key]
    g = SHORT_NOTICE_G((hour - pd.Timestamp(current_time)).total_seconds() / 86400)
    out = defaultdict(float)
    for v, p in zip(values, probs):
        out[int(step * round(g * v / step))] += p
    return dict(out)


# %% [step_14_event_queue]
# ============================================================
# STEP 14: Build chronological event queue
# ============================================================

def build_event_queue(
    appointments_df,
    simulation_start,
    request_end,
    evaluation_end,
    cancel_datetime_by_appt
):
    simulation_start = pd.Timestamp(simulation_start)
    request_end = pd.Timestamp(request_end)
    evaluation_end = pd.Timestamp(evaluation_end)

    if simulation_start.tzinfo is None: simulation_start = simulation_start.tz_localize('UTC')
    if request_end.tzinfo is None: request_end = request_end.tz_localize('UTC')
    if evaluation_end.tzinfo is None: evaluation_end = evaluation_end.tz_localize('UTC')

    events = []

    requests = appointments_df[
        (appointments_df['OrderDate'] >= simulation_start) &
        (appointments_df['OrderDate'] <= request_end)
    ]

    for _, row in requests.iterrows():
        heapq.heappush(
            events,
            (
                row['OrderDate'].value,
                1,
                int(row['appt_id']),
                'request'
            )
        )

    # Cancellations of appointments already active at simulation start
    for appt_id, cancel_dt in cancel_datetime_by_appt.items():

        if simulation_start <= cancel_dt <= evaluation_end:
            heapq.heappush(
                events,
                (
                    pd.Timestamp(cancel_dt).value,
                    0,
                    int(appt_id),
                    'cancel'
                )
            )
    n_requests = sum(1 for e in events if e[3] == "request")
    n_cancels = len(events) - n_requests
    print(f"Event queue: {len(events):,} events ({n_requests:,} requests, {n_cancels:,} cancellations)")
    return events


# %% [step_15_schedule_functions]
# ============================================================
# STEP 15: Schedule, cancellation and displaced-booking helpers
# ============================================================

LOCAL_TZ = LABELS["time_zone"]

def remove_booking_from_schedule(appt_id, schedule, appt_slot_map):
    slot_key = appt_slot_map.get(appt_id)
    if slot_key is None:
        return None
    schedule[slot_key] = [b for b in schedule[slot_key] if b["appt_id"] != appt_id]
    appt_slot_map.pop(appt_id, None)
    return slot_key


def apply_cancellation_event(appt_id, event_datetime, schedule, appt_slot_map,
                             cancel_datetime_by_appt):
    current = cancel_datetime_by_appt.get(appt_id)
    if current is None or pd.Timestamp(current) != pd.Timestamp(event_datetime):
        return False
    remove_booking_from_schedule(appt_id, schedule, appt_slot_map)
    cancel_datetime_by_appt.pop(appt_id, None)
    return True


def find_earliest_free_slot(row, current_time, schedule, slots_by_resource,
                            max_days_ahead=60):
    """
    Find the earliest scanner-hour with room for a booking displaced from a full
    hour. The search starts at the appointment's own date, so a displaced booking
    is rescheduled forward rather than granted an earlier appointment it was never
    offered. Moving an appointment earlier is a policy decision, made only in
    find_earlier_slot.
    """
    resource = row["resource"]
    if resource not in slots_by_resource:
        return None

    duration = int(row["slot_minutes"])
    original_dt = pd.Timestamp(row["Scheduled_Start_Date"])

    # Never earlier than the original appointment, and never in the past
    search_from = max(original_dt, pd.Timestamp(current_time)).floor("h")
    search_to = search_from + pd.Timedelta(days=max_days_ahead)

    hours = slots_by_resource[resource]
    start = bisect.bisect_left(hours, search_from)
    end = bisect.bisect_left(hours, search_to)

    for hour in hours[start:end]:
        slot_key = (resource, hour)
        if committed_minutes(schedule.get(slot_key, [])) + duration <= SCANNER_MINUTES_PER_HOUR:
            return {"slot_key": slot_key, "scheduled_datetime": hour}

    return None


def find_same_day_free_slot(row, current_time, schedule, slots_by_resource):
    """
    The free hour nearest to the original one, on the same scanner and the same local
    calendar day, never in the past. Returns the slot key, or None if the day is full.
    """
    resource = row["resource"]
    if resource not in slots_by_resource:
        return None
    duration = int(row["slot_minutes"])
    original_dt = pd.Timestamp(row["Scheduled_Start_Date"])
    original_slot = make_slot_key(resource, original_dt)

    local_day = original_dt.tz_convert(LOCAL_TZ).normalize()
    day_start = local_day.tz_convert("UTC")
    day_end = (local_day + pd.Timedelta(days=1)).tz_convert("UTC")
    earliest = max(day_start, pd.Timestamp(current_time).ceil("h"))

    hours = slots_by_resource[resource]
    lo = bisect.bisect_left(hours, earliest)
    hi = bisect.bisect_left(hours, day_end)
    for hour in sorted(hours[lo:hi], key=lambda h: abs(h - original_dt)):
        slot_key = (resource, hour)
        if slot_key == original_slot:
            continue
        if committed_minutes(schedule.get(slot_key, [])) + duration <= SCANNER_MINUTES_PER_HOUR:
            return slot_key
    return None


def add_historical_booking(row, scenario, current_time, schedule, appt_slot_map,
                           cancel_datetime_by_appt, event_queue, evaluation_end,
                           slots_by_resource):
    appt_id = int(row["appt_id"])
    duration = int(row["slot_minutes"])
    original_dt = pd.Timestamp(row["Scheduled_Start_Date"])
    original_slot = make_slot_key(row["resource"], original_dt)

    hour_bookings = schedule.get(original_slot, [])
    held = committed_minutes(hour_bookings)
    # A patient moved by a policy is flagged is_moved and carries a policy booking type
    policy_in_hour = any(b.get("is_moved") and b.get("booking_type") not in
                         ("historical", "reserved", "same_day_shift")
                         for b in hour_bookings)
    # Historical bookings keep their original hour and clock time, as they did in
    # practice: the centers routinely committed beyond 60 minutes per hour.
    assigned_slot, assigned_dt, booking_type = original_slot, original_dt, "historical"

    if policy_in_hour and held + duration > SCANNER_MINUTES_PER_HOUR:
        # The hour is full because the policy moved a patient into it. A scheduler would
        # offer another hour on the same day, which the patient does not experience as a
        # change of appointment; if the day is full, the booking keeps its hour.
        alt_slot = find_same_day_free_slot(row, current_time, schedule, slots_by_resource)
        if alt_slot is not None:
            assigned_slot = alt_slot
            assigned_dt, _ = assign_start_time(alt_slot[1], schedule.get(alt_slot, []),
                                               duration)
            booking_type = "same_day_shift"

    hist_cancel = row["Historical_Cancelled_Date"]
    assigned_lt = (assigned_dt - pd.Timestamp(row["OrderDate"])).total_seconds() / 86400

    schedule[assigned_slot].append({
        "appt_id": appt_id, "patient_id": row["patient_id"], "OrderDate": row["OrderDate"],
        "Scheduled_Start_Date": assigned_dt, "original_date": original_dt,
        "Type_Procedure": row["Type_Procedure"], "resource": row["resource"],
        "slot_minutes": duration,
        "policy_prob": get_policy_probability(row, scenario, assigned_lt),
        "sim_outcome": row["actual_outcome"], "sim_arrival": int(row["actual_arrival"]),
        "sim_cancel_datetime": hist_cancel if row["actual_outcome"] == "Cancelled" else pd.NaT,
        "booking_type": booking_type, "is_moved": assigned_dt != original_dt,
    })
    appt_slot_map[appt_id] = assigned_slot

    if row["actual_outcome"] == "Cancelled" and pd.notna(hist_cancel):
        cancel_dt = pd.Timestamp(hist_cancel)
        cancel_datetime_by_appt[appt_id] = cancel_dt
        if current_time <= cancel_dt <= evaluation_end:
            heapq.heappush(event_queue, (cancel_dt.value, 0, appt_id, "cancel"))

    return {"booked": True, "displaced": False,
            "same_day_shift": booking_type == "same_day_shift",
            "original_slot": original_slot, "assigned_slot": assigned_slot,
            "assigned_datetime": assigned_dt}


# %% [step_16_find_slot]
# ============================================================
# STEP 16: Find the earliest feasible scanner-hour
#          1. Genuinely free minutes within 7 to 21 days of the request
#          2. Only if none exists: predictive overbooking (S1 to S5)
#
# The rule is identical for every policy; only the arrival probability differs.
# ============================================================
def assign_start_time(hour, bookings, duration):
    """
    Place the exam at a free offset within the hour, so two patients are not booked at
    the same minute unless the hour has no room left. Returns the start time and whether
    it is genuinely parallel to a patient already booked at that minute.
    """
    taken = {pd.Timestamp(b["Scheduled_Start_Date"]) for b in bookings}
    step = max(int(duration), 10)
    for offset in range(0, SCANNER_MINUTES_PER_HOUR, step):
        candidate = hour + pd.Timedelta(minutes=offset)
        if candidate not in taken:
            return candidate, False
    return hour, True


def find_earlier_slot(row, scenario, current_time, schedule, slots_by_resource,
                      max_overload_prob=None, max_bookings_per_slot=None,
                      max_overbook_slots_to_try=100):
    # Read the limits at call time, so a sensitivity run can change them globally
    max_overload_prob = MAX_OVERLOAD_PROB if max_overload_prob is None else max_overload_prob
    max_bookings_per_slot = (MAX_BOOKINGS_PER_SLOT if max_bookings_per_slot is None
                             else max_bookings_per_slot)

    resource = row["resource"]
    if resource not in slots_by_resource:
        return None

    duration = int(row["slot_minutes"])
    original_dt = pd.Timestamp(row["Scheduled_Start_Date"])
    order_dt = pd.Timestamp(row["OrderDate"])
    original_lt = (original_dt - order_dt).total_seconds() / 86400

    if original_lt <= RESERVE_LT_DAYS or row["Type_Procedure"] == "Other":
        return None


    earliest = order_dt + pd.Timedelta(days=WINDOW_MIN_DAYS)
    latest = min(order_dt + pd.Timedelta(days=WINDOW_MAX_DAYS), original_dt)


    if latest <= earliest:
        return None

    hours = slots_by_resource[resource]
    candidates = hours[bisect.bisect_left(hours, earliest.floor("h")):
                       bisect.bisect_left(hours, latest.floor("h"))]

    # ── A. Genuinely free minutes, searched first under every policy ────────
    for hour in candidates:
        new_lt = (hour - order_dt).total_seconds() / 86400
        if not (WINDOW_MIN_DAYS <= new_lt < original_lt):
            continue

        slot_key = (resource, hour)
        bookings = schedule.get(slot_key, [])
        reserve = short_notice_reserve(slot_key, current_time)
        if committed_minutes(bookings) + duration + reserve <= SCANNER_MINUTES_PER_HOUR:
            prob = get_policy_probability(row, scenario, new_lt)
            start_time, is_parallel = assign_start_time(hour, bookings, duration)
            return {"slot_key": slot_key, "new_datetime": hour, "new_start_time": start_time,
                    "is_parallel": is_parallel, "new_LT": new_lt,
                    "capacity": SCANNER_MINUTES_PER_HOUR, "placement_type": "capacity_fill",
                    "policy_probability": prob, "predicted_overload_probability": 0.0,
                    "slot_expected_minutes": sum(
                        p * b["slot_minutes"] for p, b in zip(
                            booking_probabilities_now(bookings, scenario, current_time),
                            bookings)) + prob * duration,
                    "slot_committed_minutes": committed_minutes(bookings) + duration}

     # ── B. No free minutes: S0 and SF stop here, S1 to S5 may overbook ──────
    if scenario in ("S0", "SF"):
        return None

    tried = 0
    for hour in candidates:
        new_lt = (hour - order_dt).total_seconds() / 86400
        if not (WINDOW_MIN_DAYS <= new_lt < original_lt):
            continue

        slot_key = (resource, hour)
        bookings = schedule.get(slot_key, [])
        held = committed_minutes(bookings)
        reserve = short_notice_reserve(slot_key, current_time)
        if held + duration + reserve <= SCANNER_MINUTES_PER_HOUR:     # not an overbooking situation
            continue
        if len(bookings) >= max_bookings_per_slot:
            continue

        tried += 1
        prob = get_policy_probability(row, scenario, new_lt)
        durations = [b["slot_minutes"] for b in bookings]
        held_probs = booking_probabilities_now(bookings, scenario, current_time)

        # Expected scanned minutes use the raw probabilities; the conservative
        # rounding applies only to the tail-risk calculation below
        expected = sum(p * m for p, m in zip(held_probs, durations)) + prob * duration
        sn_dist = short_notice_distribution(slot_key, current_time)
        sn_expected = sum(m * q for m, q in sn_dist.items())
        if expected + sn_expected >= SCANNER_MINUTES_PER_HOUR:
            if tried >= max_overbook_slots_to_try:
                break
            continue

        # Tail risk with the short-notice demand still to arrive as a random load,
        # from its 2022 distribution for this scanner, weekday and shift
        overload_prob = calculate_overload_probability(
            [probability_conservative(p) for p in held_probs]
            + [probability_conservative(prob)],
            durations + [duration], SCANNER_MINUTES_PER_HOUR, base_dist=sn_dist)

        if overload_prob <= max_overload_prob:
            start_time, is_parallel = assign_start_time(hour, bookings, duration)
            return {"slot_key": slot_key, "new_datetime": hour, "new_start_time": start_time,
                    "is_parallel": is_parallel, "new_LT": new_lt,
                    "capacity": SCANNER_MINUTES_PER_HOUR, "placement_type": "overbook",
                    "policy_probability": prob,
                    "predicted_overload_probability": overload_prob,
                    "slot_expected_minutes": expected,
                    "slot_committed_minutes": held + duration}

        if tried >= max_overbook_slots_to_try:
            break

    return None


# %% [step_17_apply_move]
# ============================================================
# STEP 17: Apply a successful move to an earlier scanner-hour
# ============================================================
def apply_earlier_rescheduling(row, scenario, current_time, candidate, schedule, appt_slot_map,
                               cancel_datetime_by_appt, common_draws, event_queue, reschedule_log):
    appt_id = int(row["appt_id"] if "appt_id" in row.index else row.name)
    if appt_slot_map.get(appt_id) is None:
        return False

    original_dt = pd.Timestamp(row["Scheduled_Start_Date"])
    new_dt = pd.Timestamp(candidate["new_start_time"])     # a free minute within the hour
    if new_dt >= original_dt:
        return False

    remove_booking_from_schedule(appt_id, schedule, appt_slot_map)
    cancel_datetime_by_appt.pop(appt_id, None)     # the historical trajectory is replaced

    state = simulate_patient_outcome(row, new_dt, common_draws)
    new_slot = candidate["slot_key"]

    schedule[new_slot].append({
        "appt_id": appt_id, "patient_id": row["patient_id"], "OrderDate": row["OrderDate"],
        "Scheduled_Start_Date": new_dt, "original_date": original_dt,
        "Type_Procedure": row["Type_Procedure"], "resource": row["resource"],
        "slot_minutes": int(row["slot_minutes"]),
        "policy_prob": candidate["policy_probability"],
        "sim_outcome": state["sim_outcome"], "sim_arrival": state["sim_arrival"],
        "sim_cancel_datetime": state["sim_cancel_datetime"],
        "booking_type": candidate["placement_type"], "is_moved": True,
    })
    appt_slot_map[appt_id] = new_slot

    if state["sim_outcome"] == "Cancelled" and pd.notna(state["sim_cancel_datetime"]):
        cancel_dt = pd.Timestamp(state["sim_cancel_datetime"])
        if cancel_dt <= current_time:
            remove_booking_from_schedule(appt_id, schedule, appt_slot_map)
        else:
            cancel_datetime_by_appt[appt_id] = cancel_dt
            heapq.heappush(event_queue, (cancel_dt.value, 0, appt_id, "cancel"))

    original_lt = (original_dt - row["OrderDate"]).total_seconds() / 86400
    reschedule_log.append({
        "appt_id": appt_id, "Scenario": scenario, "Type_Procedure": row["Type_Procedure"],
        "resource": row["resource"], "from": original_dt, "to": new_dt, "slot_key": new_slot,
        "slot_minutes": int(row["slot_minutes"]),
        "baseline_capacity": candidate["capacity"],
        "placement_type": candidate["placement_type"],
        "is_parallel": candidate["is_parallel"],
        "original_LT": original_lt, "new_LT": candidate["new_LT"],
        "LT_reduction": original_lt - candidate["new_LT"],
        "policy_probability": candidate["policy_probability"],
        "predicted_overload_probability": candidate["predicted_overload_probability"],
        "slot_expected_minutes": candidate["slot_expected_minutes"],
        "slot_committed_minutes": candidate["slot_committed_minutes"],
        "active_bookings_after": len(schedule[new_slot]),
        "committed_minutes_after": committed_minutes(schedule[new_slot]),
        "sim_outcome": state["sim_outcome"], "sim_arrival": state["sim_arrival"],
    })
    return True


# %% [step_18_evaluation]
# ============================================================
# STEP 18: Evaluate scanner utilization and realized overload, in minutes
#
# Utilization counts at most 60 minutes in each scanner-hour: minutes performed
# beyond the hour are overtime, not used capacity, and are reported separately
# as excess minutes. Utilization and the idle share therefore sum to 100%.
# Commitment is measured in standard durations, which is what the schedule reserved.
# ============================================================
def evaluate_slot_utilization(schedule, capacity_slots, evaluation_start, evaluation_end,
                              reschedule_log):
    start = pd.Timestamp(evaluation_start)
    end = pd.Timestamp(evaluation_end)
    eval_slots = [s for s in capacity_slots if start <= s[1] <= end]

    performed, committed = {}, {}
    for slot in eval_slots:
        bookings = schedule.get(slot, [])
        performed[slot] = sum(b["slot_minutes"]
                              for b in bookings if int(b["sim_arrival"]) == 1)
        committed[slot] = committed_minutes(bookings)

    n_slots = len(eval_slots)
    available = n_slots * SCANNER_MINUTES_PER_HOUR
    performed_total = sum(performed.values())
    # Minutes used within the hour: overtime beyond 60 minutes is not utilization
    within_total = sum(min(performed[s], SCANNER_MINUTES_PER_HOUR) for s in eval_slots)

    overloaded = sum(performed[s] > SCANNER_MINUTES_PER_HOUR for s in eval_slots)
    excess = sum(max(performed[s] - SCANNER_MINUTES_PER_HOUR, 0) for s in eval_slots)

    overbooked = (set(reschedule_log.loc[reschedule_log["placement_type"] == "overbook", "slot_key"])
                  if len(reschedule_log) else set())
    policy_slots = overbooked & set(eval_slots)
    overload_in_policy = sum(performed[s] > SCANNER_MINUTES_PER_HOUR for s in policy_slots)

    return {
        "capacity_slots": n_slots,
        "total_capacity_units": available,
        "utilized_slots": sum(performed[s] > 0 for s in eval_slots),
        "utilized_capacity_units": within_total,
        "slot_utilization_rate": (sum(performed[s] > 0 for s in eval_slots) / n_slots) if n_slots else 0,
        "capacity_utilization_rate": within_total / available if available else 0,
        "performed_minutes_total": performed_total,
        "performed_minutes_rate": performed_total / available if available else 0,
        "idle_minutes": available - within_total,
        "committed_minutes_rate": sum(committed.values()) / available if available else 0,
        "simulated_arrivals": sum(1 for s in eval_slots for b in schedule.get(s, [])
                                  if int(b["sim_arrival"]) == 1),
        "actual_overload_slots": overloaded,
        "actual_overload_rate_all_slots": overloaded / n_slots if n_slots else 0,
        "excess_arrivals_beyond_capacity": excess,
        "policy_overbooked_slots": len(policy_slots),
        "actual_overload_in_policy_slots": overload_in_policy,
        "actual_overload_rate_policy_slots":
            overload_in_policy / len(policy_slots) if policy_slots else 0,
    }


# %% [step_19_run_scenario]
# ============================================================
# STEP 19: Run one scenario
#
# S0 = the observed historical schedule, exactly as it occurred
# S1 to S3 = dynamic chronological counterfactual simulation
#
# Capacity is measured in scanner minutes: one slot is one scanner for one
# clock hour, and its capacity is SCANNER_MINUTES_PER_HOUR.
# ============================================================

DISPLACED_LOGS = {}      # displaced historical bookings, by scenario, for diagnosis

def run_scenario(appointments_df, scenario, common_draws, simulation_start="2023-01-01",
                 simulation_end=None, process_days=None, followup_days=30):
    simulation_start = pd.Timestamp(simulation_start)
    if simulation_start.tzinfo is None:
        simulation_start = simulation_start.tz_localize("UTC")

    # ── Time horizons ───────────────────────────────────────────────────────
    if process_days is not None:
        request_end = simulation_start + pd.Timedelta(days=process_days)
        evaluation_end = request_end + pd.Timedelta(days=followup_days)
    else:
        evaluation_end = pd.Timestamp(simulation_end if simulation_end is not None
                                      else appointments_df["Scheduled_Start_Date"].max())
        if evaluation_end.tzinfo is None:
            evaluation_end = evaluation_end.tz_localize("UTC")
        request_end = evaluation_end

    print(f"\nRequest-processing window: {simulation_start:%Y-%m-%d} to {request_end:%Y-%m-%d}")
    print(f"Evaluation window:         {simulation_start:%Y-%m-%d} to {evaluation_end:%Y-%m-%d}")

    if scenario == "S0":
        print("\nS0 is the observed historical schedule. No appointment is moved and no "
              "overbooking policy is applied.")
    else:
        print("\nScheduling rule: genuinely free scanner minutes are searched first, within "
              f"{WINDOW_MIN_DAYS} to {WINDOW_MAX_DAYS} days of the request.")
        print("Predictive overbooking is considered only when no free minutes exist anywhere "
              "in that window.")

    # ── Request population and diagnostics ──────────────────────────────────
    request_population = appointments_df[
        (appointments_df["OrderDate"] >= simulation_start)
        & (appointments_df["OrderDate"] <= request_end)].copy()
    request_population["original_LT_days"] = (
        (request_population["Scheduled_Start_Date"] - request_population["OrderDate"])
        .dt.total_seconds() / 86400)

    eligible_request_population = request_population[
        (request_population["original_LT_days"] > RESERVE_LT_DAYS)
        & (request_population["Type_Procedure"] != "Other")].copy()

    n_requests_total = len(request_population)
    n_requests_beyond = int((request_population["Scheduled_Start_Date"] > evaluation_end).sum())
    n_eligible_total = len(eligible_request_population)
    n_eligible_beyond = int((eligible_request_population["Scheduled_Start_Date"]
                             > evaluation_end).sum())
    pct_requests_beyond = n_requests_beyond / n_requests_total if n_requests_total else 0
    pct_eligible_beyond = n_eligible_beyond / n_eligible_total if n_eligible_total else 0

    print(f"\nRequests arriving during the intervention window:  {n_requests_total:,}")
    print(f"Original appointments beyond the evaluation end:   {n_requests_beyond:,} "
          f"({pct_requests_beyond:.2%})")
    print(f"Eligible requests under the scheduling rules:      {n_eligible_total:,}")
    print(f"Eligible with an appointment beyond the end:       {n_eligible_beyond:,} "
          f"({pct_eligible_beyond:.2%})")

    # ── Capacity calendar ───────────────────────────────────────────────────
    capacity_slots, slots_by_resource = build_capacity_calendar(appointments_df)

    # ── Historical baseline within the same window ──────────────────────────
    eval_slots = [s for s in capacity_slots if simulation_start <= s[1] <= evaluation_end]
    eval_slot_set = set(eval_slots)

    hist = appointments_df[[make_slot_key(r, d) in eval_slot_set for r, d in
                            zip(appointments_df["resource"],
                                appointments_df["Scheduled_Start_Date"])]].copy()


    performed_by_slot, committed_by_slot = defaultdict(int), defaultdict(int)
    for r, d, m, a in zip(hist["resource"], hist["Scheduled_Start_Date"],
                          hist["slot_minutes"], hist["actual_arrival"]):
        slot = make_slot_key(r, d)
        committed_by_slot[slot] += int(m)
        if int(a) == 1:
            performed_by_slot[slot] += int(m)      # standard duration, as in the capacity table


    baseline_capacity_units = len(eval_slots) * SCANNER_MINUTES_PER_HOUR
    baseline_performed = sum(performed_by_slot.values())

    # Minutes used within the hour, the same definition as evaluate_slot_utilization()
    baseline_within = sum(min(performed_by_slot.get(s, 0), SCANNER_MINUTES_PER_HOUR)
                          for s in eval_slots)


    baseline_committed = sum(committed_by_slot.values())
    baseline_utilized_slots = sum(performed_by_slot.get(s, 0) > 0 for s in eval_slots)
    baseline_overloaded_slots = sum(performed_by_slot.get(s, 0) > SCANNER_MINUTES_PER_HOUR
                                    for s in eval_slots)
    baseline_excess = sum(max(performed_by_slot.get(s, 0) - SCANNER_MINUTES_PER_HOUR, 0)
                          for s in eval_slots)

    baseline_cancellation_events = int((
        appointments_df["actual_outcome"].eq("Cancelled")
        & appointments_df["Historical_Cancelled_Date"].notna()
        & appointments_df["Historical_Cancelled_Date"].between(simulation_start,
                                                               evaluation_end)).sum())

    baseline_metrics = {
        "baseline_reservations": len(hist),
        "baseline_slots": len(eval_slots),
        "baseline_capacity_units": baseline_capacity_units,
        "baseline_utilized_slots": baseline_utilized_slots,
        "baseline_slot_utilization":
            baseline_utilized_slots / len(eval_slots) if eval_slots else 0,
        "baseline_utilized_capacity_units": baseline_within,
        "baseline_capacity_utilization":
            baseline_within / baseline_capacity_units if baseline_capacity_units else 0,
        "baseline_performed_minutes_rate":
            baseline_performed / baseline_capacity_units if baseline_capacity_units else 0,
        "baseline_committed_minutes_rate":
            baseline_committed / baseline_capacity_units if baseline_capacity_units else 0,
        "baseline_overloaded_slots": baseline_overloaded_slots,
        "baseline_excess_arrivals": baseline_excess,
    }

    print("\nHISTORICAL BASELINE, OBSERVED DATA")
    print("=" * 80)
    print(f"Reservations in the evaluation window:   {len(hist):,}")
    print(f"Operating scanner-hours:                 {len(eval_slots):,}")
    print(f"Available scanner minutes:               {baseline_capacity_units:,}")
    print(f"Cancellation events in the window:       {baseline_cancellation_events:,}")
    print(f"\nMinutes committed at the exam time:      {baseline_committed:,} "
          f"({baseline_metrics['baseline_committed_minutes_rate']:.2%})")
    print(f"Minutes actually performed:              {baseline_performed:,} "
          f"({baseline_metrics['baseline_performed_minutes_rate']:.2%})")
    print(f"Minutes used within the hour:            {baseline_within:,} "
          f"({baseline_metrics['baseline_capacity_utilization']:.2%})")
    print(f"Scanner-hours with any exam performed:   {baseline_utilized_slots:,} "
          f"({baseline_metrics['baseline_slot_utilization']:.2%})")
    print(f"Scanner-hours above 60 minutes:          {baseline_overloaded_slots:,}")
    print(f"Excess minutes beyond capacity:          {baseline_excess:,}")

    # ========================================================================
    # S0: the observed historical schedule, with no intervention
    # ========================================================================
    if scenario == "S0":
        mean_original_LT = (eligible_request_population["original_LT_days"].mean()
                            if n_eligible_total else 0)

        schedule = defaultdict(list)
        for _, r in hist.iterrows():
            schedule[make_slot_key(r["resource"], r["Scheduled_Start_Date"])].append({
                "appt_id": int(r["appt_id"]), "patient_id": r["patient_id"],
                "OrderDate": r["OrderDate"],
                "Scheduled_Start_Date": r["Scheduled_Start_Date"],
                "original_date": r["Scheduled_Start_Date"],
                "Type_Procedure": r["Type_Procedure"], "resource": r["resource"],
                "slot_minutes": int(r["slot_minutes"]),
                "sim_outcome": r["actual_outcome"], "sim_arrival": int(r["actual_arrival"]),
                "booking_type": "historical", "is_moved": False,
            })

        result = {
            "Scenario": scenario, "Scenario_Description": SCENARIO_LABELS[scenario],
            "simulation_start": simulation_start, "request_end": request_end,
            "evaluation_end": evaluation_end,

            "requests_in_request_window": n_requests_total,
            "requests_beyond_evaluation_horizon": n_requests_beyond,
            "requests_beyond_evaluation_horizon_pct": pct_requests_beyond,
            "eligible_requests_diagnostic": n_eligible_total,
            "eligible_beyond_evaluation_horizon": n_eligible_beyond,
            "eligible_beyond_evaluation_horizon_pct": pct_eligible_beyond,

            "calendar_only_requests": 0, "displaced_historical_bookings": 0,
            "unplaced_historical_bookings": 0,
            "processed_requests": n_requests_total, "eligible_requests": n_eligible_total,
            "cancelled_before_request": 0,

            "successful_reschedules": 0, "success_rate_eligible": 0,
            "capacity_fill_reschedules": 0, "overbooking_reschedules": 0,
            "overbooking_share_reschedules": 0,

            "mean_original_LT": mean_original_LT, "mean_new_LT": mean_original_LT,
            "mean_LT_reduction": 0,
            "mean_original_LT_all_eligible": mean_original_LT,
            "mean_final_LT_all_eligible": mean_original_LT,
            "mean_LT_reduction_all_eligible": 0, "median_LT_reduction_all_eligible": 0,
            "mean_relative_LT_reduction_all_eligible": 0,

            "mean_predicted_overload": 0,
            "weighted_predicted_overload_risk_all_reschedules": 0,
            "cumulative_predicted_overload_exposure": 0, "max_predicted_overload": 0,
            "max_active_bookings_in_slot": 0,

            **baseline_metrics,

            "utilized_slots": baseline_utilized_slots,
            "slot_utilization_rate": baseline_metrics["baseline_slot_utilization"],
            "capacity_units": baseline_capacity_units,
             "utilized_capacity_units": baseline_within,
            "performed_minutes_total": baseline_performed,
            "performed_minutes_rate": baseline_metrics["baseline_performed_minutes_rate"],
            "idle_minutes": baseline_capacity_units - baseline_within,
            "capacity_utilization_rate": baseline_metrics["baseline_capacity_utilization"],
            "committed_minutes_rate": baseline_metrics["baseline_committed_minutes_rate"],
            "simulated_arrivals": int(hist["actual_arrival"].sum()),
            "actual_overload_slots": baseline_overloaded_slots,
            "actual_overload_rate_all_slots":
                baseline_overloaded_slots / len(eval_slots) if eval_slots else 0,
            "policy_overbooked_slots": 0, "actual_overload_in_policy_slots": 0,
            "actual_overload_rate_policy_slots": 0,
            "excess_arrivals_beyond_capacity": baseline_excess,
        }

        print("\nS0, OBSERVED HISTORICAL SCHEDULE")
        print("=" * 80)
        print("No appointment was moved, no predictive overbooking was applied, "
              "and no historical booking was displaced.")
        print(f"Mean historical LT of eligible requests: {mean_original_LT:.2f} days")
        print(f"Scanner utilization: {baseline_metrics['baseline_capacity_utilization']:.2%}")
        print(f"Scanner-hours above capacity: {baseline_overloaded_slots:,}")

        return result, pd.DataFrame(), schedule

    # ========================================================================
    # S1 to S3: dynamic counterfactual simulation
    # ========================================================================
    schedule, appt_slot_map, cancel_datetime_by_appt = build_historical_baseline_schedule(
        appointments_df=appointments_df, scenario=scenario,
        simulation_start=simulation_start, evaluation_end=evaluation_end)

    event_queue = build_event_queue(
        appointments_df=appointments_df, simulation_start=simulation_start,
        request_end=evaluation_end, evaluation_end=evaluation_end,
        cancel_datetime_by_appt=cancel_datetime_by_appt)

    rows_by_id = appointments_df.set_index("appt_id", drop=False)
    reschedule_log = []
    processed_requests = eligible_requests = cancelled_before_request = 0
    calendar_only_requests = displaced_historical_bookings = unplaced_historical_bookings = 0

    displaced_log = []

    dropped_rebookings = set()      # later records of a need whose patient was moved

    same_day_shifts = 0

    # ── Event loop ──────────────────────────────────────────────────────────
    while event_queue:
        event_value, _, appt_id, event_type = heapq.heappop(event_queue)
        current_time = pd.Timestamp(event_value, tz="UTC")
        if current_time > evaluation_end:
            break

        if event_type == "cancel":
            apply_cancellation_event(appt_id=appt_id, event_datetime=current_time,
                                     schedule=schedule, appt_slot_map=appt_slot_map,
                                     cancel_datetime_by_appt=cancel_datetime_by_appt)
            continue

        if appt_id in dropped_rebookings:
            continue                    # this rebooking would not have happened


        if appt_id in RESERVED_APPT_IDS:
            # Protected booking, already in place; counted as a processed request
            if current_time <= request_end:
                processed_requests += 1
            continue

        if appt_id not in rows_by_id.index or appt_id in appt_slot_map:
            continue
        row = rows_by_id.loc[appt_id]

        booking_result = add_historical_booking(
            row=row, scenario=scenario, current_time=current_time, schedule=schedule,
            appt_slot_map=appt_slot_map, cancel_datetime_by_appt=cancel_datetime_by_appt,
            event_queue=event_queue, evaluation_end=evaluation_end,
            slots_by_resource=slots_by_resource)

        if not booking_result["booked"]:
            unplaced_historical_bookings += 1
            continue
        if booking_result["displaced"]:
            displaced_historical_bookings += 1
            hour = schedule.get(booking_result["original_slot"], [])
            displaced_log.append({
                "appt_id": appt_id,
                "original_LT_days": (row["Scheduled_Start_Date"] - row["OrderDate"]).total_seconds() / 86400,
                # Same hour, other start minute, is not a real displacement
                "same_hour": booking_result["assigned_slot"] == booking_result["original_slot"],
                "delay_days": (pd.Timestamp(booking_result["assigned_datetime"])
                               - pd.Timestamp(row["Scheduled_Start_Date"])).total_seconds() / 86400,
                # Did a patient moved by the policy take room in the original hour?
                "hour_has_policy_move": any(b.get("booking_type") in ("capacity_fill", "overbook")
                                            for b in hour),
                "calendar_only": current_time > request_end,
            })

        if booking_result.get("same_day_shift"):
            same_day_shifts += 1

        if current_time > request_end:          # calendar reconstruction only
            calendar_only_requests += 1
            continue

        processed_requests += 1

        original_lt = (row["Scheduled_Start_Date"] - row["OrderDate"]).total_seconds() / 86400
        if original_lt <= RESERVE_LT_DAYS or row["Type_Procedure"] == "Other":
            continue
        eligible_requests += 1

        candidate = find_earlier_slot(row=row, scenario=scenario, current_time=current_time,
                                      schedule=schedule, slots_by_resource=slots_by_resource)
        if candidate is None:
            continue

#         apply_earlier_rescheduling(
#             row=row, scenario=scenario, current_time=current_time, candidate=candidate,
#             schedule=schedule, appt_slot_map=appt_slot_map,
#             cancel_datetime_by_appt=cancel_datetime_by_appt, common_draws=common_draws,
#             event_queue=event_queue, reschedule_log=reschedule_log)


        moved_ok = apply_earlier_rescheduling(
            row=row, scenario=scenario, current_time=current_time, candidate=candidate,
            schedule=schedule, appt_slot_map=appt_slot_map,
            cancel_datetime_by_appt=cancel_datetime_by_appt, common_draws=common_draws,
            event_queue=event_queue, reschedule_log=reschedule_log)
        if moved_ok:
            # The patient now holds an earlier appointment, so the later
            # cancel-and-rebook records of the same need are removed
            for later_id in LATER_IN_NEED.get(appt_id, ()):
                if later_id in RESERVED_APPT_IDS and later_id in appt_slot_map:
                    # A protected rebooking already holds its slot: release it,
                    # since the patient no longer needs it
                    remove_booking_from_schedule(later_id, schedule, appt_slot_map)
                    cancel_datetime_by_appt.pop(later_id, None)
                    dropped_rebookings.add(later_id)
                elif later_id not in appt_slot_map:
                    dropped_rebookings.add(later_id)

    log = pd.DataFrame(reschedule_log)

    chained = log["appt_id"].isin(LATER_IN_NEED.keys()) if len(log) else pd.Series(dtype=bool)
    n_chain_moves = int(chained.sum()) if len(log) else 0
    n_chain_lost = (int((chained & log["sim_outcome"].eq("Cancelled")).sum())
                    if len(log) else 0)
    print(f"Later rebookings removed (patient already moved):     {len(dropped_rebookings):,}")
    print(f"Moved patients whose need had later rebookings:        {n_chain_moves:,}")
    print(f"  of these, simulated as cancelled (need not served):  {n_chain_lost:,}")
    print(f"Historical bookings shifted within the same day:      {same_day_shifts:,}")

    print(f"\nCalendar-only booking events after the intervention window: "
          f"{calendar_only_requests:,}")
    print(f"Historical bookings displaced because the hour was full: "
          f"{displaced_historical_bookings:,}")
    print(f"Historical bookings with no free alternative:              "
          f"{unplaced_historical_bookings:,}")

    utilization = evaluate_slot_utilization(
        schedule=schedule, capacity_slots=capacity_slots,
        evaluation_start=simulation_start, evaluation_end=evaluation_end, reschedule_log=log)

    # ── Lead-time metrics ───────────────────────────────────────────────────
    metric_log = log.copy() if len(log) else pd.DataFrame()
    successful = len(metric_log)

    eligible_lt = eligible_request_population[["appt_id", "original_LT_days"]].copy()
    eligible_lt = eligible_lt[~eligible_lt["appt_id"].isin(dropped_rebookings)]
    if successful:
        moved = (metric_log[["appt_id", "new_LT"]].drop_duplicates(subset="appt_id", keep="last")
                 .rename(columns={"new_LT": "final_LT_days"}))
        eligible_lt = eligible_lt.merge(moved, on="appt_id", how="left")
    else:
        eligible_lt["final_LT_days"] = np.nan

    eligible_lt["final_LT_days"] = eligible_lt["final_LT_days"].fillna(
        eligible_lt["original_LT_days"])
    eligible_lt["LT_reduction_days"] = (eligible_lt["original_LT_days"]
                                        - eligible_lt["final_LT_days"])

    has_eligible = len(eligible_lt) > 0
    mean_original_LT_all = eligible_lt["original_LT_days"].mean() if has_eligible else 0
    mean_final_LT_all = eligible_lt["final_LT_days"].mean() if has_eligible else 0
    mean_reduction_all = eligible_lt["LT_reduction_days"].mean() if has_eligible else 0
    median_reduction_all = eligible_lt["LT_reduction_days"].median() if has_eligible else 0
    # Reduction relative to each patient's original wait
    rel = eligible_lt["LT_reduction_days"] / eligible_lt["original_LT_days"].clip(lower=1)
    mean_relative_reduction_all = rel.mean() if has_eligible else 0
    # ── Rescheduling counts and predicted risk ──────────────────────────────
    capacity_fills = int((metric_log["placement_type"] == "capacity_fill").sum()) if successful else 0
    overbook_moves = int((metric_log["placement_type"] == "overbook").sum()) if successful else 0
    overbook_log = (metric_log[metric_log["placement_type"] == "overbook"]
                    if successful else pd.DataFrame())

    result = {
        "Scenario": scenario, "Scenario_Description": SCENARIO_LABELS[scenario],
        "simulation_start": simulation_start, "request_end": request_end,
        "evaluation_end": evaluation_end,

        "requests_in_request_window": n_requests_total,
        "requests_beyond_evaluation_horizon": n_requests_beyond,
        "requests_beyond_evaluation_horizon_pct": pct_requests_beyond,
        "eligible_requests_diagnostic": n_eligible_total,
        "eligible_beyond_evaluation_horizon": n_eligible_beyond,
        "eligible_beyond_evaluation_horizon_pct": pct_eligible_beyond,

        "calendar_only_requests": calendar_only_requests,
        "displaced_historical_bookings": displaced_historical_bookings,
        "removed_rebookings": len(dropped_rebookings),
        "same_day_shifts": same_day_shifts,
        "moved_with_later_rebookings": n_chain_moves,
        "moved_with_later_rebookings_cancelled": n_chain_lost,
        "unplaced_historical_bookings": unplaced_historical_bookings,

        "processed_requests": processed_requests, "eligible_requests": eligible_requests,
        "cancelled_before_request": cancelled_before_request,

        "successful_reschedules": successful,
        "success_rate_eligible": successful / eligible_requests if eligible_requests else 0,
        "capacity_fill_reschedules": capacity_fills,
        "overbooking_reschedules": overbook_moves,
        "overbooking_share_reschedules": overbook_moves / successful if successful else 0,

        "mean_original_LT": metric_log["original_LT"].mean() if successful else 0,
        "mean_new_LT": metric_log["new_LT"].mean() if successful else 0,
        "mean_LT_reduction": metric_log["LT_reduction"].mean() if successful else 0,

        "mean_original_LT_all_eligible": mean_original_LT_all,
        "mean_final_LT_all_eligible": mean_final_LT_all,
        "mean_LT_reduction_all_eligible": mean_reduction_all,
        "median_LT_reduction_all_eligible": median_reduction_all,
        "mean_relative_LT_reduction_all_eligible": mean_relative_reduction_all,

        "mean_predicted_overload":
            overbook_log["predicted_overload_probability"].mean() if len(overbook_log) else 0,
        "weighted_predicted_overload_risk_all_reschedules":
            metric_log["predicted_overload_probability"].sum() / successful if successful else 0,
        "cumulative_predicted_overload_exposure":
            metric_log["predicted_overload_probability"].sum() if successful else 0,
        "max_predicted_overload":
            overbook_log["predicted_overload_probability"].max() if len(overbook_log) else 0,
        "max_active_bookings_in_slot":
            metric_log["active_bookings_after"].max() if successful else 0,
        "max_committed_minutes_in_slot":
            metric_log["committed_minutes_after"].max() if successful else 0,

        **baseline_metrics,
        **utilization,
    }
    DISPLACED_LOGS[scenario] = pd.DataFrame(displaced_log)
    return result, metric_log, schedule


# %% [engine_check]
# ============================================================
# VALIDATION: with every move disabled, S3 must reproduce S0 exactly
# ============================================================
_find_earlier_slot_original = find_earlier_slot
find_earlier_slot = lambda *args, **kwargs: None          # disable every move
try:
    draws = create_common_random_draws(appointments_df, seed=2026)
    check_res, check_log, check_sched = run_scenario(appointments_df, "S3", draws,
                                                     simulation_start="2023-01-01",
                                                     process_days=90, followup_days=30)
finally:
    find_earlier_slot = _find_earlier_slot_original       # always restore the real function

print("\nVALIDATION, NO MOVES (must equal S0)")
print("=" * 80)
for k in ["actual_overload_slots", "capacity_utilization_rate",
          "excess_arrivals_beyond_capacity", "displaced_historical_bookings",
          "same_day_shifts"]:
    if k in check_res:
        print(f"  {k:<36} {check_res[k]}")


# %% [step_20_functions]
# ============================================================
# STEP 20: Run S0 to S5 and display the benefit-risk comparison
# ============================================================
def display_scenario_comparison(results_df):
    """Benefit and risk by policy, in scanner minutes. One column per scenario."""
    df = results_df.reset_index() if "Scenario" not in results_df.columns else results_df
    S0 = df.loc[df["Scenario"] == "S0"].iloc[0]

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Scenario": r["Scenario_Description"],

            # Requests and rescheduling
            "Processed requests (n)": r["processed_requests"],
            "Eligible for an earlier appointment (n)": r["eligible_requests"],
            "Earlier reschedules (n)": r["successful_reschedules"],
            "Earlier reschedules among eligible (%)": r["success_rate_eligible"] * 100,
            "Reschedules into free minutes (n)": r["capacity_fill_reschedules"],
            "Reschedules using overbooking (n)": r["overbooking_reschedules"],
            "Overbooking share of reschedules (%)": r["overbooking_share_reschedules"] * 100,

            # Lead time, successful moves only
            "Mean original LT, moves (days)": r["mean_original_LT"],
            "Mean new LT, moves (days)": r["mean_new_LT"],
            "Mean LT reduction, moves (days)": r["mean_LT_reduction"],

            # Lead time, all eligible requests
            "Mean original LT, all eligible (days)": r["mean_original_LT_all_eligible"],
            "Mean final LT, all eligible (days)": r["mean_final_LT_all_eligible"],
            "Mean LT reduction, all eligible (days)": r["mean_LT_reduction_all_eligible"],
            "Median LT reduction, all eligible (days)": r["median_LT_reduction_all_eligible"],

            # Historical baseline in the same window
            "Scanner-hours in the window (n)": r["baseline_slots"],
            "Available scanner minutes (n)": r["baseline_capacity_units"],
            "Baseline minutes committed (%)": r["baseline_committed_minutes_rate"] * 100,
             "Baseline utilization, within the hour (%)": r["baseline_capacity_utilization"] * 100,
            "Baseline scanner-hours above capacity (n)": r["baseline_overloaded_slots"],

            # Utilization after the policy
            "Post-policy minutes committed (%)": r["committed_minutes_rate"] * 100,
            "Post-policy utilization, within the hour (%)": r["capacity_utilization_rate"] * 100,
            "Post-policy minutes performed, incl. beyond the hour (%)":
                r["performed_minutes_rate"] * 100,
            "Scanner-hours with any exam (%)": r["slot_utilization_rate"] * 100,
            "Utilization gain vs the baseline (pp)":
                (r["capacity_utilization_rate"] - r["baseline_capacity_utilization"]) * 100,
            "Utilization gain vs S0 (pp)":
                (r["capacity_utilization_rate"] - S0["capacity_utilization_rate"]) * 100,
            "Additional minutes used within the hour vs S0 (n)":
                r["utilized_capacity_units"] - S0["utilized_capacity_units"],

            # Predicted risk
            "Mean predicted overload risk, overbooked hours (%)": r["mean_predicted_overload"] * 100,
            "Weighted predicted overload risk, all moves (%)":
                r["weighted_predicted_overload_risk_all_reschedules"] * 100,
            "Cumulative predicted overload exposure": r["cumulative_predicted_overload_exposure"],
            "Maximum predicted overload risk (%)": r["max_predicted_overload"] * 100,

            # Realized overload
            "Scanner-hours above capacity (n)": r["actual_overload_slots"],
            "Additional overloaded hours vs S0":
                r["actual_overload_slots"] - S0["actual_overload_slots"],
            "Overloaded share of all hours (%)": r["actual_overload_rate_all_slots"] * 100,
            "Hours explicitly overbooked by the policy (n)": r["policy_overbooked_slots"],
            "Overloaded share of policy hours (%)": r["actual_overload_rate_policy_slots"] * 100,
            "Excess minutes beyond capacity (n)": r["excess_arrivals_beyond_capacity"],
            "Additional excess minutes vs S0":
                r["excess_arrivals_beyond_capacity"] - S0["excess_arrivals_beyond_capacity"],
            "Maximum bookings in one scanner-hour": r["max_active_bookings_in_slot"],
        })

    comparison = pd.DataFrame(rows).set_index("Scenario").T

    print("\nBENEFIT AND RISK BY SCHEDULING POLICY")
    print("=" * 90)
    print("Capacity is measured in scanner minutes; one slot is one scanner for one hour.")
    print(f"Capacity per scanner-hour: {SCANNER_MINUTES_PER_HOUR} minutes")
    print(f"Maximum bookings per scanner-hour: {MAX_BOOKINGS_PER_SLOT}")
    print(f"Maximum predicted overload probability: {MAX_OVERLOAD_PROB:.0%}")
    print("Overbooking also requires the expected scanned minutes to stay below the hour.")
    display(comparison.round(3))
    return comparison


def run_all_scenarios(appointments_df, simulation_start="2023-01-01", simulation_end=None,
                      process_days=None, followup_days=30, seed=2026):
    """Run every scheduling policy on the same population with the same random draws."""
    common_draws = create_common_random_draws(appointments_df, seed=seed)
    results, logs, schedules = [], {}, {}

    for scenario in ALL_SCENARIOS:
        print("\n" + "=" * 90)
        print(f"{scenario}: {SCENARIO_LABELS[scenario]}")
        print("=" * 90)

        t0 = time.time()
        result, log, schedule = run_scenario(
            appointments_df=appointments_df, scenario=scenario, common_draws=common_draws,
            simulation_start=simulation_start, simulation_end=simulation_end,
            process_days=process_days, followup_days=followup_days)
        result["runtime_seconds"] = round(time.time() - t0, 1)

        results.append(result)
        logs[scenario] = log
        schedules[scenario] = schedule

        print(f"\nRequests processed:                {result['processed_requests']:,}")
        print(f"Eligible for an earlier appointment: {result['eligible_requests']:,}")
        print(f"Successfully moved earlier:        {result['successful_reschedules']:,}")
        print(f"  Into free minutes:               {result['capacity_fill_reschedules']:,}")
        print(f"  Via predictive overbooking:      {result['overbooking_reschedules']:,}")
        print(f"Successful among eligible:         {result['success_rate_eligible']:.2%}")

        print("\nLEAD TIME, SUCCESSFUL MOVES")
        print(f"Mean original LT: {result['mean_original_LT']:.2f} days | "
              f"mean new LT: {result['mean_new_LT']:.2f} | "
              f"reduction: {result['mean_LT_reduction']:.2f}")

        print("LEAD TIME, ALL ELIGIBLE REQUESTS")
        print(f"Mean original LT: {result['mean_original_LT_all_eligible']:.2f} days | "
              f"mean final LT: {result['mean_final_LT_all_eligible']:.2f} | "
              f"reduction: {result['mean_LT_reduction_all_eligible']:.2f} "
              f"(median {result['median_LT_reduction_all_eligible']:.2f})")

        print("\nSCANNER UTILIZATION")
        print(f"Baseline minutes performed:        {result['baseline_capacity_utilization']:.2%}")
        print(f"Post-policy minutes performed:     {result['capacity_utilization_rate']:.2%}")
        print(f"Post-policy minutes committed:     {result['committed_minutes_rate']:.2%}")
        print(f"Gain against the baseline:         "
              f"{result['capacity_utilization_rate'] - result['baseline_capacity_utilization']:+.2%}")

        print("\nOVERLOAD")
        print(f"Scanner-hours above capacity:      {result['actual_overload_slots']:,} "
              f"(baseline {result['baseline_overloaded_slots']:,})")
        print(f"Hours explicitly overbooked:       {result['policy_overbooked_slots']:,}")
        print(f"Overloaded share of policy hours:  {result['actual_overload_rate_policy_slots']:.2%}")
        print(f"Excess minutes beyond capacity:    {result['excess_arrivals_beyond_capacity']:,}")
        print(f"Weighted predicted overload risk:  "
              f"{result['weighted_predicted_overload_risk_all_reschedules']:.2%}")
        print(f"Maximum bookings in one hour:      {result['max_active_bookings_in_slot']:.0f}")
        print(f"Runtime:                           {result['runtime_seconds']:.0f} seconds")

    return pd.DataFrame(results), logs, schedules, common_draws
