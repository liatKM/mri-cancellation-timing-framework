"""Tables and figures of the simulation.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [monthly_development]
# ============================================================
# How the effects develop through the intervention window: all checks in one place
#
# Every figure comes from the current main run (schedules, logs) and from the calendar
# of operating scanner-hours, so no number is typed in by hand. Supply is always the
# operating calendar, the same denominator as the utilization in the main table.
# Utilization counts at most 60 minutes in each scanner-hour, as in the main table;
# minutes performed beyond the hour are overtime and are reported as excess minutes.
# ============================================================
SIM_FROM = pd.Timestamp("2023-01-01", tz="UTC")
SIM_TO = pd.Timestamp("2023-05-01", tz="UTC")
REQUEST_END = pd.Timestamp("2023-04-01", tz="UTC")
NOT_MOVED_BY_POLICY = ("historical", "reserved", "same_day_shift")
H = SCANNER_MINUTES_PER_HOUR
MEAN_EXAM = float(appointments_df["slot_minutes"].mean())
SHORTEST_EXAM = int(appointments_df["slot_minutes"].min())
WINDOW_DAYS = (SIM_TO - SIM_FROM).days
PROCESS_DAYS = (REQUEST_END - SIM_FROM).days


def month_of(ts):
    """Calendar month in local time, as 'YYYY-MM'."""
    return pd.Timestamp(ts).tz_convert(LOCAL_TZ).strftime("%Y-%m")


def hour_profile(bookings):
    """Arrived bookings, performed minutes, and patients sharing a clock time in one hour."""
    arrived = [b for b in bookings if int(b["sim_arrival"]) == 1]
    performed = sum(b["slot_minutes"] for b in arrived)
    at_time = defaultdict(int)
    for b in arrived:
        at_time[pd.Timestamp(b["Scheduled_Start_Date"])] += 1
    return arrived, performed, sum(n - 1 for n in at_time.values() if n > 1)


# Operating scanner-hours: the supply side of every ratio below
eval_hours = sorted(s for s in operating_hours if SIM_FROM <= s[1] <= SIM_TO)
eval_minutes = len(eval_hours) * H
hours_by_month = pd.Series([month_of(h) for _, h in eval_hours]).value_counts().sort_index()
all_hours_by_month = pd.Series([month_of(h) for _, h in operating_hours]).value_counts().sort_index()

print("CALENDAR")
print("=" * 90)
print(f"Operating scanner-hours in the window: {len(eval_hours):,} ({eval_minutes:,} minutes)")
print(f"Mean standard exam: {MEAN_EXAM:.1f} minutes | shortest: {SHORTEST_EXAM} minutes")
print(f"Protection: bookings made up to {RESERVE_LT_DAYS} days ahead | "
      f"search window: {WINDOW_MIN_DAYS} to {WINDOW_MAX_DAYS} days")


# ── 1. Month by month ──────────────────────────────────────────────────────
rows = []
for code in ALL_SCENARIOS:
    sched, log = schedules[code], logs[code]
    per = defaultdict(lambda: defaultdict(float))
    for slot in eval_hours:
        arrived, performed, clashes = hour_profile(sched.get(slot, []))
        d = per[month_of(slot[1])]
        d["exams"] += len(arrived)
        d["performed"] += performed
        d["within"] += min(performed, H)
        d["idle"] += max(H - performed, 0)
        d["overloaded"] += performed > H
        d["excess"] += max(performed - H, 0)
        d["clashes"] += clashes

    if len(log):
        lg = log.assign(month=pd.to_datetime(log["to"], utc=True).map(month_of))
        mv = lg.groupby("month").agg(
            moved=("appt_id", "size"),
            overbooked=("placement_type", lambda s: int((s == "overbook").sum())),
            lt_cut=("LT_reduction", "mean"))
    else:
        mv = pd.DataFrame(columns=["moved", "overbooked", "lt_cut"])

    for m, d in per.items():
        minutes = hours_by_month.get(m, 0) * H
        rows.append({
            "Policy": code, "month": m,
            "Exams performed": int(d["exams"]),
            # Utilization: minutes used within the hour, the definition of the main table
            "Utilization (%)": d["within"] / minutes * 100,
            # Kept for checking only: includes overtime beyond the hour
            "Performed incl. beyond the hour (%)": d["performed"] / minutes * 100,
            "Idle share (%)": d["idle"] / minutes * 100,
            "Moved earlier": int(mv["moved"].get(m, 0)),
            "Overbooked": int(mv["overbooked"].get(m, 0)),
            "Mean LT cut of moves (days)": float(mv["lt_cut"].get(m, np.nan)),
            "Overloaded hours": int(d["overloaded"]),
            "Excess minutes": int(d["excess"]),
            "Patients sharing a clock time": int(d["clashes"]),
        })

monthly_dev = pd.DataFrame(rows)
months = sorted(m for m in monthly_dev["month"].unique() if hours_by_month.get(m, 0) > 500)

# Utilization and the idle share must sum to 100% in every month and policy
check = (monthly_dev["Utilization (%)"] + monthly_dev["Idle share (%)"] - 100).abs().max()
assert check < 1e-6, f"Utilization and idle share do not sum to 100% (max gap {check:.4f})"

print("\n\n1. HOW THE EFFECTS DEVELOP, MONTH BY MONTH")
print("=" * 90)
print(f"Requests stop on {REQUEST_END:%Y-%m-%d}; the evaluation runs to {SIM_TO:%Y-%m-%d}, "
      f"so April receives moved patients without new requests of its own.")
print("Utilization counts at most 60 minutes in each scanner-hour; "
      "utilization plus the idle share is 100%.")
for metric in ["Exams performed", "Utilization (%)", "Idle share (%)",
               "Moved earlier", "Overbooked", "Mean LT cut of moves (days)",
               "Overloaded hours", "Excess minutes", "Patients sharing a clock time"]:
    print(f"\n{metric}:")
    display(monthly_dev[monthly_dev["month"].isin(months)]
            .pivot(index="month", columns="Policy", values=metric)[ALL_SCENARIOS].round(1))

fig, axes = plt.subplots(2, 2, figsize=(13, 7))
x = np.arange(len(months))
panels = [("Utilization (%)", "Scanner utilization", "%"),
          ("Idle share (%)", "Scanner time left idle", "%"),
          ("Overloaded hours", "Scanner-hours above capacity", "hours"),
          ("Overbooked", "Overbookings authorized", "appointments")]
for ax, (metric, title, unit) in zip(axes.ravel(), panels):
    p = (monthly_dev[monthly_dev["month"].isin(months)]
         .pivot(index="month", columns="Policy", values=metric))[ALL_SCENARIOS]
    for code in ALL_SCENARIOS:
        ax.plot(x, p[code], marker="o", ms=5, lw=1.7, label=code, color=SCENARIO_COLORS[code])
    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_ylabel(unit)
    ax.set_title(title, fontsize=10)
    ax.grid(False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
plt.tight_layout()
plt.savefig("Fig_Monthly_Development.png", dpi=300, bbox_inches="tight")
plt.savefig("Fig_Monthly_Development.pdf", bbox_inches="tight")
plt.show()


# ── 2. Records and clinical needs ──────────────────────────────────────────
needs = (need_df.merge(appointments_df[["appt_id", "slot_minutes", "Scheduled_Start_Date"]],
                       on="appt_id")
         .sort_values(["need_id", "OrderDate"])
         .groupby("need_id")
         .agg(first_request=("OrderDate", "min"), attempts=("appt_id", "size"),
              slot_minutes=("slot_minutes", "last"), final_outcome=("actual_outcome", "last"),
              final_date=("Scheduled_Start_Date", "last")))

print("\n\n2. APPOINTMENT RECORDS AND CLINICAL NEEDS")
print("=" * 90)
print(f"Records: {len(need_df):,} | needs: {len(needs):,} "
      f"({1 - len(needs) / len(need_df):.1%} fewer)")
print(f"Attempts per need: mean {needs['attempts'].mean():.2f}, max {needs['attempts'].max()}")
print("\nAttempts per need:")
print(needs["attempts"].value_counts().sort_index().head(6).to_string())
print("\nFinal outcome of a need:")
print(needs["final_outcome"].value_counts(normalize=True).round(3).to_string())
print("\nFinal outcome of needs with at least one rebooking:")
print(needs.loc[needs["attempts"] > 1, "final_outcome"]
      .value_counts(normalize=True).round(3).to_string())


# ── 3. Supply and demand by month ──────────────────────────────────────────
# Supply is the operating calendar, the hours in which the centres scheduled exams,
# so it reflects the opening hours the centres chose rather than 24-hour operation.
needs["month"] = needs["first_request"].map(month_of)
demand = needs.groupby("month")["slot_minutes"].agg(["size", "sum"]).rename(
    columns={"size": "Needs", "sum": "Minutes needed"})
records = (appointments_df.assign(month=appointments_df["OrderDate"].map(month_of))
           .groupby("month")["slot_minutes"].sum().rename("Minutes as records"))
balance = pd.concat([demand, records, (all_hours_by_month * H).rename("Minutes available")],
                    axis=1).dropna()
balance = balance[(balance.index >= "2022-07")
                  & (balance.index <= month_of(REQUEST_END - pd.Timedelta(days=1)))]
balance["Load, needs (%)"] = balance["Minutes needed"] / balance["Minutes available"] * 100
balance["Load, records (%)"] = balance["Minutes as records"] / balance["Minutes available"] * 100

print("\n\n3. MONTHLY SUPPLY AND DEMAND")
print("=" * 90)
print("Demand: the standard minutes of every need, dated by its first request and "
      "counted once.\nSupply: the minutes of the operating calendar in that month.\n")
display(balance.round(1))


# ── 4. Can the window be met at all? ───────────────────────────────────────
rows = []
for m in [mm for mm in months if mm < month_of(REQUEST_END)]:
    m_start = pd.Timestamp(f"{m}-01").tz_localize(LOCAL_TZ).tz_convert("UTC")
    m_end = min((pd.Timestamp(f"{m}-01") + pd.offsets.MonthBegin(1))
                .tz_localize(LOCAL_TZ).tz_convert("UTC"), REQUEST_END)
    arriving = needs[(needs["first_request"] >= m_start) & (needs["first_request"] < m_end)]
    span_from = m_start + pd.Timedelta(days=WINDOW_MIN_DAYS)
    span_to = m_end + pd.Timedelta(days=WINDOW_MAX_DAYS)
    span_capacity = sum(1 for _, h in operating_hours if span_from <= h < span_to) * H
    committed = needs[needs["final_date"].between(span_from, span_to)
                      & (needs["first_request"] < m_start)]["slot_minutes"].sum()
    free = span_capacity - committed
    rows.append({"month": m, "Needs arriving": len(arriving),
                 "Minutes wanted": int(arriving["slot_minutes"].sum()),
                 "Capacity in the span": int(span_capacity),
                 "Already committed": int(committed),
                 "Free in the span": int(free),
                 "Wanted / free (%)": (arriving["slot_minutes"].sum() / free * 100
                                       if free > 0 else np.nan)})
feasibility = pd.DataFrame(rows).set_index("month")

print(f"\n\n4. COULD EACH MONTH'S NEEDS BE SCANNED {WINDOW_MIN_DAYS} TO {WINDOW_MAX_DAYS} DAYS OUT?")
print("=" * 90)
print("Capacity in the span is the operating calendar in that range, less what needs that "
      "arose\nearlier already hold there. Above 100%, no scheduling policy could serve them all "
      "in the window.\n")
display(feasibility.round(1))


# ── 5. Demand and service, per day ─────────────────────────────────────────
in_window = needs[(needs["first_request"] >= SIM_FROM) & (needs["first_request"] < REQUEST_END)]
demand_per_day = in_window["slot_minutes"].sum() / PROCESS_DAYS
supply_per_day = eval_minutes / WINDOW_DAYS

rows = []
for code in ALL_SCENARIOS:
    # One pass over the hours: performed minutes, and the part used within the hour
    per_hour = [hour_profile(schedules[code].get(s, []))[1] for s in eval_hours]
    performed = sum(per_hour)
    within = sum(min(p, H) for p in per_hour)
    rows.append({"Policy": code,
                 "Utilization (%)": within / eval_minutes * 100,
                 "Performed incl. beyond the hour (%)": performed / eval_minutes * 100,
                 "Minutes scanned a day": performed / WINDOW_DAYS,
                 "Within capacity, a day": within / WINDOW_DAYS,
                 "Patients scanned a day": performed / WINDOW_DAYS / MEAN_EXAM,
                 "Share of daily demand (%)": performed / WINDOW_DAYS / demand_per_day * 100})
service = pd.DataFrame(rows).set_index("Policy")

print("\n\n5. DEMAND AND SERVICE, PER DAY")
print("=" * 90)
print(f"Demand while requests are processed: {demand_per_day:,.0f} minutes a day "
      f"({demand_per_day / MEAN_EXAM:.0f} patients)")
print(f"Operating capacity:                  {supply_per_day:,.0f} minutes a day "
      f"({supply_per_day / MEAN_EXAM:.0f} patients)\n")
display(service.round(1))


# ── 6. Why scanner time remains idle ───────────────────────────────────────
rows = []
for code in ALL_SCENARIOS:
    kinds = defaultdict(lambda: {"hours": 0, "idle": 0})
    for slot in eval_hours:
        bs = schedules[code].get(slot, [])
        arrived, performed, _ = hour_profile(bs)
        idle = max(H - performed, 0)
        if idle == 0:
            continue
        if not bs:
            kind = "no booking left in the hour"
        elif not arrived:
            kind = "booked, nobody came"
        elif idle >= SHORTEST_EXAM:
            kind = "partly used, room for another exam"
        else:
            kind = "partly used, remainder too short"
        kinds[kind]["hours"] += 1
        kinds[kind]["idle"] += idle
    total = sum(v["idle"] for v in kinds.values())
    for kind, v in kinds.items():
        rows.append({"Policy": code, "Reason": kind, "Scanner-hours": v["hours"],
                     "Idle minutes": v["idle"], "Share of idle time (%)": v["idle"] / total * 100,
                     "Patients it could hold": v["idle"] / MEAN_EXAM})
idle_reasons = pd.DataFrame(rows)

print("\n\n6. WHY SCANNER TIME REMAINS IDLE")
print("=" * 90)
for metric in ["Idle minutes", "Share of idle time (%)"]:
    print(f"\n{metric}:")
    display(idle_reasons.pivot(index="Reason", columns="Policy", values=metric)
            [ALL_SCENARIOS].fillna(0).round(1))


# ── 7. Free hours under S1, and who could have reached them ────────────────
free_hours = []
for slot in eval_hours:
    bs = schedules["S1"].get(slot, [])
    arrived, performed, _ = hour_profile(bs)
    # A no-show holds the slot until the exam time, so nobody could have been given it
    held_by_noshow = any(b["sim_outcome"] == "NoShow" for b in bs)
    if arrived and H - performed >= SHORTEST_EXAM and not held_by_noshow:
        free_hours.append([slot[0], slot[1], H - performed])

moved_ids = set(logs["S1"]["appt_id"]) if len(logs["S1"]) else set()
candidates = appointments_df[
    ~appointments_df["appt_id"].isin(moved_ids)
    & (appointments_df["original_LT"] > RESERVE_LT_DAYS)
    & (appointments_df["Type_Procedure"] != "Other")
    & (appointments_df["OrderDate"] >= SIM_FROM) & (appointments_df["OrderDate"] < REQUEST_END)
    & (appointments_df["Scheduled_Start_Date"] <= SIM_TO)].copy()

by_resource = defaultdict(list)
for entry in free_hours:
    by_resource[entry[0]].append(entry)
for r in by_resource:
    by_resource[r].sort(key=lambda e: e[1])

# Greedy matching, the longest original wait first, each free minute used once
matched = minutes_filled = reachable = 0
lt_saved = 0.0
for _, row in candidates.sort_values("original_LT", ascending=False).iterrows():
    order = pd.Timestamp(row["OrderDate"])
    lo = order + pd.Timedelta(days=WINDOW_MIN_DAYS)
    hi = min(order + pd.Timedelta(days=WINDOW_MAX_DAYS), pd.Timestamp(row["Scheduled_Start_Date"]))
    need = int(row["slot_minutes"])
    in_reach = [e for e in by_resource.get(row["resource"], []) if lo <= e[1] < hi]
    if in_reach:
        reachable += 1
    for e in in_reach:
        if e[2] >= need:
            e[2] -= need
            matched += 1
            minutes_filled += need
            lt_saved += (pd.Timestamp(row["Scheduled_Start_Date"]) - e[1]).total_seconds() / 86400
            break

# Minutes used within the hour: the matched minutes fill free time inside an hour,
# so they are added to the same quantity
used_by = {code: service.loc[code, "Within capacity, a day"] * WINDOW_DAYS
           for code in ["S0", "S3", "S1"]}

print("\n\n7. HOURS LEFT WITH ROOM UNDER S1, AND WHO COULD HAVE REACHED THEM")
print("=" * 90)
print(f"Hours ending with at least {SHORTEST_EXAM} free minutes, not held by a no-show: "
      f"{len(free_hours):,}")
print(f"Eligible requests in the window that S1 did not move: {len(candidates):,}")
print(f"  with such an hour inside their {WINDOW_MIN_DAYS}-to-{WINDOW_MAX_DAYS}-day window "
      f"on their own scanner: {reachable:,} ({reachable / max(len(candidates), 1):.1%})")
print(f"  matched to one by an after-the-fact allocation: {matched:,}, "
      f"filling {minutes_filled:,} minutes"
      + (f", {lt_saved / matched:.1f} days earlier on average" if matched else ""))
print("\nThis is an upper bound: it knows which hours end up free, and ignores the "
      "cancellations\nthe added patients would produce.\n")
print("Utilization, minutes used within the hour:")
for label, minutes in [("Observed schedule (S0)", used_by["S0"]),
                       ("Free capacity only (S3)", used_by["S3"]),
                       ("With overbooking (S1)", used_by["S1"]),
                       ("S1 plus the upper bound", used_by["S1"] + minutes_filled)]:
    print(f"  {label:<26} {minutes:>10,.0f} minutes  {minutes / eval_minutes:>6.1%}")


# ── All tables in one workbook ─────────────────────────────────────────────
with pd.ExcelWriter("Simulation_Window_Checks.xlsx") as xw:
    monthly_dev.to_excel(xw, sheet_name="1 Monthly", index=False)
    needs["attempts"].value_counts().sort_index().to_excel(xw, sheet_name="2 Needs")
    balance.to_excel(xw, sheet_name="3 Supply and demand")
    feasibility.to_excel(xw, sheet_name="4 Window feasibility")
    service.to_excel(xw, sheet_name="5 Service per day")
    idle_reasons.to_excel(xw, sheet_name="6 Idle reasons", index=False)
print("\nSaved: Simulation_Window_Checks.xlsx")


# %% [waiting_time_by_need]
sched_src = schedules

# Waiting time per clinical need: from the first request of the need to the exam.
# The record-level wait counts a rebooked patient from the date of the rebooking,
# which understates how long that patient actually waited.
NEED_START = need_df.groupby("need_id")["OrderDate"].min()
FIRST_REQUEST = dict(zip(need_df["appt_id"].astype(int), need_df["need_id"].map(NEED_START)))

rows = []
for code in ALL_SCENARIOS:
    rec, need = [], []
    for slot, bs in sched_src[code].items():
        if not (SIM_FROM <= slot[1] <= SIM_TO):
            continue
        for b in bs:
            if int(b["sim_arrival"]) != 1:
                continue
            exam = pd.Timestamp(b["Scheduled_Start_Date"])
            rec.append((exam - pd.Timestamp(b["OrderDate"])).total_seconds() / 86400)
            first = FIRST_REQUEST.get(int(b["appt_id"]), b["OrderDate"])
            need.append((exam - pd.Timestamp(first)).total_seconds() / 86400)

    rec, need = np.array(rec), np.array(need)
    row = {"Policy": code, "Exams performed": len(need),
           "Within 7 days, record (n)": int((rec < 7).sum()),
           "Within 7 days, need (n)": int((need < 7).sum()),
           "Median wait, need (days)": round(np.median(need), 1),
           "Mean wait, need (days)": round(need.mean(), 1)}
    for t in [7, 21, 60]:
        row[f"Within {t} days, record (%)"] = round((rec < t).mean() * 100, 1)
        row[f"Within {t} days, need (%)"] = round((need < t).mean() * 100, 1)
    rows.append(row)

wait_need = pd.DataFrame(rows).set_index("Policy")
print("WAITING TIME BY RECORD AND BY CLINICAL NEED, AMONG THE PATIENTS SCANNED")
print("=" * 90)
display(wait_need.T)
wait_need.to_excel("Table_Waiting_Time_by_Need.xlsx")


# %% [three_week_target]
# ============================================================
# What would a three-week target require?
#
# Little's law links the backlog to the waiting time: in a stable queue, the number of
# patients waiting equals the number served a day times the mean wait. A mean wait of
# 21 days therefore corresponds to a backlog of 21 days of service. Bringing the
# observed backlog down to that level requires exams beyond the daily service, and the
# time it takes is the excess backlog divided by the additional exams a day.
#
# Throughput is counted in exams performed, including those that ran beyond the hour,
# since each one is a patient served. Minutes used within the hour would credit a policy
# for reducing overtime, which serves no additional patient.
#
# Assumptions, stated in the output:
#   1. The observed schedule (S0) is stationary, so the exams it performs a day equal
#      the demand it serves. A policy adds the exams it performs beyond that.
#   2. The target is on the mean wait per clinical need. It is weaker than scanning
#      every patient within 21 days, since the wait distribution is right-skewed.
#   3. The gain of a policy is averaged over the whole window, including April, when the
#      pool of patients that could be moved earlier was drawn down.
# Inputs come from the main run: 'results_df', 'wait_need' (waiting time by need)
# and 'needs' (monthly development). No number is typed in by hand.
# ============================================================

# Inputs for the three-week target, taken from the per-need waiting table of this run
wait_table = wait_need.T

TARGET_DAYS = 21
n_scanners = appointments_df["resource"].nunique()
main = results_df.set_index("Scenario")

# ── Service and demand, exams a day ────────────────────────────────────────
exams_per_day = main["simulated_arrivals"].astype(float) / WINDOW_DAYS
served_per_day = float(exams_per_day["S0"])
capacity_per_day = eval_minutes / WINDOW_DAYS / MEAN_EXAM     # operating calendar

arriving = needs[(needs["first_request"] >= SIM_FROM) & (needs["first_request"] < REQUEST_END)]
all_needs_per_day = len(arriving) / PROCESS_DAYS
scanned_needs_per_day = int((arriving["final_outcome"] == "Show").sum()) / PROCESS_DAYS

print("1. SERVICE AND DEMAND, EXAMS A DAY")
print("=" * 90)
print(f"Operating capacity at the mean exam length:   {capacity_per_day:6.1f}")
print(f"Exams performed under S0:                     {served_per_day:6.1f} "
      f"({served_per_day / capacity_per_day:.1%} of capacity)")
print(f"Needs arriving in the window, all:            {all_needs_per_day:6.1f}")
print(f"Needs arriving in the window, ending scanned: {scanned_needs_per_day:6.1f}")
print("\nNeeds that end in a cancellation without rebooking never occupy a scanner here,")
print("so the demand the scanners actually serve is the last figure, not the one above it.")

# ── The backlog now and at the target ──────────────────────────────────────
mean_wait_now = float(wait_table.loc["Mean wait, need (days)", "S0"])
share21_now = float(wait_table.loc["Within 21 days, need (%)", "S0"])
backlog_now = served_per_day * mean_wait_now
backlog_target = served_per_day * TARGET_DAYS
excess = backlog_now - backlog_target

print(f"\n\n2. THE BACKLOG, BY LITTLE'S LAW")
print("=" * 90)
print(f"Mean wait per need under S0:     {mean_wait_now:.1f} days "
      f"({share21_now:.1f}% of needs scanned within {TARGET_DAYS} days)")
print(f"Backlog it implies:              {backlog_now:,.0f} exams")
print(f"Backlog at a {TARGET_DAYS}-day mean wait:   {backlog_target:,.0f} exams")
print(f"Excess to be cleared:            {excess:,.0f} exams")

# ── How long each lever takes to clear the excess ──────────────────────────
per_scanner = served_per_day / n_scanners      # one more scanner, used as the current ones
levers = []
for code in [c for c in ALL_SCENARIOS if c != "S0"]:
    levers.append((f"Policy {code}", float(exams_per_day[code]) - served_per_day))
for k in [1, 2]:
    levers.append((f"{k} more scanner{'s' if k > 1 else ''}, used as today", k * per_scanner))
levers.append(("Policy S4 and 1 more scanner",
               float(exams_per_day["S4"]) - served_per_day + per_scanner))

rows = []
for label, extra in levers:
    rows.append({"Lever": label,
                 "Additional exams a day": round(extra, 1),
                 f"Days to a {TARGET_DAYS}-day mean wait":
                     round(excess / extra) if extra > 0 else np.nan})
three_week_levers = pd.DataFrame(rows).set_index("Lever")

print(f"\n\n3. HOW LONG EACH LEVER TAKES TO BRING THE MEAN WAIT TO {TARGET_DAYS} DAYS")
print("=" * 90)
display(three_week_levers)

best_policy = max(float(exams_per_day[c]) - served_per_day for c in ALL_SCENARIOS if c != "S0")
if best_policy > 0:
    print(f"\nOne more scanner adds {per_scanner:.1f} exams a day, "
          f"{per_scanner / best_policy:.1f} times the best policy ({best_policy:.1f}).")
print("\nCaveats:")
print(f"  A {TARGET_DAYS}-day mean wait still leaves many patients above {TARGET_DAYS} days,")
print("  since waits are right-skewed. Scanning every patient within the target would")
print("  require a smaller backlog still.")
print("  The policy gains are averaged over the window, including April, when the pool of")
print("  patients that could be moved earlier ran low. A gain sustained over a year may")
print("  differ from the gain observed over these four months.")

three_week_levers.to_excel("Table_Three_Week_Target.xlsx")
print("\nSaved: Table_Three_Week_Target.xlsx")


# %% [idle_time_by_cause]
# ============================================================
# What left the scanner time idle: free minutes classified by what freed them
#
# For every operating hour in the window, the idle minutes are traced to the bookings
# that did not use the hour. A booking still in the hour that did not arrive is a
# cancellation or a no-show. A booking that sat in the hour in the observed schedule
# but is no longer there was moved earlier by the policy, was a rebooking the policy
# made unnecessary, or was cancelled and released. Cancellations are split by how long
# before the exam they came: inside WINDOW_MIN_DAYS no policy can refill the hour,
# because the earliest slot it offers is WINDOW_MIN_DAYS days after the request.
# When the freed minutes exceed the idle minutes, part of them was refilled, and the
# idle minutes are shared among the causes in proportion. When they fall short, the
# rest is time that was never booked.
# ============================================================
appt_info = appointments_df.set_index("appt_id")[["Scheduled_Start_Date", "Historical_Cancelled_Date",
                                                  "actual_outcome"]].to_dict("index")
LATE = f"cancelled within {WINDOW_MIN_DAYS} days of the exam"
EARLY = f"cancelled more than {WINDOW_MIN_DAYS} days before"
CAUSES = [LATE, EARLY, "no-show", "patient moved earlier", "rebooking removed",
          "other change", "never booked"]


def cancellation_cause(exam_dt, cancel_dt):
    """Late or early cancellation, by the time left between the cancellation and the exam."""
    if cancel_dt is None or pd.isna(cancel_dt):
        return "other change"           # no cancellation time recorded; kept apart, not guessed
    days_before = (pd.Timestamp(exam_dt) - pd.Timestamp(cancel_dt)).total_seconds() / 86400
    return LATE if days_before <= WINDOW_MIN_DAYS else EARLY


reference = schedules["S0"]            # the observed schedule, hour by hour
idle_rows, freed_rows = [], []

for code in ALL_SCENARIOS:
    sched, log = schedules[code], logs[code]
    moved_ids = set(log["appt_id"].astype(int)) if len(log) else set()
    removed_ids = {later for a in moved_ids for later in LATER_IN_NEED.get(a, ())}

    idle_by = defaultdict(float)
    freed_by = defaultdict(float)
    for slot in eval_hours:
        current = sched.get(slot, [])
        _, performed, _ = hour_profile(current)
        idle = max(H - performed, 0)

        freed = defaultdict(float)
        current_ids = {int(b["appt_id"]) for b in current}

        # Bookings still in the hour that did not arrive
        for b in current:
            if int(b["sim_arrival"]) == 1:
                continue
            if b["sim_outcome"] == "NoShow":
                freed["no-show"] += b["slot_minutes"]
            else:
                # S0 bookings may lack the simulated cancellation time; fall back to the
                # historical cancellation date, which is the same event for an unmoved booking
                cancel_dt = b.get("sim_cancel_datetime")
                if cancel_dt is None or pd.isna(cancel_dt):
                    cancel_dt = appt_info.get(int(b["appt_id"]), {}).get("Historical_Cancelled_Date")
                freed[cancellation_cause(b["Scheduled_Start_Date"], cancel_dt)] += b["slot_minutes"]

        # Bookings of the observed schedule that are no longer in the hour
        if code != "S0":
            for b in reference.get(slot, []):
                a = int(b["appt_id"])
                if a in current_ids:
                    continue
                if a in moved_ids:
                    freed["patient moved earlier"] += b["slot_minutes"]
                elif a in removed_ids:
                    freed["rebooking removed"] += b["slot_minutes"]
                elif b["sim_outcome"] == "Cancelled":
                    info = appt_info.get(a, {})
                    freed[cancellation_cause(b["Scheduled_Start_Date"],
                                             info.get("Historical_Cancelled_Date"))] += b["slot_minutes"]
                elif b["sim_outcome"] == "NoShow":
                    freed["no-show"] += b["slot_minutes"]
                else:
                    freed["other change"] += b["slot_minutes"]

        for cause, minutes in freed.items():
            freed_by[cause] += minutes
        if idle == 0:
            continue
        total = sum(freed.values())
        if total >= idle:
            for cause, minutes in freed.items():
                idle_by[cause] += idle * minutes / total
        else:
            for cause, minutes in freed.items():
                idle_by[cause] += minutes
            idle_by["never booked"] += idle - total

    for cause in CAUSES:
        idle_rows.append({"Policy": code, "Cause": cause, "Idle minutes": idle_by.get(cause, 0.0)})
        if cause != "never booked":
            freed_rows.append({"Policy": code, "Cause": cause,
                               "Minutes freed": freed_by.get(cause, 0.0),
                               "Left idle": idle_by.get(cause, 0.0)})

idle_src = pd.DataFrame(idle_rows)
idle_src["Share of idle time (%)"] = (idle_src["Idle minutes"]
                                      / idle_src.groupby("Policy")["Idle minutes"].transform("sum") * 100)
freed_src = pd.DataFrame(freed_rows)
freed_src["Left idle (%)"] = np.where(freed_src["Minutes freed"] > 0,
                                      freed_src["Left idle"] / freed_src["Minutes freed"] * 100, np.nan)

print("WHAT LEFT THE SCANNER TIME IDLE")
print("=" * 90)
print(f"Operating minutes in the window: {eval_minutes:,}. The earliest slot a policy offers is "
      f"{WINDOW_MIN_DAYS} days after the request,\nso time freed by a cancellation within "
      f"{WINDOW_MIN_DAYS} days of the exam is out of its reach.\n")
for metric in ["Idle minutes", "Share of idle time (%)"]:
    print(f"\n{metric}:")
    display(idle_src.pivot(index="Cause", columns="Policy", values=metric)
            .reindex(CAUSES)[ALL_SCENARIOS].round(1))

print("\n\nHOW MUCH OF THE TIME EACH CAUSE FREED WAS LEFT IDLE")
print("=" * 90)
print("Minutes freed counts every minute a booking released in the window; left idle is the "
      "part\nno other patient used. The rest was refilled.\n")
for metric in ["Minutes freed", "Left idle (%)"]:
    print(f"\n{metric}:")
    display(freed_src.pivot(index="Cause", columns="Policy", values=metric)
            .reindex([c for c in CAUSES if c != "never booked"])[ALL_SCENARIOS].round(1))

# Headline sentences
for code in ["S0", "S1", "S4"]:
    t = idle_src[idle_src["Policy"] == code].set_index("Cause")
    f = freed_src[freed_src["Policy"] == code].set_index("Cause")
    print(f"\n{code}: {t.loc[LATE, 'Share of idle time (%)']:.1f}% of the idle time follows a "
          f"cancellation within {WINDOW_MIN_DAYS} days of the exam; "
          f"{f.loc[LATE, 'Left idle (%)']:.0f}% of the time such cancellations freed stayed idle, "
          f"against {f.loc[EARLY, 'Left idle (%)']:.0f}% for earlier cancellations.")

with pd.ExcelWriter("Table_Idle_Time_by_Cause.xlsx") as xw:
    idle_src.to_excel(xw, sheet_name="Idle by cause", index=False)
    freed_src.to_excel(xw, sheet_name="Freed and left idle", index=False)
print("\nSaved: Table_Idle_Time_by_Cause.xlsx")
