"""Create the synthetic dataset, with the structure of the booking records.

No patient record is used here. The number of bookings, the mix of procedures and every rate
below were set arbitrarily, so the dataset allows the code to be run and checked, but it does
not reproduce the results of the paper.

Usage: python make_synthetic_data.py [--out data/synthetic] [--bookings-per-day 20] [--seed 1]
"""
import argparse
import os

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default="data/synthetic")
parser.add_argument("--bookings-per-day", type=float, default=20, help="mean per general scanner")
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2023-07-31")

# ── Scanners: two general scanners, one that closes, and resources outside the study ──
# name, site, first hour, share of the bookings of a general scanner, last day
scanners = [("MRI 1", "Site A", 6, 1.0, END), ("MRI 2", "Site B", 13, 1.0, END),
            ("MRI 3", "Site C", 8, 0.5, pd.Timestamp("2021-09-30")), ("Open MRI", "Site A", 9, 0.1, END),
            ("MRI 4", "Hospital unit", 8, 0.1, END), ("MRI 5", "Mobile unit", 8, 0.1, END)]
SLOTS = 20                                               # half-hour slots a day: ten hours
rows = []
for k, (_, _, first_hour, share, last_day) in enumerate(scanners):
    for day in pd.date_range(START, last_day):
        n = rng.poisson(args.bookings_per_day * share)
        # The first bookings take different slots, later ones take a slot that is already booked
        slots = np.resize(rng.permutation(SLOTS), n)
        rows += [(k, day + pd.Timedelta(hours=first_hour, minutes=30 * int(j))) for j in slots]
which, exam = (np.array(x) for x in zip(*rows))
exam = pd.Series(pd.to_datetime(exam))
N = len(exam)

# ── Booking times ────────────────────────────────────────────────────────────────
lead = np.minimum(np.where(rng.random(N) < 0.25, rng.uniform(0.1, 7, N), rng.exponential(40, N) + 1), 364)
order = (exam - pd.to_timedelta(lead, unit="D")).dt.floor("min")
keep = (order >= START).to_numpy()

# ── Patients and procedures ──────────────────────────────────────────────────────
n_patients = int(N * 0.6)
patient = rng.integers(1, n_patients + 1, N)
sex_of = rng.choice(["M", "F"], n_patients + 1)
age_of = rng.integers(5, 95, n_patients + 1)
fund_of = rng.choice(["F1", "F2", "F3"], n_patients + 1, p=[0.5, 0.3, 0.2])
procedures = ["MRI-KNEE", "MRI-HEAD", "MRI-LSPINE", "MRI-CSPINE", "MRI-SHOULDER", "MRI-PROSTATE",
              "MRI-ABDOMEN", "MRI-ANKLE", "MRI-HIP", "MRI-FOOT"]
procedure = rng.choice(procedures, N, p=[0.2, 0.2, 0.15, 0.1, 0.1, 0.07, 0.07, 0.05, 0.03, 0.03])

# ── Outcomes ─────────────────────────────────────────────────────────────────────
lead_days = (exam.dt.normalize() - order.dt.normalize()).dt.days.to_numpy()
p_cancel = 1 / (1 + np.exp(-(-1.8 + 0.4 * np.log1p(np.clip(lead_days, 0, None))
                             + 0.2 * np.isin(procedure, ["MRI-HEAD", "MRI-PROSTATE"]))))
cancelled = rng.random(N) < p_cancel
no_show = ~cancelled & (rng.random(N) < 0.08)
# Half of the cancellations come close to the exam, the others at any time of the wait
share = np.where(rng.random(N) < 0.5, rng.beta(6, 1, N), rng.random(N))
cancel_time = order + pd.to_timedelta(share * (exam - order).dt.total_seconds().to_numpy(), unit="s")
cancel_time = cancel_time.dt.floor("min").where(cancelled)

shift = np.where((exam.dt.hour >= 7) & (exam.dt.hour <= 15), "Morning",
                 np.where(exam.dt.hour >= 16, "Evening", "Night"))
history = rng.integers(1, 12, n_patients + 1)
df = pd.DataFrame({
    "patient_key": patient, "visit_key": np.arange(1, N + 1), "Gender_Code": sex_of[patient], "Age": age_of[patient],
    "SickFundDesc": fund_of[patient], "Scheduled_Start_Date": exam,
    "Season": np.array(["Winter", "Spring", "Summer", "Autumn"])[(exam.dt.month % 12) // 3],
    "DayOfWeek": exam.dt.day_name(), "Scheduled_Hour": exam.dt.hour, "ScheduledShift": shift,
    "Cancelled_Date": cancel_time,
    "Status_Code": np.where(cancelled, "Cancelled", np.where(no_show, "NoShow", "Performed")),
    "description": [scanners[k][0] for k in which], "SiteDescHeader": [scanners[k][1] for k in which],
    "HourFromCancelationToScheduledTime": ((exam - cancel_time).dt.total_seconds() / 3600).round(),
    "OrderDate": order, "DaysFromOrderDateToScheduledDate": lead_days,
    "NumOfAppointments": history[patient], "NumOfMRI": np.minimum(history[patient], 5),
    "NumOfNoShows": rng.integers(0, 3, N), "NumOfNoShowsMRI": rng.integers(0, 2, N),
    "Cancelled": cancelled.astype(int), "NoShow": no_show.astype(int), "Type_Procedure": procedure})
df = df[keep].sort_values("OrderDate").reset_index(drop=True)
df["visit_key"] = np.arange(1, len(df) + 1)

os.makedirs(args.out, exist_ok=True)
df.to_excel(os.path.join(args.out, "bookings.xlsx"), index=False)
print(f"Saved {len(df):,} synthetic bookings to {os.path.join(args.out, 'bookings.xlsx')}")
