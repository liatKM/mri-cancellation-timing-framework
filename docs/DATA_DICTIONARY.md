# Data dictionary

The analysis reads one table, `bookings.xlsx`, with one row per booking. Column names are kept as
they are in the source system. The original records cannot be shared. The synthetic file in
`data/synthetic` has the same columns, types and coding, with invented values.

No counts, frequencies or value distributions of the original records are given here.

## Fields of the booking table

| Field | Type | Meaning | Values |
|---|---|---|---|
| `patient_key` | integer | Coded patient identifier, without personal details | |
| `visit_key` | integer | Coded booking identifier. Not used | |
| `Gender_Code` | text | Sex. Descriptive use only | M, F, unknown |
| `Age` | integer | Age in years. Used only in the attendance model of policy S1, as an age group | |
| `SickFundDesc` | text | Health fund of the patient. A candidate feature that was not selected | |
| `OrderDate` | date and time | Time at which the exam was booked | |
| `Scheduled_Start_Date` | date and time | Scheduled time of the exam | |
| `Cancelled_Date` | date and time | Time at which the booking was cancelled, empty otherwise | |
| `DaysFromOrderDateToScheduledDate` | integer | Lead time (LT): days from booking to the exam | 0 to 365 in the analysis |
| `HourFromCancelationToScheduledTime` | number | Hours from the cancellation to the exam | |
| `NoShow` | 0/1 | The patient neither attended nor cancelled in time | |
| `Cancelled` | 0/1 | The booking was cancelled. Recomputed by the code from `Cancelled_Date` and `NoShow` | |
| `Status_Code` | text | Status in the source system. Descriptive use only | |
| `Type_Procedure` | text | Type of MRI exam | names in the labels file; rare types are grouped as Other |
| `description` | text | Coded scanner | |
| `SiteDescHeader` | text | Coded imaging site | |
| `Season` | text | Season of the exam date | Winter, Spring, Summer, Autumn |
| `DayOfWeek` | text | Day of the exam | Sunday to Saturday |
| `Scheduled_Hour` | integer | Hour of the exam | 0 to 23 |
| `ScheduledShift` | text | Shift of the exam | Morning (07-15), Evening (16-23), Night (00-06) |
| `NumOfAppointments`, `NumOfMRI` | integer | Bookings of the patient in the source system. Used only in range rules | |
| `NumOfNoShows`, `NumOfNoShowsMRI` | integer | No-shows of the patient in the source system. Used only in range rules | |

## Main fields created by the code

| Field | Meaning | Values |
|---|---|---|
| `Show/NoShow/Cancelled` | Outcome of the booking | Show, NoShow, Cancelled |
| `LeadTimeRange` | LT category | Less than 1 day, 1-7, 8-21, 22-60, 61-90, 91+ |
| `LastNoShowDateCategory` | Previous outcomes of the patient that were known at booking | First Appointment; Less than 1 month, 1-3 months, 3-6 months, More than 6 months (time since the last no-show); All Cancelled; Appeared to All Appointments; Mix Show & Cancelled |
| `TTC_days` | Time to cancellation: days from booking to cancellation | |
| `TFC_days` | Time from cancellation: days from cancellation to the exam | |
| `AgeRange`, `Day_Shift` | Age group, and day of the week with shift. Used in the attendance model | |
| `original_LT` | LT in days, from the exact times | |
| `slot_minutes` | Standard duration of the exam in minutes | |
| `resource`, `hour_slot` | Scanner and clock hour: the capacity unit of the simulation | |
| `need_id` | Clinical need: a booking and the rebookings that follow its cancellation or no-show within 90 days | |

The occurrence and timing models use five features: `LeadTimeRange`, `ScheduledShift`, `Season`,
`Type_Procedure` and `LastNoShowDateCategory`.

## Labels file

`config/labels_synthetic.json` holds the names that appear in the data: facilities outside the
study, dedicated scanners, health funds, procedure types and sex codes. The labels of the original
records identify facilities, so they are not published. They accompany the data when access is
approved.
