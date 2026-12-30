# Configurations, parameters and random seeds

Every value is set in the cell given in the last column (`src/`, marked `# %% [name]`).

## Data and models

| Parameter | Value | Cell |
|---|---|---|
| Lead time range | 0 to 365 days | `feature_pipeline`, `modeling_population` |
| Modeling population | bookings from 1 January 2022 whose lead time is fully observable | `modeling_population` |
| Training and validation | earliest 75% of the bookings, cut between days (12 June 2022), and later bookings | `temporal_split` |
| Stage 1 algorithms and search space | six algorithms, successive halving with 3 folds | `search_grids`, `algorithm_search` |
| Stage 1 calibration | Platt scaling, internal cross-validation on the training set | `platt_calibration` |
| Stage 2 (M1 to M3) | XGBoost, depth 3, 200 trees, learning rate 0.05, row and column sampling 0.9 | `stage2_parameters` |
| Timing classes | Late: TFC up to 7 days. Early: TTC up to 21 days. Intermediate: the others | `m2` |
| Cox penalty (M4, M4b) | 0.001, selected on an internal split of the training set | `penalty_selection`, `m4_and_m4b` |
| Start of the final week (M4b) | 7.5 days before the exam | `final_week_functions` |
| Bootstrap samples | 500, clustered by patient (200 for the SHAP shares) | `lead_time_baselines`, `importance_by_family` |

## Simulation

| Parameter | Main value | Sensitivity analyses | Cell |
|---|---|---|---|
| Start of the simulation | 1 January 2023 | | `step_01_scenarios` |
| Processing window and follow-up | 90 and 30 days | 30 days; follow-up of 120 days | `step_24_main_and_sensitivity`, `step_25_additional_runs` |
| Overload threshold | 15% | 10% to 35% in steps of 5 | `step_24_main_and_sensitivity` |
| Capacity | 60 minutes per scanner-hour, at most 6 bookings | no booking limit | `step_09b_durations`, `step_13_initial_schedule` |
| Earliest and latest offered slot | 7 and 21 days after the request | earliest after 1 or 3 days | `step_13_initial_schedule` |
| Reserve for short-notice bookings | 75th percentile | mean, 90th percentile, perfect foresight, none | `step_13b_reserve` |
| Effect of a new lead time on P(Cancel) | 1 | 0.5, 0 | `step_12_outcome_generator` |
| Search limit of prediction-based moves | 100 hours | none | `step_16_find_slot`, `step_26c_no_search_limit` |
| Rounding of arrival probabilities below 0.8 | up, to the next 0.1 | none | `step_11_overload_risk` |
| Exam durations | median interval between consecutive exams | x 0.85, x 1.15 | `step_09b_durations` |
| Linkage window of a clinical need | 90 days | 30, 60, 120, 180 days | `step_10c_clinical_needs`, `step_24d_linkage_window` |
| Acceptance of an offered slot | 100% | 75%, 50% | `step_26a_definitions` |

## Random seeds

| Use | Seed |
|---|---|
| Model training, cross-validation and internal splits | 42 |
| Preprocessing | 1 |
| Bootstrap of the model metrics, of the paired differences | 100, 200 |
| Simulation, main configuration (ten seeds) | 2026 to 2035 |
| Simulation, threshold analysis (five seeds) | 2026 to 2030 |
| Simulation, sensitivity analyses | 2026 |
| Acceptance of an offered slot | simulation seed + 100,000 |
| Synthetic data | 1 |

The simulation draws come from the NumPy PCG64 generator. All the policies of a seed share the same draws.
