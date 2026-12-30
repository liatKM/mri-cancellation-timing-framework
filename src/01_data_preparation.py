"""Data preparation and feature engineering.

The cells of this file run in order, in one namespace shared by all the files
(see framework.py). Column names are those of the source data (docs/DATA_DICTIONARY.md).
"""


# %% [imports]
# --- core ---
import pandas as pd
import numpy as np
import seaborn as sns

import json, joblib, re, copy
from copy import deepcopy
from math import comb, prod
from itertools import combinations, product
from collections import defaultdict, Counter
import multiprocessing

import time as time_module
from datetime import datetime, timedelta, date

# --- plotting ---
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, LogNorm
from matplotlib.ticker import PercentFormatter, MultipleLocator, FixedLocator, FixedFormatter
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# --- sklearn ---
from sklearn.base import clone

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc,
    precision_score, recall_score, make_scorer, f1_score, balanced_accuracy_score, brier_score_loss,
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.calibration import CalibratedClassifierCV
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (
    HalvingRandomSearchCV, GridSearchCV, StratifiedShuffleSplit,
    ParameterGrid, train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.inspection import permutation_importance

# --- xgboost ---
import xgboost as xgb
from xgboost import plot_tree, XGBClassifier, XGBRegressor


import pkgutil
import scipy


# %% [warning_filters]
import warnings
warnings.filterwarnings("ignore", message="Converting to Period")
warnings.filterwarnings("ignore", message="Converting to PeriodArray")


# %% [load_bookings]
df_MRI = pd.read_excel(os.path.join(DATA_DIR, "bookings.xlsx"))


# %% [outcome_definition]
# ============================================================
# Outcome definition: a cancellation is one received no later than the scheduled date and
# time of the exam. A record cancelled after that time is a no-show, since the patient
# neither attended nor cancelled in time. Applied to the raw table, so that every later
# step (outcome, patient history, timing, simulation) uses the same definition.
# ============================================================
_exam_t = pd.to_datetime(df_MRI["Scheduled_Start_Date"], errors="coerce", utc=True)
_canc_t = pd.to_datetime(df_MRI["Cancelled_Date"], errors="coerce", utc=True)
_after_exam = _canc_t.notna() & (_canc_t > _exam_t) & df_MRI["NoShow"].ne(1)
df_MRI.loc[_after_exam, "NoShow"] = 1
print(f"Cancellations recorded after the exam time, now counted as no-shows: "
      f"{_after_exam.sum() / (_after_exam.sum() + (_canc_t.notna() & df_MRI['NoShow'].ne(1)).sum()):.1%} "
      f"of the recorded cancellations")
del _exam_t, _canc_t, _after_exam


# %% [clean_data]
def clean_data(df):
    """
    Cleans data by removing specific rows and columns.

    Args:
    df (pd.DataFrame): The DataFrame to be cleaned.

    Returns:
    pd.DataFrame: The cleaned DataFrame.
    """

    # Drop the facilities outside the study: a hospital-based facility with a different
    # referral pathway, and mobile units that rotate between locations (labels file)
    mask = df['SiteDescHeader'].fillna('').str.contains(
        '|'.join([LABELS['hospital_facility'], LABELS['mobile_units']]))
    df = df.drop(df[mask].index)

    # Drop columns if they exist in the DataFrame
    columns_to_drop = LABELS['columns_to_drop']
    df = df.drop(columns=[col for col in columns_to_drop if col in df.columns], axis=1)

     # Drop rows with NaN values in specific columns
    columns_with_nan = ['OrderDate', 'Scheduled_Start_Date', 'Type_Procedure', 'SiteDescHeader']
    df.dropna(subset=columns_with_nan, inplace=True)

    df['OrderDate']= pd.to_datetime(df['OrderDate'], utc=True)

    # Handle non-datetime strings in Cancelled_Date
    df['Cancelled_Date'] = df['Cancelled_Date'].apply(lambda x: x if 'Not Cancelled' not in str(x) else pd.NaT)
    df['Cancelled_Date'] = pd.to_datetime(df['Cancelled_Date'], utc=True, errors='coerce')


    return df


# %% [replace_values]
def replace_values(df, col_name, old_values, new_value):
    for old_value in old_values:
        if pd.isna(old_value):
            df[col_name].fillna(new_value, inplace=True)
        else:
            df[col_name].replace(old_value, new_value, inplace=True)
    return df


# %% [harmonize_labels]
def correct_mismatch_values(df):

    for old_value, new_value in LABELS['health_funds'].items():
        df = replace_values(df, 'SickFundDesc', [old_value], new_value)
    df = replace_values(df, 'SickFundDesc', [0], 'UNKNOWN')

    if pd.api.types.is_categorical_dtype(df['SickFundDesc']):
        if 'NoRecord' not in df['SickFundDesc'].cat.categories:
            df['SickFundDesc'] = df['SickFundDesc'].cat.add_categories(['NoRecord'])
    else:
        if 'NoRecord' not in df['SickFundDesc'].unique():
            df['SickFundDesc'] = df['SickFundDesc'].astype('category').cat.add_categories(['NoRecord'])

    df['SickFundDesc'].fillna(value='NoRecord', inplace=True)

    # Indicator of the largest health fund
    df['LargestHealthFund'] = np.where(df['SickFundDesc'] == LABELS['largest_health_fund'], 1, 0)

    # English names of the procedure types
    for old_value, new_value in LABELS['procedures'].items():
        replace_values(df, 'Type_Procedure', [old_value], new_value)
    # Check and correct Type_Procedure
    if pd.api.types.is_categorical_dtype(df['Type_Procedure']):
        if 'NoRecord' not in df['Type_Procedure'].cat.categories:
            df['Type_Procedure'] = df['Type_Procedure'].cat.add_categories(['NoRecord'])
    else:
        if 'NoRecord' not in df['Type_Procedure'].unique():
            df['Type_Procedure'] = df['Type_Procedure'].astype('category').cat.add_categories(['NoRecord'])

    df['Type_Procedure'].fillna(value='NoRecord', inplace=True)


# %% [row_filters]
def remove_rows_based_on_multiple_criteria(df, columns_with_nan=None, conditional_columns=None):
    """
    Remove rows from the DataFrame based on NaN values in specified columns and
    additional conditions on other columns.

    Parameters:
    df (pandas.DataFrame): The DataFrame to process.
    columns_with_nan (list): A list of column names where rows with NaN values will be removed.
    conditional_columns (dict): A dictionary where keys are column names and values are functions
                                that define conditions for row removal.

    Returns:
    pandas.DataFrame: The DataFrame after rows are removed.
    """

    # Remove rows with NaN values in specified columns
    if columns_with_nan:
        for column in columns_with_nan:
            df = remove_rows_with_nan_in_column(df, column)

    # Remove rows based on conditions
    if conditional_columns:
        for column, condition in conditional_columns.items():
            df = remove_rows_based_on_condition_and_nan(df, column, condition)

    return df

def remove_rows_with_nan_in_column(df, column_to_check):
    """
    Remove rows from the DataFrame where the specified column has NaN values.
    Also, print the number of rows that were deleted.

    Parameters:
    df (pandas.DataFrame): The DataFrame to process.
    column_to_check (str): The name of the column to check for NaN values.

    Returns:
    pandas.DataFrame: The DataFrame with rows having NaN in the specified column removed.
    """

    # Determine the number of rows before removal
    rows_before = len(df)

    # Remove rows where the specified column is NaN
    df_cleaned = df.dropna(subset=[column_to_check])

    # Determine the number of rows after removal
    rows_after = len(df_cleaned)

    # Calculate and print the number of rows deleted
    rows_deleted = rows_before - rows_after

    print(f"Number of rows deleted in '{column_to_check}': {rows_deleted}")


    return df_cleaned


def remove_rows_based_on_condition_and_nan(df, column_to_check, condition=None):
    """
    Remove rows from the DataFrame where the specified column has NaN values and based on an optional condition.
    Also, print the number of rows that were deleted due to NaN and due to the condition separately.

    Parameters:
    df (pandas.DataFrame): The DataFrame to process.
    column_to_check (str): The name of the column to check for NaN values.
    condition (callable, optional): A function that takes a single value and returns a boolean,
                                    where True indicates the value satisfies the condition.

    Returns:
    pandas.DataFrame: The DataFrame after rows are removed.
    """

    # Determine the number of rows before removal
    rows_before = len(df)

    # Remove rows where the specified column is NaN
    df_cleaned = df.dropna(subset=[column_to_check])
    rows_after_nan_removal = len(df_cleaned)
    rows_deleted_due_to_nan = rows_before - rows_after_nan_removal
    print(f"Number of rows deleted due to NaN in '{column_to_check}': {rows_deleted_due_to_nan}")

    if condition:
        # Further remove rows based on the specified condition applied to the column
        df_cleaned = df_cleaned[df_cleaned[column_to_check].apply(condition)]
        rows_after_condition = len(df_cleaned)
        rows_deleted_due_to_condition = rows_after_nan_removal - rows_after_condition
        print(f"Number of rows deleted due to condition: {rows_deleted_due_to_condition}")
    else:
        rows_deleted_due_to_condition = 0

    # Total rows deleted
    total_rows_deleted = rows_deleted_due_to_nan + rows_deleted_due_to_condition
    print(f"Total number of rows deleted: {total_rows_deleted}")

    return df_cleaned


# %% [cancelled_columns]
# List of specific columns to impute with "Not Cancelled"
Cancelled_columns = [
    'Cancelled_Date', 'Cancelled_After_Scheduled_Start_Date',
    'HourFromCancelationToScheduledTime', 'CancellationToAppointmentRange'
]


# %% [impute_cancelled_columns]
def impute_nan_cancelled_columns(df):
    """
    Impute "Not Cancelled" for specific cancellation-related columns.
    """
    for col in Cancelled_columns:
        # Check if the column is categorical and the specific value is not a category yet
        if df[col].dtype.name == 'category' and 'Not Cancelled' not in df[col].cat.categories:
            df[col] = df[col].cat.add_categories(['Not Cancelled'])

        # Impute null values with "Not Cancelled"
        df[col].fillna("Not Cancelled", inplace=True)
    return df


# %% [impute_missing_values]
def impute_nan_create_category(df):
    """
    General function to impute values for all columns.
    Calls the cancellation columns function for specific fields.
    """
    # Call the function to handle cancellation columns
    df = impute_nan_cancelled_columns(df)

    for col in df.columns:
        if col not in Cancelled_columns:  # ensure the column is not already handled
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col].fillna(-999, inplace=True)
            elif pd.api.types.is_bool_dtype(df[col]):
                df[col].fillna(False, inplace=True)
            elif pd.api.types.is_categorical_dtype(df[col]):
                # Handle categorical columns
                if 'NoRecord' not in df[col].cat.categories:
                    df[col] = df[col].cat.add_categories('NoRecord')
                df[col].fillna('NoRecord', inplace=True)
            elif pd.api.types.is_object_dtype(df[col]):
                # Handle object (string) columns
                df[col].fillna("NoRecord", inplace=True)

    return df


# %% [sort_by_booking_time]
def sort_dataframe(df):
    return df.sort_values(by='OrderDate')


# %% [prior_outcomes]
def _prior_outcome_stats(df, key='patient_key'):
    """
    For each appointment, summarize the patient's outcomes that were known
    strictly before the current OrderDate. A cancellation becomes known at
    Cancelled_Date; a Show or No-show becomes known at Scheduled_Start_Date.
    """
    oc = df['Show/NoShow/Cancelled']
    order_t = pd.to_datetime(df['OrderDate'], utc=True)
    sched_t = pd.to_datetime(df['Scheduled_Start_Date'], utc=True)
    canc_t = pd.to_datetime(df['Cancelled_Date'], utc=True)
    known_t = sched_t.where(oc != 'Cancelled', canc_t)

    events = pd.DataFrame({
        key: df[key].values,
        't': known_t.values,
        'is_cancel': (oc == 'Cancelled').values.astype(int),
        'is_ns': (oc == 'NoShow').values.astype(int),
    }).dropna(subset=['t']).sort_values('t', kind='mergesort')

    g = events.groupby(key, sort=False)
    events['n_cancel'] = g['is_cancel'].cumsum()
    events['n_ns'] = g['is_ns'].cumsum()
    events['n_any'] = g.cumcount() + 1
    events['last_ns_t'] = events['t'].where(events['is_ns'] == 1)
    events['last_ns_t'] = events.groupby(key, sort=False)['last_ns_t'].ffill()

    query = pd.DataFrame({key: df[key].values, 't': order_t.values, 'row_id': df.index})
    query = query.dropna(subset=['t']).sort_values('t', kind='mergesort')

    # Strictly earlier events only; same-day events are excluded because
    # dates are truncated to the day and their order cannot be determined
    m = pd.merge_asof(query, events[[key, 't', 'n_cancel', 'n_ns', 'n_any', 'last_ns_t']],
                      on='t', by=key, direction='backward', allow_exact_matches=False)
    m = m.set_index('row_id').reindex(df.index)

    stats = pd.DataFrame(index=df.index)
    for c in ['n_cancel', 'n_ns', 'n_any']:
        stats[c] = m[c].fillna(0).astype(int)
    stats['days_since_ns'] = (pd.Series(order_t.values, index=df.index) - m['last_ns_t']).dt.days
    stats['last_ns_t'] = m['last_ns_t']
    return stats


# %% [prior_cancellations]
def compute_cancelled_counts(df):
    stats = _prior_outcome_stats(df)
    df['NumCancelledTillOrderDate'] = stats['n_cancel'].astype(int)

    def cancelled_to_category(value):
        if value == 0:
            return '0'
        elif value == 1:
            return '1'
        else:
            return '2 and more'

    df['NumCancelledTillOrderDateCategory'] = df['NumCancelledTillOrderDate'].apply(cancelled_to_category)
    return df


# %% [last_no_show]
def compute_no_show_dates(df):
    stats = _prior_outcome_stats(df)
    n_any, n_cancel, n_ns = stats['n_any'], stats['n_cancel'], stats['n_ns']
    n_show = n_any - n_cancel - n_ns
    d = stats['days_since_ns']

    # Same category structure as before, computed only from outcomes
    # known before the current OrderDate
    df['LastNoShowDateCategory'] = np.select(
        [
            n_any == 0,                          # no known prior outcome
            (n_ns > 0) & (d <= 30),
            (n_ns > 0) & (d <= 90),
            (n_ns > 0) & (d <= 180),
            n_ns > 0,
            n_cancel == n_any,                   # all prior outcomes were cancellations
            n_show == n_any,                     # all prior outcomes were shows
        ],
        [
            'First Appointment',
            'Less than 1 month',
            '1-3 months',
            '3-6 months',
            'More than 6 months',
            'All Cancelled',
            'Appeared to All Appointments',
        ],
        default='Mix Show & Cancelled')          # prior shows and cancellations, no no-show

    # Date of the last prior no-show, or the category label when there is none
    df['LastNoShowDate'] = stats['last_ns_t'].astype(object).where(
        n_ns > 0, df['LastNoShowDateCategory'])
    return df


# %% [rescheduling_links]
# Function to get rescheduling details
def get_rescheduling_details(appointment, cancel_scheduled_start, cancel_shift, cancel_type_procedure):
    timing_status = "After" if appointment['Scheduled_Start_Date'] > cancel_scheduled_start else "Before"
    shift_status = f"{cancel_shift}-{appointment['ScheduledShift']}" if cancel_shift != appointment['ScheduledShift'] else "Same"
    procedure_status = f"{cancel_type_procedure}-{appointment['Type_Procedure']}" if cancel_type_procedure != appointment['Type_Procedure'] else "Same"
    return timing_status, shift_status, procedure_status


def create_rescheduled_df(df):
    # Sort df based on the "Scheduled_Start_Date" column
    sorted_df = df.sort_values(by=['patient_key', 'OrderDate', 'Scheduled_Start_Date'])

    # Reset the index of the sorted DataFrame
    sorted_df.reset_index(drop=True, inplace=True)
    # Initialize variables
    rescheduled_data = []  # List to store information about rescheduled appointments
    used_appointments = set()  # Set to track appointments that have been linked to a cancellation
    appointment_counts = sorted_df['patient_key'].value_counts()

    # Extended analysis for each appointment in the sorted DataFrame
    for index, row in sorted_df.iterrows():
        patient_id = row['patient_key']
        current_order_date = row['OrderDate']
        current_scheduled_start = row['Scheduled_Start_Date']
        current_type_procedure = row['Type_Procedure']
        appointment_status = row['Show/NoShow/Cancelled']

        LeadTime_Range = row['LeadTimeRange']
        # Retrieve status and gap days since the last appointment
        previous_status, gap_days_since_last_appointment = get_previous_appointment_status(patient_id,
                                                                                           current_order_date, sorted_df)

        cancel_order_date = row['OrderDate']
        cancel_scheduled_start = row['Scheduled_Start_Date']
        cancel_shift = row['ScheduledShift']
        cancel_type_procedure = row['Type_Procedure']
        cancel_date = pd.Timestamp(row['Cancelled_Date']) if not pd.isna(row['Cancelled_Date']) else None

        # Append each row's data including the required columns


        # Handle special cases
        if appointment_counts[patient_id] == 1:
            rescheduled_data.append({
                'patient_key': patient_id,
                'OrderDate': current_order_date,
                'Scheduled_Start_Date': current_scheduled_start,
                'Type_Procedure': current_type_procedure,
                'Current_Appointment_Status' : appointment_status,
                'LeadTimeRange': LeadTime_Range,
                'Previous_Appointment_Status': previous_status,
                'Days_Since_Last_Appointment': gap_days_since_last_appointment,
                'Cancelled_Date': cancel_date,
                'Cancelled_Order_Date': cancel_order_date,
                'Cancelled_Scheduled_Start_Date': cancel_scheduled_start,
                'Next_Scheduled_Order_Date': 'One Appointment Only',
                'Next_Scheduled_Start_Date': 'One Appointment Only',
                'Rescheduling_Status': 'One Appointment Only',
                'Timing_Status': 'One Appointment Only',
                'Shift_Status': 'One Appointment Only',
                'Type_Procedure_Status': 'One Appointment Only'
            })
            continue  # Skip to the next row
        if pd.isna(row['Cancelled_Date']):
            rescheduled_data.append({
                'patient_key': patient_id,
                'OrderDate': current_order_date,
                'Scheduled_Start_Date': current_scheduled_start,
                'Type_Procedure': current_type_procedure,
                'Current_Appointment_Status' : appointment_status,
                'LeadTimeRange': LeadTime_Range,
                'Previous_Appointment_Status': previous_status,
                'Days_Since_Last_Appointment': gap_days_since_last_appointment,
                'Cancelled_Date': np.nan,
                'Cancelled_Order_Date': cancel_order_date,
                'Cancelled_Scheduled_Start_Date': cancel_scheduled_start,
                'Next_Scheduled_Order_Date': 'NoCancelDate',
                'Next_Scheduled_Start_Date': 'NoCancelDate',
                'Rescheduling_Status': 'NoCancelDate',
                'Timing_Status': 'NoCancelDate',
                'Shift_Status': 'NoCancelDate',
                'Type_Procedure_Status': 'NoCancelDate'
            })
            continue  # Skip to the next row


        # Process subsequent appointments
        subsequent_appointments = sorted_df[
            (sorted_df['patient_key'] == patient_id) &
            (sorted_df['OrderDate'] > cancel_order_date) &
            (~sorted_df.index.isin(used_appointments))
        ].sort_values(by=['OrderDate', 'Scheduled_Start_Date'])

        if not subsequent_appointments.empty:
            # Process the first subsequent appointment
            first_subsequent_appointment = subsequent_appointments.iloc[0]
            used_appointments.add(first_subsequent_appointment.name)  # Mark this appointment as used
            days_gap_from_Cancelled = (first_subsequent_appointment['OrderDate'] - cancel_order_date).days
            timing_status, shift_status, procedure_status = get_rescheduling_details(first_subsequent_appointment, cancel_scheduled_start, cancel_shift, cancel_type_procedure)
            rescheduling_status = f"Scheduled after {days_gap_from_Cancelled} days"
        else:
            # Handle no subsequent appointment
            rescheduling_status = "Didnt Schedule Another Appointment"
            timing_status, shift_status, procedure_status = "No Scheduled Appointment", "No Scheduled Appointment", "No Scheduled Appointment"

        rescheduled_data.append({
            'patient_key': patient_id,
            'OrderDate': current_order_date,
            'Scheduled_Start_Date': current_scheduled_start,
            'Type_Procedure': current_type_procedure,
            'Current_Appointment_Status' : appointment_status,
            'LeadTimeRange': LeadTime_Range,
            'Previous_Appointment_Status': previous_status,
            'Days_Since_Last_Appointment': gap_days_since_last_appointment,
            'Cancelled_Date': cancel_date,
            'Cancelled_Order_Date': cancel_order_date,
            'Cancelled_Scheduled_Start_Date': cancel_scheduled_start,
            'Next_Scheduled_Order_Date': first_subsequent_appointment['OrderDate'] if not subsequent_appointments.empty else 'Didnt Schedule Another Appointment',
            'Next_Scheduled_Start_Date': first_subsequent_appointment['Scheduled_Start_Date'] if not subsequent_appointments.empty else 'Didnt Schedule Another Appointment',
            'Rescheduling_Status': rescheduling_status,
            'Timing_Status': timing_status,
            'Shift_Status': shift_status,
            'Type_Procedure_Status': procedure_status
        })

   # Convert the results list to a DataFrame
    rescheduled_df = pd.DataFrame(rescheduled_data)

    # Extract days gap
    rescheduled_df['Gap_in_days'] = rescheduled_df['Rescheduling_Status'].str.extract('(\d+)').astype(float)

    # Define bins for rescheduling
    bins = [0, 1, 7, 14 ,15, np.inf]
    labels = ['On cancelation day', '1 day after', '1-7 days', '8-14 days', '15+ days']

    # Apply binning
    rescheduled_df['Binned_Rescheduling'] = pd.cut(rescheduled_df['Gap_in_days'],
                                                   bins=bins, labels=labels, right=True, include_lowest=True)

    # New categories to add
    new_categories = ["Didn't Schedule Another Appointment", "NoCancelDate", "One Appointment Only"]

    # Filter out categories that are already present
    categories_to_add = [cat for cat in new_categories if cat not in rescheduled_df['Binned_Rescheduling'].cat.categories]

    # Add new categories
    if categories_to_add:
        rescheduled_df['Binned_Rescheduling'] = rescheduled_df['Binned_Rescheduling'].cat.add_categories(categories_to_add)

    # Fill missing values based on special cases
    rescheduled_df.loc[rescheduled_df['Rescheduling_Status'] == 'NoCancelDate', 'Binned_Rescheduling'] = 'NoCancelDate'
    rescheduled_df.loc[rescheduled_df['Rescheduling_Status'] == 'One Appointment Only', 'Binned_Rescheduling'] = 'One Appointment Only'
    rescheduled_df['Binned_Rescheduling'] = rescheduled_df['Binned_Rescheduling'].fillna("Didn't Schedule Another Appointment")

    # Convert the 'Days_Since_Last_Appointment' column to 'category' dtype
    rescheduled_df['Days_Since_Last_Appointment'] = rescheduled_df['Days_Since_Last_Appointment'].astype('category')

    # Define the new category
    new_category = 'No_Last_Appointment'

    # Check if the new category exists in the column's categories, if not, add it
    if new_category not in rescheduled_df['Days_Since_Last_Appointment'].cat.categories:
        rescheduled_df['Days_Since_Last_Appointment'] = rescheduled_df['Days_Since_Last_Appointment'].cat.add_categories(new_category)

    # Replace NaN values with the new category
    rescheduled_df['Days_Since_Last_Appointment'].fillna(new_category, inplace=True)

    # Separate data into numeric and non-numeric parts
    numeric_values = rescheduled_df['Days_Since_Last_Appointment'].apply(lambda x: pd.to_numeric(x, errors='coerce')).dropna()
    non_numeric_values = rescheduled_df['Days_Since_Last_Appointment'].loc[~rescheduled_df.index.isin(numeric_values.index)]


    # Define bins and labels for numerical data
    binsN = [-np.inf, -30, -1, 0, 30, np.inf]
    #labelsN = ['< -30', '-30 to -1', '0', '1 to 30', '> 30']
    labelsN = ['More than 30 days before', '1 to 30 days before', 'On the same day', '1 to 30 days after', 'More than 30 days after']


    # Bin the numerical data based on 'Days_Since_Last_Appointment'
    num_data = pd.cut(numeric_values, bins=binsN, labels=labelsN)

    # Combine the binned numeric data and the non-numeric data
    #combined_data = num_data.append(non_numeric_values)
    combined_data = pd.concat([num_data, non_numeric_values], axis=0)

    # Add the new 'Days_Since_Last_Appointment' column to the original DataFrame
    rescheduled_df['Days_Since_Last_Appointment_Range'] = combined_data


    return rescheduled_df


# %% [categorize_variables]
def categorize_variables(df):
    # Calculate percentage of NoShows from appointments
    df['%NoShowFromAppointment'] = round(pd.to_numeric(df['NumOfNoShows'], errors='coerce') /
                                         pd.to_numeric(df['NumOfAppointments'], errors='coerce') * 100, 0)

    # NoShowsPercent binning

    df['NoShowsPercentRange'] = pd.cut(df['%NoShowFromAppointment'],
                                       bins=NoShowsPercent_bins, labels=NoShowsPercent_labels)

    # Calculate percentage of NoShows from MRI appointments
    df['%NoShowFromMRI'] = round(pd.to_numeric(df['NumOfNoShowsMRI'], errors='coerce') /
                                 pd.to_numeric(df['NumOfMRI'], errors='coerce') * 100, 0)

    # NumOfMRINoShow binning

    df['MRINoShowsPercentRange'] = pd.cut(df['%NoShowFromMRI'],
                                          bins=NumOfNoShows_bins, labels=NumOfNoShows_labels)

    # Calculate percentage of cancelled appointments
    df['%CancelledFromAppointments'] = round(pd.to_numeric(df['Cancelled'], errors='coerce') /
                                             pd.to_numeric(df['NumOfAppointments'], errors='coerce') * 100, 0)

    # Calculate percentage of cancelled MRI appointments
    df['%CancelledFromMRIs'] = round(pd.to_numeric(df['Cancelled'], errors='coerce') /
                                     pd.to_numeric(df['NumOfMRI'], errors='coerce') * 100, 0)

    # Lead Time binning
    df['DaysFromOrderDateToScheduledDate'] = pd.to_numeric(df['DaysFromOrderDateToScheduledDate'], errors='coerce')


    df['LeadTimeRange'] = pd.cut(df['DaysFromOrderDateToScheduledDate'],
                             bins=days_leadtime_bins,
                             labels=lead_time_labels)


    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    df['AgeRange'] = pd.cut(df['Age'], bins=Age_bins, labels=Age_labels)


    return df


# %% [bin_days]
def bin_days(value):
    if pd.isna(value) or isinstance(value, str):
        return value  # Return the original string value
    elif value == 0:
        return 'More than 1 appointment on the same day'
    elif 1 <= value <= 30:
        return '0-30 days'
    elif 31 <= value <= 90:
        return '1-3 months'
    elif 91 <= value <= 180:
        return '3-6 months'
    elif 181 <= value <= 365:
        return '6-12 months'
    elif value > 365:
        return 'More than a year'
    else:
        return 'one appointment only'


# %% [time_between_attended]
def avg_time_between_attended_appointments(df):
    """
    Calculate the average time between attended appointments for each patient and handle cases with only one appointment.

    Parameters:
    - df: The input dataframe containing appointment details.

    Returns:
    - A dataframe with each patient's key and their average days between attended appointments or a specific message for single appointments.
    """

    # Filter the dataframe to only consider rows where NoShow is 0 and Cancelled is 0
    attended_appointments = df[(df['NoShow'] == 0) & (df['Cancelled'] == 0)]

    # Convert 'Scheduled_Start_Date' to datetime for time calculations
    attended_appointments['Scheduled_Start_Date'] = pd.to_datetime(attended_appointments['Scheduled_Start_Date'])

    # Sort the dataframe based on patient_key and date
    attended_appointments = attended_appointments.sort_values(by=['patient_key',
                                                                  'Scheduled_Start_Date'])

    # Calculate the difference between the current and the previous appointment for each patient
    attended_appointments['TimeBetweenAppointments'] = attended_appointments.groupby('patient_key')['Scheduled_Start_Date'].diff()

    # Calculate the average time between appointments for each patient
    average_time_between_appointments = attended_appointments.groupby('patient_key')['TimeBetweenAppointments'].mean().reset_index()

    # Convert the timedelta to days for a more readable result
    average_time_between_appointments['AvgDaysBetweenAppointments'] = average_time_between_appointments['TimeBetweenAppointments'].dt.days

    # Merge the calculated average time between appointments back into the original dataframe
    df = df.merge(average_time_between_appointments[['patient_key',
                                                     'AvgDaysBetweenAppointments']],
                                                      on='patient_key', how='left')

    # Handle patients with only one appointment
    df.loc[df['NumOfAppointments'] == 1, 'AvgDaysBetweenAppointments'] = 'ONE APPOINTMENT ONLY'


    # Create a mapping of patient_key to their appointment count
    appointment_count_per_patient_key = df['patient_key'].value_counts()

    # Identify patients with only one appointment
    single_appointment_patient_keys = appointment_count_per_patient_key[appointment_count_per_patient_key == 1].index

    # Update 'AvgDaysBetweenAppointments' for patients with only one appointment
    df.loc[df['patient_key'].isin(single_appointment_patient_keys), 'AvgDaysBetweenAppointments'] = "ONE APPOINTMENT ONLY"


    # Convert other entries to numeric, coercing non-numeric values to NaN
    df.loc[df['AvgDaysBetweenAppointments'] != 'ONE APPOINTMENT ONLY', 'AvgDaysBetweenAppointments'] = pd.to_numeric(df['AvgDaysBetweenAppointments'], errors='coerce')


    # Handle cases with only one attended appointment
    single_attended = attended_appointments['patient_key'].value_counts() == 1  # Patients with one attended appointment
    single_attended_keys = single_attended[single_attended].index

    # Convert other entries to numeric, coercing non-numeric values to NaN
    df['AvgDaysBetweenAppointments'] = pd.to_numeric(df['AvgDaysBetweenAppointments'],
                                                     errors='coerce')

    # Bin days into categories using the updated bin_days function
    df['AvgDaysBetweenAppointmentsRange'] = df['AvgDaysBetweenAppointments'].apply(bin_days)

    # Handling specific cases with additional logic
    # rows where  'Days_Since_Last_Appointment_Range' has the value 'Patient First Appointment'. sets the 'AvgDaysBetweenAppointmentsRange' column to 'Patient First Appointment'.
    df.loc[df['Days_Since_Last_Appointment_Range'] == 'Patient First Appointment',
           'AvgDaysBetweenAppointmentsRange'] = 'Patient First Appointment'
    df.loc[(df['LastNoShowDateCategory'] == 'All Cancelled') & (pd.to_numeric(df['NumOfAppointments'], errors='coerce') > 1),
           'AvgDaysBetweenAppointmentsRange'] = 'All Cancelled'
    df.loc[df['patient_key'].isin(single_attended_keys), 'AvgDaysBetweenAppointments'] = 'ONE ATTENDED APPOINTMENT ONLY'

    # Identify rows where 'Days_Since_Last_Appointment_Range' is 0
    rows_to_replace = df['Days_Since_Last_Appointment_Range'] == 0

    # Replace 'nan' strings in 'AvgDaysBetweenAppointmentsRange' with 'NO PREVIOUS RECORD' for those rows
    df.loc[rows_to_replace & (df['AvgDaysBetweenAppointmentsRange'] == 'nan'),
           'AvgDaysBetweenAppointmentsRange'] = 'NO PREVIOUS RECORD'

    return df


# %% [no_show_history]
def add_ns_history_column(df):
    conditions = [
        df['LastNoShowDateCategory'] == 'First Appointment',
        df['LastNoShowDateCategory'].isin(
            ['Appeared to All Appointments', 'All Cancelled', 'Mix Show & Cancelled']),
    ]
    categories = ['First_Appointment', 'No_NS_History']
    df['NS_History'] = np.select(conditions, categories, default='Has_NS_History')
    return df


# %% [cancellation_history]
def add_cancellation_history_column(df):
    """
    Adds a 'Cancellation History' column to categorize patients based on their last cancellation record and appointment history.

    Categories:
    - 'First Appointment' if 'AvgDaysBetweenAppointmentsRange' indicates the patient’s first appointment.
    - 'No Cancellation History' if the patient never canceled ('Appeared to All Appointments', 'One appointment only', 'Has NS History', 'Mix Show & NoShow').
    - 'Has Cancellation History' if there is a past cancellation date (not NaN).

    Parameters:
    - df: DataFrame, processed dataset.

    Returns:
    - DataFrame with the new 'Cancellation History' column.
    """

    # Define conditions for categorization
    conditions = [
        df['NumCancelledTillOrderDateCategory'].isin(['2 and more', '1']), # If there is a past cancellation date → Has Cancellation History
        #df['AvgDaysBetweenAppointmentsRange'] == 'Patient First Appointment',  # If explicitly marked as first appointment
        df['NumCancelledTillOrderDateCategory'].isin(['0']) # If there is no past cancellation date

    ]

    # Define corresponding categories
    categories = ['Has_Cancellation_History','No_Cancellation_History']

    # Create the new column
    df['Cancellation_History'] = np.select(conditions, categories, default='Unknown')

    return df


# %% [delete_columns]
def delete_columns(df, columns_to_delete):
    for col in columns_to_delete:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)
    return df


# %% [outcome_column]
def add_show_noshow_Cancelled_column(df):

    """
    Adds two columns to the dataframe:
    1. 'Show/NoShow/Cancelled' - Categorizes each row as 'Show', 'NoShow', or 'Cancelled'.
    2. 'Show' - A binary column where 1 represents 'Show' and 0 represents other statuses.

    Parameters:
        - df: DataFrame, input dataframe

    Returns:
        DataFrame with the added columns.
    """

    # Define the conditions for Show/NoShow/Cancelled column
    conditions = [
        (df["NoShow"] == 1),
        (df["Cancelled"] == 1) & (df["NoShow"] == 0),
        (df["NoShow"] == 0) & (df["Cancelled"] == 0)
    ]

    # Define the corresponding values for each condition
    outcome = ['NoShow', 'Cancelled', 'Show']

    # Create the new categorical column
    df["Show/NoShow/Cancelled"] = np.select(conditions, outcome, default="Unknown")

    # Create the binary 'Show' column: 1 if 'Show', 0 otherwise
    df["Show"] = (df["Show/NoShow/Cancelled"] == "Show").astype(int)

    return df


# %% [date_columns]
def preprocess_date(df):

    features_to_convert = ['OrderDate', 'Cancelled_Date','Scheduled_Start_Date']

    for feature in features_to_convert:
        df[feature] = pd.to_datetime(df[feature], errors='coerce',utc=True) # Convert the column to datetime format
        df.loc[df[feature].isna(), feature] = pd.NaT

    # Extract the hour from 'Cancelled_Date' and 'OrderDate' after ensuring they are datetime objects
    df['Cancelled_Hour'] = df['Cancelled_Date'].dt.hour
    df['Order_Hour'] = df['OrderDate'].dt.hour

    for feature in features_to_convert:
        df[feature] = df[feature].dt.date

    # Drop rows where 'Scheduled_Start_Date' is NaT
    df = df.dropna(subset=['Scheduled_Start_Date'])
    df['Scheduled_Start_Date'] = pd.to_datetime(df['Scheduled_Start_Date'])

    # Extract the year from the 'Scheduled_Start_Date' column
    df['Year'] = df['Scheduled_Start_Date'].dt.year.astype(int)

    df['Cancelled_Date'] = pd.to_datetime(df['Cancelled_Date'], errors='coerce', utc=True)
    df['OrderDate'] = pd.to_datetime(df['OrderDate'], errors='coerce', utc=True)


    return df


# %% [combined_columns]
def Combined_columns(df):

    # Combine AgeRange and Gender_Code
    df['Age_Gender'] = df['AgeRange'].astype(str) + ' - ' + df['Gender_Code'].astype(str)

    # Combine DayOfWeek with ScheduledShift and Gender_Code
    df['Day_Shift'] = df['DayOfWeek'].astype(str) + ' - ' + df['ScheduledShift'].astype(str)

    return df


# %% [negative_values]
def DropNegativeValuesInNumericalColumns(df):
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

    # Drop any rows with negative values in the numerical columns
    df[numerical_cols] = df[numerical_cols].apply(lambda x: x[x >= 0])
    return df


# %% [cancellation_range]
def hours_cancellation_range(df):
    # Convert to UTC if timezone-aware, then to datetime64[ns]
    df['Scheduled_Start_Date'] = pd.to_datetime(df['Scheduled_Start_Date'], utc=True)
    df['Cancelled_Date'] = pd.to_datetime(df['Cancelled_Date'], utc=True)

    # Calculate HourFromCancelationToScheduledTime where it's NaN and both dates are available
    condition = df['HourFromCancelationToScheduledTime'].isna() & df['Cancelled_Date'].notna() & df['Scheduled_Start_Date'].notna()
    df.loc[condition, 'HourFromCancelationToScheduledTime'] = (df['Scheduled_Start_Date'] - df['Cancelled_Date']).dt.total_seconds() / 3600

    # Convert column to numeric
    df['HourFromCancelationToScheduledTime'] = pd.to_numeric(df['HourFromCancelationToScheduledTime'], errors='coerce')

    # Apply the categories to the column
    df['CancellationToAppointmentRange'] = pd.cut(df['HourFromCancelationToScheduledTime'], bins=Hour_bins, labels=CancellationToAppointmentRange)

    return df


# %% [cancelled_flag]
def add_cancelled_columns(df):
    # True cancellation only: no-shows also carry a technical Cancelled_Date
    df['Cancelled'] = (df['Cancelled_Date'].notna() & (df['NoShow'] != 1)).astype(int)

    df['Cancelled_After_Scheduled_Start_Date'] = df['CancellationToAppointmentRange'].apply(
        lambda x: 'Cancelled_After_Scheduled_Start_Date' if x == 'Cancelled_After_Scheduled_Start_Date' else 'Other')
    return df


# %% [previous_appointment]
def get_previous_appointment_status(patient_id, current_order_date, df):
    '''
    Determine the Status of Previous Appointment:
    check the status of the last appointment for each patient before their current appointment.
    It returns whether the last appointment was a 'Show', 'NoShow', or 'Cancelled',
    along with the number of days since last appointment.
    '''
    previous_appointments = df[(df['patient_key'] == patient_id) & (df['OrderDate'] < current_order_date)]
    if previous_appointments.empty:
        return "Patient First Appointment", "Patient First Appointment"  # Indicate first appointment

    last_appointment = previous_appointments.iloc[-1]
    status = 'Show' if last_appointment['NoShow'] == 0 and last_appointment['Cancelled'] == 0 else 'NoShow' if last_appointment['NoShow'] == 1 else 'Cancelled'

    if last_appointment['Scheduled_Start_Date'] is not None:
        gap_date = pd.to_datetime(last_appointment['Scheduled_Start_Date'])

        # Convert gap_date to the same timezone type as current_order_date
        if current_order_date.tzinfo is not None and gap_date.tzinfo is None:
            # Make gap_date timezone-aware
            gap_date = gap_date.tz_localize(current_order_date.tzinfo)
        elif current_order_date.tzinfo is None and gap_date.tzinfo is not None:
            # Make current_order_date timezone-aware
            current_order_date = current_order_date.tz_localize(gap_date.tzinfo)
    else:
        gap_date = None

    # Calculate the gap in days
    if gap_date is not None:
        gap_days_since_last_appointment = (current_order_date - gap_date).days
    else:
        gap_days_since_last_appointment = "N/A"

    return status, gap_days_since_last_appointment


# %% [feature_pipeline]
def adding_features_pipeline(df):
    df.drop_duplicates(subset=['patient_key','Gender_Code',
                               'Scheduled_Start_Date',
                               'Type_Procedure','NoShow','Cancelled'],
                       inplace=True)

    columns_to_drop = ['visit_key','CitizenshipDesc',
                       'modality_type_code','NumOFContrast',
                       'CanceledSurg', 'DoneSurg',
                       'P_AREA','P_CITIZENSHIP','P_NATIONALITY',
                       'LastNoShowDate', 'LastNoShowDateCategory',
                       'NoShowsPercentRange', 'MRINoShowsPercentRange',
                       'Procedure Shifts', 'Procedure Days'
                      ] + [col for col in df.columns if '2015' in col or '2019' in col] \
                        + [col for col in df.columns if col.endswith('_x') or col.endswith('_y')]

    df = delete_columns(df, columns_to_drop)
    df = DropNegativeValuesInNumericalColumns(df)

    df['DaysFromOrderDateToScheduledDate'] = pd.to_numeric(
        df['DaysFromOrderDateToScheduledDate'], errors='coerce')


    df = preprocess_date(df)
    df = hours_cancellation_range(df)              # builds HourFromCancelation..., CancellationToAppointmentRange

    # The outcome is defined before any use
    df = add_cancelled_columns(df)                 # ensures 'Cancelled' and related flags exist
    df = add_show_noshow_Cancelled_column(df)      # builds 'Show/NoShow/Cancelled'
    df = sort_dataframe(df)

    # History features use the outcome
    df = compute_cancelled_counts(df)

    df = compute_no_show_dates(df)
    df = categorize_variables(df)

    rescheduled_df = create_rescheduled_df(df)
    df = df.merge(
        rescheduled_df[['patient_key','OrderDate','Scheduled_Start_Date','Type_Procedure',
                        'Days_Since_Last_Appointment_Range']],
        on=['patient_key','OrderDate','Scheduled_Start_Date','Type_Procedure'],
        how='left'
    )

    df = avg_time_between_attended_appointments(df)
    df = Combined_columns(df)
    df = impute_nan_create_category(df)
    df = add_ns_history_column(df)
    df = add_cancellation_history_column(df)

    columns_with_nan = ['Scheduled_Start_Date', 'OrderDate', 'Show/NoShow/Cancelled']
    conditional_columns = {
        'DaysFromOrderDateToScheduledDate': lambda x: 0 <= x <= 365,
        'NumOfNoShows': lambda x: x <= 203,
        'NumOfAppointments': lambda x: x <= 150,
        'NumOfMRI': lambda x: x <= 130
    }
    df = remove_rows_based_on_multiple_criteria(df, columns_with_nan, conditional_columns)

    print('Count of each data type in the DataFrame after pipeline:\n', df.dtypes.value_counts())
    return df


# %% [bins_and_labels]
Year=  [2021, 2022, 2023]
months_order = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
day_order = ['Sunday','Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
Shift=['Morning', 'Evening', 'Night']
shift_order = ['Morning', 'Evening', 'Night']

Hours= [23, 0, 1, 2, 3, 4, 5, 6, 7, 8,9,10,11,12,13,14,15,16,17,18,19,20,21,22]

Age_bins = [0, 10, 18, 40, 55, 69, 90, 140]
Age_labels = ['lessThen10', '10-18', '18-40', '40-55', '55-69', '69-90','90+']

labels = ['Show', 'NoShow', 'Cancelled']
Label_colors = ['yellowgreen', 'lightcoral', 'maroon','orange', 'gold']


# Lead Time bins and labels (in days)
days_leadtime_bins = [-1, 0, 7, 21, 60, 90, np.inf]
lead_time_labels   = ['Less than 1 day', '1-7', '8-21', '22-60', '61-90', '91+']

lead_time_order = ['91+', '61-90', '22-60', '8-21', '1-7', 'Less than 1 day']


Hour_bins = [-float('inf'), -1, 12, 24, 72, 168, 10000]
CancellationToAppointmentRange= ['Cancelled_After_Scheduled_Start_Date',
                                 'Less than 12 hours',
                                 '12-24 hours',
                                 '1-3 days',
                                 '4-7 days',
                                 'More than 1 week']

time_between_appintments = ['one appointment only', '0-30 days', '1-3 month', '3-6 month', '6-12 month', 'more then a year']

NumOfAppointments_bins  = [0, 1, 2, 8, 15]
NumOfAppointments_labels = ['1','2-8','9-15', '15+']

NumOfNoShows_bins = [-1, 1, 2, 5, 9, 10]
NumOfNoShows_labels = ['0','1','2-5', '6-9', '10+']

NoShowsPercent_bins = [-1, 0, 25, 50, 100]
NoShowsPercent_labels = ['0','less then 25','25-50','50+']

last_no_show_categories = [
                            'FirstAppointment',
                            'NoRecordOfNoShow',
                            'NoShowAtFirstAppointment',
                            'Appered to all appointments',
                            'Less than 1 month',
                            '1-3 months',
                            '3-6 months',
                            'More than 6 months'
                        ]

Day_Shift =['Sunday - Morning',  'Sunday - Evening', 'Sunday - Night',
            'Monday - Morning','Monday - Evening','Monday - Night',
            'Tuesday - Morning', 'Tuesday - Evening',  'Tuesday - Night',
            'Wednesday - Morning', 'Wednesday - Evening',   'Wednesday - Night',
            'Thursday - Morning','Thursday - Evening','Thursday - Night',
             'Friday - Morning','Friday - Evening','Friday - Night',
            'Saturday - Morning','Saturday - Evening', 'Saturday - Night']


# %% [select_features]
def select_features(df, features_list):
    # Select only the columns that are in features_list and exist in df
    existing_cols = [col for col in features_list if col in df.columns]

    # Identify columns from features_list that are not in df
    missing_cols = [col for col in features_list if col not in df.columns]

    # Print the existing and missing columns
    print('\nThe existing columns in df:\n', existing_cols)
    print('\nThe missing columns from features_list in df:\n', missing_cols)

    # Select and return the DataFrame with only the existing columns
    selected_df = df[existing_cols]
    return selected_df
# selected_df = select_features(df, features_list)


# %% [preprocess]
def create_preprocess_dataframe(df1):
    df = df1.copy()
    df['original_index'] = df.index  # Add original index column

    # Drop rows, clean data, etc.
    df = clean_data(df)
    # other initial data cleaning and transformation steps
    # Filter out appointments that were ordered and cancelled on the same day and hour
    to_delete = df[df['Cancelled_Date'].notna() & (df['OrderDate'].dt.date == df['Cancelled_Date'].dt.date)]
    df = df.drop(to_delete.index)

    # Harmonize the labels of the health funds and the procedure types
    correct_mismatch_values(df)

    # Feature engineering, imputation and range rules
    df = adding_features_pipeline(df)

    # Calculate value counts and cumulative percentage
    value_counts = df['Type_Procedure'].value_counts(normalize=True)
    cumulative_percentage = value_counts.cumsum()

    # Find the threshold value to keep the top 90%
    threshold_value = cumulative_percentage[cumulative_percentage <= 0.90].max()

    # Create a mask for values to keep
    values_to_keep = cumulative_percentage[cumulative_percentage <= threshold_value].index

    # Replace values not in the top 90% with 'Other'
    df['Type_Procedure'] = df['Type_Procedure'].apply(lambda x: x if x in values_to_keep else 'Other')


    # At this point, df is preprocessed but without dummy variables and conversion to float32
    # The remaining steps are handled in prepare_training_data function

    return df


# %% [temporal_split]
def prepare_training_data(
    df,
    excluded_features=['original_index'],
    smote=False,
    features_keep=None,
    target_col='Cancelled'
):
    """
    Build train/validation matrices for a cancellation classifier using a feature whitelist.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe that already contains engineered features and the target.
    excluded_features : list, default ['original_index']
        Feature columns to preserve for mapping, but EXCLUDED from model features.
    smote : bool, default False
        Whether to apply SMOTE on the training set (usually False if target is not rare).
    features_keep : list or None
        If provided, keep ONLY these features (plus the target and excluded_features).
        Use your curated WHITELIST here.
    target_col : str, default 'Cancelled'
        Target column name.

    Returns
    -------
    (scaler,
     X_train, y_train,
     X_valid, y_valid,
     X_train_smote, y_train_smote,
     feature_summary, index_mapping)
    """

    # 0) Sanity checks
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in df")

    # 1) If a whitelist is provided, subset df to it (+ target + excluded_features if present)
    cols_to_keep = []
    if features_keep is not None:
        missing = [c for c in features_keep if c not in df.columns]
        if len(missing) > 0:
            print(f"[WARN] Missing in df and will be ignored: {missing}")
        cols_to_keep = [c for c in features_keep if c in df.columns]

    # Always attempt to carry excluded features if they exist
    extra_cols = [c for c in (excluded_features or []) if c in df.columns]
    base_cols = cols_to_keep if cols_to_keep else [c for c in df.columns if c != target_col and c not in (excluded_features or [])]
    final_cols = list(dict.fromkeys(base_cols + [target_col] + extra_cols))
    dfx = df[final_cols].copy()

    for c in dfx.select_dtypes(include=['object']).columns:
        if c != target_col:
            dfx[c] = dfx[c].astype('category')

    # 2) One-hot encode ONLY object/category columns (exclude the target)
    obj_cat = [c for c in dfx.select_dtypes(include=['object','category']).columns if c != target_col]
    dfx = pd.get_dummies(dfx, columns=obj_cat, dtype='uint8')

    # 3) Preserve excluded_features (cast to int32 if exist)
    for f in (excluded_features or []):
        if f in df.columns and f not in dfx.columns:
            dfx[f] = df[f].astype('int32')

    # 4) Split X / y (ensure y is 1D for stratify)
    X = dfx.drop(columns=[target_col], errors='ignore')
    y = dfx[target_col].astype(int).values.ravel()

    # 5) Train/validation split by booking time (temporal validation):
    #    the earliest 75% of bookings train the models, later bookings validate them.
    #    The cut falls between calendar days, so bookings made on the same day stay together.
    order_day = pd.to_datetime(df.loc[X.index, 'OrderDate'], utc=True).dt.normalize()
    cutoff = order_day.sort_values().iloc[int(0.75 * len(order_day))]
    is_train = (order_day < cutoff).to_numpy()
    X_train, X_valid = X[is_train], X[~is_train]
    y_train, y_valid = y[is_train], y[~is_train]
    print(f"Temporal split: training = bookings before {cutoff:%Y-%m-%d} ({is_train.mean():.1%}), "
          f"validation = bookings from {cutoff:%Y-%m-%d} | cancellation rate: "
          f"training {y_train.mean():.3f}, validation {y_valid.mean():.3f}")

    # 6) Drop excluded features from model inputs
    X_train = X_train.drop(columns=(excluded_features or []), errors='ignore')
    X_valid = X_valid.drop(columns=(excluded_features or []), errors='ignore')

    # 7) Scale only continuous numeric columns (do NOT scale uint8 one-hot)
    numeric_cont = list(X_train.select_dtypes(
        include=['int16','int32','int64','float16','float32','float64']
    ).columns)

    if len(numeric_cont) == 0:
        # No continuous numeric features to scale -> keep as-is
        scaler = None
        X_train_final = X_train.copy()
        X_valid_final = X_valid.copy()
        feature_summary = pd.DataFrame(columns=['Feature','Original Value','Count','Normalized Value'])
    else:
        scaler = StandardScaler()
        Xtr_num = X_train[numeric_cont].astype('float32', copy=False)
        Xva_num = X_valid[numeric_cont].astype('float32', copy=False)

        Xtr_num_scaled = pd.DataFrame(
            scaler.fit_transform(Xtr_num), index=Xtr_num.index, columns=numeric_cont
        )
        Xva_num_scaled = pd.DataFrame(
            scaler.transform(Xva_num), index=Xva_num.index, columns=numeric_cont
        )

        X_train_final = pd.concat([X_train.drop(columns=numeric_cont), Xtr_num_scaled], axis=1)
        X_valid_final = pd.concat([X_valid.drop(columns=numeric_cont), Xva_num_scaled], axis=1)

        # Tiny feature summary (only for actually-scaled features)
        feature_summary = []
        for feat in numeric_cont:
            vc = Xtr_num[feat].value_counts()
            for val, cnt in vc.items():
                feature_summary.append({
                    'Feature': feat,
                    'Original Value': val,
                    'Count': int(cnt),
                    'Normalized Value': float(np.mean(Xtr_num_scaled.loc[Xtr_num[feat] == val, feat]))
                })
        feature_summary = pd.DataFrame(feature_summary, columns=['Feature','Original Value','Count','Normalized Value'])

    # 8) Optional SMOTE (off by default). If off → return None for SMOTE outputs.
    X_train_smote, y_train_smote = None, None
    if smote:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=42)
        X_train_smote, y_train_smote = sm.fit_resample(X_train_final, y_train)

    # 9) Index mapping (if exists), otherwise a simple range
    if 'original_index' in df.columns:
        index_mapping = pd.DataFrame({'original_index': df['original_index']})
    else:
        index_mapping = pd.DataFrame({'original_index': np.arange(len(df))})

    # 10) Tiny feature summary for scaled numeric columns
    feature_summary = []
    for feat in numeric_cont:
        vc = Xtr_num[feat].value_counts()
        for val, cnt in vc.items():
            feature_summary.append({
                'Feature': feat,
                'Original Value': val,
                'Count': int(cnt),
                'Normalized Value': float(np.mean(Xtr_num_scaled.loc[Xtr_num[feat] == val, feat]))
            })
    feature_summary = pd.DataFrame(feature_summary, columns=['Feature','Original Value','Count','Normalized Value'])

    return (scaler,
            X_train_final, y_train,
            X_valid_final, y_valid,
            X_train_smote, y_train_smote,
            feature_summary, index_mapping)


# %% [preprocessing_seed]
np.random.seed(1) # determined seed to get the same result


# %% [run_preprocessing]
preprocessed_df = create_preprocess_dataframe(df_MRI)


# %% [outcome_check]
# Check of the outcome definition after preprocessing (shares only)
print(preprocessed_df["Show/NoShow/Cancelled"].value_counts(normalize=True).round(4).to_string())
_c = pd.to_datetime(preprocessed_df["Cancelled_Date"], errors="coerce", utc=True)
_s = pd.to_datetime(preprocessed_df["Scheduled_Start_Date"], errors="coerce", utc=True)
print(f"Cancellations dated after the exam day: "
      f"{(preprocessed_df['Cancelled'].eq(1) & (_c > _s)).mean():.4%}")
del _c, _s


# %% [remove_duplicates]
# Remove exact duplicate rows created by the rescheduling merge
n_before = len(preprocessed_df)
preprocessed_df = preprocessed_df.drop_duplicates(subset='original_index', keep='first')
print(f"Removed {n_before - len(preprocessed_df):,} duplicate rows; "
      f"preprocessed_df = {len(preprocessed_df):,}")
assert preprocessed_df['original_index'].is_unique


# %% [modeling_population]
# ============================================================
# Modeling population
# ============================================================
LT_COL = 'DaysFromOrderDateToScheduledDate'
MAX_LT = 365
HISTORY_START = pd.Timestamp('2022-01-01', tz='UTC')   # at least one year of observable history

# Last booking date for which every LT up to MAX_LT is observable in the data
data_end = preprocessed_df['Scheduled_Start_Date'].max()
booking_end = data_end - pd.Timedelta(days=MAX_LT)

model_mask = (
    (preprocessed_df['OrderDate'] >= HISTORY_START) &
    (preprocessed_df['OrderDate'] <= booking_end) &
    (preprocessed_df[LT_COL] <= MAX_LT)
)
model_df = preprocessed_df[model_mask].copy()

print(f"Data end (last exam date):  {data_end.date()}")
print(f"Booking window:             {HISTORY_START.date()} to {booking_end.date()}")
print(f"Modeling population:        {len(model_df):,} appointments, "
      f"{int(model_df['Cancelled'].sum()):,} cancellations "
      f"({model_df['Cancelled'].mean():.1%})")
