
import pandas as pd
import numpy as np
import os

# 1. Load raw subscribers with string dtype and disable default NA handling to preserve raw values
df = pd.read_csv('data/raw_subscribers.csv', dtype=str, keep_default_na=False)

# 2. Define helper to identify missing values (empty after trimming, or NA, null, None)
missing_placeholders = {'na', 'null', 'none', ''}
def is_missing(val):
    if val is None:
        return True
    return str(val).strip().lower() in missing_placeholders

# 3. Read valid plans from plans.csv
plans_df = pd.read_csv('data/plans.csv', dtype=str, keep_default_na=False)
valid_plan_ids = set(plans_df['plan_id'].tolist())

# Initialize dictionary to collect check counts
audit = {}

# Check 1: total rows
audit['rows'] = len(df)

# Check 2: exact duplicate rows
audit['exact_duplicate_rows'] = df.duplicated(keep='first').sum()

# De-duplicate exactly identical rows to proceed with the next keys
df_no_exact = df.drop_duplicates(keep='first')

# Check 3: key duplicate rows after exact duplicates are removed
audit['key_duplicate_rows_after_exact'] = df_no_exact.duplicated(subset=['subscriber_id'], keep='first').sum()

# Helper lists for checks
tenure_missing_mask = df['tenure_months'].apply(is_missing)
charges_missing_mask = df['monthly_charges_inr'].apply(is_missing)
calls_missing_mask = df['support_calls_30d'].apply(is_missing)
plan_missing_mask = df['plan_id'].apply(is_missing)

# Check 4-7: missing values
audit['missing_tenure_months'] = tenure_missing_mask.sum()
audit['missing_monthly_charges_inr'] = charges_missing_mask.sum()
audit['missing_support_calls_30d'] = calls_missing_mask.sum()
audit['missing_plan_id'] = plan_missing_mask.sum()

# Check 8-9: distinct raw structures (case and whitespace included)
audit['contract_distinct_raw'] = df['contract'].nunique()
audit['city_distinct_raw'] = df['city'].nunique()

# Function to parse integers safely
def safe_to_int(val):
    if is_missing(val):
        return None
    try:
        return int(float(str(val).strip()))
    except ValueError:
        return None

tenures = df['tenure_months'].apply(safe_to_int)
charges = df['monthly_charges_inr'].apply(safe_to_int)

# Check 10: tenure out of range (not within 1 to 72 inclusive, ignoring missing/invalid strings)
tenure_out_of_range = 0
for t in tenures:
    if t is not None and (t < 1 or t > 72):
        tenure_out_of_range += 1
audit['tenure_out_of_range'] = tenure_out_of_range

# Check 11: monthly charges not positive (<= 0, ignoring missing/invalid strings)
monthly_charges_not_positive = 0
for c in charges:
    if c is not None and c <= 0:
        monthly_charges_not_positive += 1
audit['monthly_charges_not_positive'] = monthly_charges_not_positive

# Check 12: billing total mismatch
# Counted only when tenure is in range (1-72) and charges are positive (>0)
billing_total_mismatch = 0
for idx, row in df.iterrows():
    t = tenures.iloc[idx]
    c = charges.iloc[idx]
    if t is not None and 1 <= t <= 72 and c is not None and c > 0:
        try:
            total_billed = int(float(str(row['total_billed_inr']).strip()))
            expected = t * c
            if total_billed != expected:
                billing_total_mismatch += 1
        except (ValueError, TypeError):
            billing_total_mismatch += 1
audit['billing_total_mismatch'] = billing_total_mismatch

# Check 13: unparseable signup date
unparseable_signup_date = pd.to_datetime(df['signup_date'], errors='coerce').isna().sum()
audit['unparseable_signup_date'] = unparseable_signup_date

# Check 14: unknown plan id (non-empty but not found in plans.csv)
unknown_plan_id = 0
for p in df['plan_id']:
    if not is_missing(p) and p not in valid_plan_ids:
        unknown_plan_id += 1
audit['unknown_plan_id'] = unknown_plan_id

# Write report to outputs/audit_report.csv
os.makedirs('outputs', exist_ok=True)
audit_report_df = pd.DataFrame(list(audit.items()), columns=['check', 'value'])
audit_report_df.to_csv('outputs/audit_report.csv', index=False)

# Display the audit report
display(audit_report_df)

import os
import re
import csv
import json
import hashlib
import random
import pandas as pd
import numpy as np

def compute_sha256(filepath):
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for byte_block in iter(lambda: f.read(4096), b''):
            sha256.update(byte_block)
    return sha256.hexdigest()

def clean_pipeline():
    log = {}
    rejected_records = []

    # 1. Read with dtype=str, keep_default_na=False, trim and collapse inner spaces
    df = pd.read_csv('data/raw_subscribers.csv', dtype=str, keep_default_na=False)
    for col in df.columns:
        df[col] = df[col].astype(str).apply(lambda x: ' '.join(x.strip().split()))

    # 2. Turn "", NA, null, None to missing in every col except cancellation_reason
    missing_placeholders = {'', 'na', 'null', 'none'}
    for col in df.columns:
        if col != 'cancellation_reason':
            df[col] = df[col].apply(lambda x: '' if x.lower() in missing_placeholders else x)

    # 3. Standardize text cases and formats
    df['name'] = df['name'].apply(lambda x: x.title() if x != '' else '')

    def clean_phone(p):
        digits = re.sub(r'\D', '', p)
        return digits[-10:] if len(digits) >= 10 else digits
    df['phone'] = df['phone'].apply(clean_phone)

    def clean_contract(c):
        if c == '':
            return ''
        c_low = c.lower().replace(' ', '-')
        if c_low in ['mnth-to-month', 'monthto-month'] or 'mnth' in c_low:
            return 'month-to-month'
        return c_low
    df['contract'] = df['contract'].apply(clean_contract)
    df['city'] = df['city'].apply(lambda x: x.title() if x != '' else '')

    # 4. Drop exact duplicates and handle duplicate keys with latest last_updated
    initial_count = len(df)
    df_dedup = df.drop_duplicates(keep='first')
    exact_dups_dropped = initial_count - len(df_dedup)
    log['exact_duplicates_dropped'] = int(exact_dups_dropped)

    df_dedup = df_dedup.copy()
    df_dedup['temp_idx'] = range(len(df_dedup))
    df_dedup['parsed_date'] = pd.to_datetime(df_dedup['last_updated'], errors='coerce')
    df_dedup = df_dedup.sort_values(by=['subscriber_id', 'parsed_date', 'temp_idx'], ascending=[True, True, True])

    final_rows = []
    stale_keys_dropped = 0
    for sid, group in df_dedup.groupby('subscriber_id'):
        if len(group) > 1:
            stale_keys_dropped += (len(group) - 1)
        final_rows.append(group.iloc[-1])

    df_clean = pd.DataFrame(final_rows).sort_values('temp_idx').drop(columns=['temp_idx', 'parsed_date'])
    log['stale_key_duplicates_dropped'] = int(stale_keys_dropped)

    # 5. Reject missing or unknown plan_ids
    plans_df = pd.read_csv('data/plans.csv', dtype=str, keep_default_na=False)
    valid_plan_ids = set(plans_df['plan_id'].unique())

    valid_rows = []
    rejected_subs_count = 0
    for _, row in df_clean.iterrows():
        pid = row['plan_id']
        if pid == '':
            rejected_records.append({'entity': 'subscriber', 'record_id': row['subscriber_id'], 'reason': 'missing_plan_id'})
            rejected_subs_count += 1
        elif pid not in valid_plan_ids:
            rejected_records.append({'entity': 'subscriber', 'record_id': row['subscriber_id'], 'reason': 'unknown_plan_id'})
            rejected_subs_count += 1
        else:
            valid_rows.append(row)

    df_valid = pd.DataFrame(valid_rows)
    log['rejected_subscribers'] = int(rejected_subs_count)

    # 6. Convert numeric columns and validate boundaries
    def parse_numeric(val, is_float=False):
        if val == '':
            return np.nan
        try:
            return float(val) if is_float else int(float(val))
        except ValueError:
            return np.nan

    df_valid['tenure_months_num'] = df_valid['tenure_months'].apply(lambda x: parse_numeric(x, False))
    df_valid['monthly_charges_num'] = df_valid['monthly_charges_inr'].apply(lambda x: parse_numeric(x, True))
    df_valid['support_calls_num'] = df_valid['support_calls_30d'].apply(lambda x: parse_numeric(x, False))

    df_valid.loc[(df_valid['tenure_months_num'] < 1) | (df_valid['tenure_months_num'] > 72), 'tenure_months_num'] = np.nan
    df_valid.loc[df_valid['monthly_charges_num'] <= 0, 'monthly_charges_num'] = np.nan

    df_valid['tenure_months_imputed'] = df_valid['tenure_months_num'].isna()
    df_valid['monthly_charges_inr_imputed'] = df_valid['monthly_charges_num'].isna()
    df_valid['support_calls_30d_imputed'] = df_valid['support_calls_num'].isna()

    # 7. Imputations
    tenure_median = df_valid['tenure_months_num'].median()
    calls_median = df_valid['support_calls_num'].median()
    df_valid['tenure_months_num'] = df_valid['tenure_months_num'].fillna(tenure_median)
    df_valid['support_calls_num'] = df_valid['support_calls_num'].fillna(calls_median)

    plan_medians = df_valid.groupby('plan_id')['monthly_charges_num'].median()
    df_valid['monthly_charges_num'] = df_valid.apply(
        lambda r: plan_medians[r['plan_id']] if pd.isna(r['monthly_charges_num']) else r['monthly_charges_num'], axis=1
    )

    log['imputed_tenure_months'] = int(df_valid['tenure_months_imputed'].sum())
    log['imputed_monthly_charges_inr'] = int(df_valid['monthly_charges_inr_imputed'].sum())
    log['imputed_support_calls_30d'] = int(df_valid['support_calls_30d_imputed'].sum())

    # 8. Date Parsing
    parsed_dates = pd.to_datetime(df_valid['signup_date'], errors='coerce')
    df_valid['signup_date_clean'] = parsed_dates.apply(lambda x: x.strftime('%Y-%m-%d') if pd.notnull(x) else '')
    df_valid['signup_date_invalid'] = parsed_dates.isna()
    log['signup_date_invalid_flagged'] = int(df_valid['signup_date_invalid'].sum())

    # 9. Billing Mismatch Evaluation
    billing_mismatch_flags = []
    for _, row in df_valid.iterrows():
        if row['tenure_months_imputed'] or row['monthly_charges_inr_imputed']:
            billing_mismatch_flags.append(False)
        else:
            try:
                total = int(float(row['total_billed_inr']))
                expected = int(row['tenure_months_num']) * int(row['monthly_charges_num'])
                billing_mismatch_flags.append(total != expected)
            except (ValueError, TypeError):
                billing_mismatch_flags.append(True)
    df_valid['billing_mismatch'] = billing_mismatch_flags
    log['billing_mismatch_flagged'] = int(df_valid['billing_mismatch'].sum())

    # 10. Columns formatting and outputting
    df_valid['tenure_months'] = df_valid['tenure_months_num'].astype(int)
    df_valid['monthly_charges_inr'] = df_valid['monthly_charges_num'].round(1)
    df_valid['support_calls_30d'] = df_valid['support_calls_num'].astype(int)
    df_valid['retention_offer_declined'] = df_valid['retention_offer_declined'].astype(int)
    df_valid['churned'] = df_valid['churned'].astype(int)
    df_valid['signup_date'] = df_valid['signup_date_clean']

    cols_to_save = [
        'subscriber_id', 'name', 'phone', 'city', 'plan_id', 'contract', 'tenure_months',
        'monthly_charges_inr', 'support_calls_30d', 'autopay', 'signup_date', 'cancellation_reason',
        'retention_offer_declined', 'churned', 'tenure_months_imputed', 'monthly_charges_inr_imputed',
        'support_calls_30d_imputed', 'billing_mismatch', 'signup_date_invalid'
    ]

    df_subscribers_final = df_valid[cols_to_save].sort_values('subscriber_id').reset_index(drop=True)
    os.makedirs('data/clean', exist_ok=True)
    df_subscribers_final.to_csv('data/clean/subscribers.csv', index=False)
    log['subscribers_out'] = len(df_subscribers_final)

    # Clean Tickets & Usage
    valid_subscriber_ids = set(df_subscribers_final['subscriber_id'].unique())

    with open('data/ticket_store.json', 'r', encoding='utf-8') as f:
        tickets = json.load(f)

    clean_tickets = []
    rejected_tickets_cnt = 0
    for t in tickets:
        if t['subscriber_id'] not in valid_subscriber_ids:
            rejected_records.append({'entity': 'ticket', 'record_id': t['ticket_id'], 'reason': 'orphan_subscriber'})
            rejected_tickets_cnt += 1
        else:
            clean_tickets.append(t)

    df_tickets = pd.DataFrame(clean_tickets)
    df_tickets = df_tickets.sort_values('ticket_id').reset_index(drop=True)
    df_tickets.to_csv('data/clean/tickets.csv', index=False)
    log['tickets_out'] = len(df_tickets)
    log['rejected_tickets'] = rejected_tickets_cnt

    df_usage = pd.read_csv('data/monthly_usage.csv', dtype=str, keep_default_na=False)
    clean_usage = []
    rejected_usage_cnt = 0
    for _, row in df_usage.iterrows():
        if row['subscriber_id'] not in valid_subscriber_ids:
            record_key = f"{row['subscriber_id']}|{row['month']}"
            rejected_records.append({'entity': 'monthly_usage', 'record_id': record_key, 'reason': 'orphan_subscriber'})
            rejected_usage_cnt += 1
        else:
            clean_usage.append(row)

    df_usage_final = pd.DataFrame(clean_usage).reset_index(drop=True)
    df_usage_final['data_gb'] = df_usage_final['data_gb'].astype(float)
    df_usage_final.to_csv('data/clean/monthly_usage.csv', index=False)
    log['usage_rows_out'] = len(df_usage_final)
    log['rejected_usage_rows'] = rejected_usage_cnt

    pd.DataFrame(rejected_records).to_csv('outputs/rejected_rows.csv', index=False)
    return log

# Dual pipeline run
log_run1 = clean_pipeline()
sha1 = compute_sha256('data/clean/subscribers.csv')

log_run2 = clean_pipeline()
sha2 = compute_sha256('data/clean/subscribers.csv')

log_run2['sha256_run1'] = sha1
log_run2['sha256_run2'] = sha2

with open('outputs/clean_log.json', 'w', encoding='utf-8') as f:
    json.dump(log_run2, f, indent=2)

print("Clean Run Metrics:")
print(json.dumps(log_run2, indent=2))

# Task 6: Imputation Cost Evaluation
import random
import pandas as pd
import numpy as np

df_sub = pd.read_csv('data/clean/subscribers.csv')

# Select subscribers with verified original raw charges
valid_subs = df_sub[~df_sub['monthly_charges_inr_imputed']].copy().sort_values('subscriber_id')
n = len(valid_subs)

# Random selection with seed 7
rng_exp = random.Random(7)
sample_indices = rng_exp.sample(range(n), 200)

true_charges = valid_subs['monthly_charges_inr'].values
masked_charges = true_charges.copy()
for idx in sample_indices:
    masked_charges[idx] = np.nan

valid_subs['masked_charges'] = masked_charges

# Imputation A: Global Mean
global_mean = np.nanmean(masked_charges)
pred_mean = np.where(np.isnan(masked_charges), global_mean, masked_charges)

# Imputation B: Global Median
global_median = np.nanmedian(masked_charges)
pred_median = np.where(np.isnan(masked_charges), global_median, masked_charges)

# Imputation C: Plan Median
plan_medians_masked = valid_subs.groupby('plan_id')['masked_charges'].median()
pred_plan_median = []
for i, row in valid_subs.reset_index(drop=True).iterrows():
    if pd.isna(row['masked_charges']):
        pred_plan_median.append(plan_medians_masked[row['plan_id']])
    else:
        pred_plan_median.append(row['masked_charges'])
pred_plan_median = np.array(pred_plan_median)

# Calculate Mean Absolute Error (MAE) for the masked 200 entries
target_indices = np.array(sample_indices)
mae_mean = np.mean(np.abs(true_charges[target_indices] - pred_mean[target_indices]))
mae_median = np.mean(np.abs(true_charges[target_indices] - pred_median[target_indices]))
mae_plan_median = np.mean(np.abs(true_charges[target_indices] - pred_plan_median[target_indices]))

experiment_results = [
    {'strategy': 'global_mean', 'mae_inr': round(mae_mean, 4)},
    {'strategy': 'global_median', 'mae_inr': round(mae_median, 4)},
    {'strategy': 'plan_median', 'mae_inr': round(mae_plan_median, 4)}
]

df_exp = pd.DataFrame(experiment_results)
os.makedirs('outputs', exist_ok=True)
df_exp.to_csv('outputs/imputation_experiment.csv', index=False)

print("Imputation Experiment Table:")
display(df_exp)
