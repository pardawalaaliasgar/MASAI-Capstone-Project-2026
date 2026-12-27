
import sqlite3
import pandas as pd
import os

db_path = 'data/care.db'
if os.path.exists(db_path):
    os.remove(db_path)

conn = sqlite3.connect(db_path)
cursor = conn.cursor()
cursor.execute("PRAGMA foreign_keys = ON;")

# Create plans table
cursor.execute("""
CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);
""")

# Create subscribers table
cursor.execute("""
CREATE TABLE subscribers (
    subscriber_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT NOT NULL UNIQUE,
    city TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    contract TEXT NOT NULL,
    tenure_months INTEGER NOT NULL,
    monthly_charges_inr REAL NOT NULL,
    support_calls_30d INTEGER NOT NULL DEFAULT 0,
    autopay INTEGER NOT NULL,
    signup_date TEXT,
    cancellation_reason TEXT,
    retention_offer_declined INTEGER NOT NULL,
    churned INTEGER NOT NULL,
    country TEXT NOT NULL DEFAULT 'India',
    FOREIGN KEY (plan_id) REFERENCES plans (plan_id)
);
""")

# Create agents table
cursor.execute("""
CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);
""")

# Create tickets table
cursor.execute("""
CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    subscriber_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    priority TEXT NOT NULL,
    city TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    resolution_hours REAL,
    text TEXT NOT NULL,
    FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id),
    FOREIGN KEY (agent_id) REFERENCES agents (agent_id)
);
""")

# Create monthly_usage table
cursor.execute("""
CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL,
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id)
);
""")

conn.commit()

# Load clean datasets
plans_df = pd.read_csv('data/plans.csv')
subs_df = pd.read_csv('data/clean/subscribers.csv')
agents_df = pd.read_csv('data/agents.csv')
tickets_df = pd.read_csv('data/clean/tickets.csv')
usage_df = pd.read_csv('data/clean/monthly_usage.csv')

# Exclude book-keeping imputed/flag columns
subs_db_cols = [
    'subscriber_id', 'name', 'phone', 'city', 'plan_id', 'contract', 'tenure_months',
    'monthly_charges_inr', 'support_calls_30d', 'autopay', 'signup_date',
    'cancellation_reason', 'retention_offer_declined', 'churned'
]
subs_db_df = subs_df[subs_db_cols].copy()

# Map autopay Yes/No -> 1/0
subs_db_df['autopay'] = subs_db_df['autopay'].map({'Yes': 1, 'No': 0})

# Set country column to default or handle implicitly (we will let SQLite use the default by omitting from insert or adding it)
subs_db_df['country'] = 'India'

# Insert into plans
plans_df.to_sql('plans', conn, if_exists='append', index=False)

# Insert into subscribers
subs_db_df.to_sql('subscribers', conn, if_exists='append', index=False)

# Insert into agents
agents_df.to_sql('agents', conn, if_exists='append', index=False)

# Insert into tickets
tickets_df.to_sql('tickets', conn, if_exists='append', index=False)

# Insert into monthly_usage
usage_df.to_sql('monthly_usage', conn, if_exists='append', index=False)

conn.commit()

# Count rows and output to db_counts.csv
tables = ['plans', 'subscribers', 'agents', 'tickets', 'monthly_usage']
counts = []
for t in tables:
    res = cursor.execute(f"SELECT COUNT(*) FROM {t}").fetchone()
    counts.append({'table': t, 'rows': res[0]})

conn.close()

df_counts = pd.DataFrame(counts)
os.makedirs('outputs', exist_ok=True)
df_counts.to_csv('outputs/db_counts.csv', index=False)
print(df_counts.to_string(index=False))



import sqlite3
import pandas as pd
import os

db_path = 'data/care.db'
conn = sqlite3.connect(db_path)
conn.execute("PRAGMA foreign_keys = ON;")
cursor = conn.cursor()

results = []

# Test helper to run a query, catch IntegrityError, record it, and rollback
def test_insert(test_name, sql, params=()):
    raised = False
    msg = ""
    try:
        conn.execute("BEGIN TRANSACTION;")
        cursor.execute(sql, params)
        conn.commit()
    except sqlite3.IntegrityError as e:
        raised = True
        msg = str(e)
        conn.rollback()
    except Exception as e:
        # Catch other errors if any, but focus is sqlite3.IntegrityError
        raised = True
        msg = str(e)
        conn.rollback()
    else:
        # If it succeeded without error, roll it back anyway to preserve the DB state
        conn.rollback()

    results.append({
        'test': test_name,
        'raised': str(raised).lower(),
        'message': msg
    })

# 1. fk_unknown_plan (subscriber with plan_id 'P99')
test_insert(
    'fk_unknown_plan',
    """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned, country)
    VALUES ('S9999', 'Test Name', '9999999999', 'Delhi', 'P99', 'month-to-month', 12, 500.0, 0, 1, '2026-01-01', NULL, 0, 0, 'India');"""
)

# 2. pk_duplicate (a second subscriber S0001)
test_insert(
    'pk_duplicate',
    """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned, country)
    VALUES ('S0001', 'Test Name', '9999999999', 'Delhi', 'P01', 'month-to-month', 12, 500.0, 0, 1, '2026-01-01', NULL, 0, 0, 'India');"""
)

# Fetch an existing phone to reuse for test 3
cursor.execute("SELECT phone FROM subscribers LIMIT 1;")
existing_phone = cursor.fetchone()[0]

# 3. unique_phone (a subscriber that reuses an existing phone)
test_insert(
    'unique_phone',
    """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned, country)
    VALUES ('S9999', 'Test Name', ?, 'Delhi', 'P01', 'month-to-month', 12, 500.0, 0, 1, '2026-01-01', NULL, 0, 0, 'India');""",
    (existing_phone,)
)

# 4. not_null_name (a subscriber with a NULL name)
test_insert(
    'not_null_name',
    """INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, support_calls_30d, autopay, signup_date, cancellation_reason, retention_offer_declined, churned, country)
    VALUES ('S9999', NULL, '9999999999', 'Delhi', 'P01', 'month-to-month', 12, 500.0, 0, 1, '2026-01-01', NULL, 0, 0, 'India');"""
)

# 5. fk_unknown_subscriber (a ticket for subscriber S9999)
test_insert(
    'fk_unknown_subscriber',
    """INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, resolution_hours, text)
    VALUES ('T9999', 'S9999', '2026-08-02T08:00:00', 'billing', 'call', 'Medium', 'Delhi', 'A01', 5.0, 'Test Ticket Text');"""
)

# 6. defaults (insert subscriber without country/support_calls_30d, verify they use defaults, then rollback)
try:
    conn.execute("BEGIN TRANSACTION;")
    # Omit support_calls_30d and country from the column list to trigger defaults
    cursor.execute("""
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, autopay, signup_date, cancellation_reason, retention_offer_declined, churned)
        VALUES ('S9999', 'Default Test', '9999999999', 'Delhi', 'P01', 'month-to-month', 12, 500.0, 1, '2026-01-01', NULL, 0, 0);
    """)

    # Read them back
    cursor.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9999';")
    row = cursor.fetchone()
    country_val = row[0]
    support_calls_val = row[1]

    results.append({
        'test': 'defaults',
        'raised': 'false',
        'message': f"country={country_val};support_calls_30d={support_calls_val}"
    })
    conn.rollback()
except Exception as e:
    conn.rollback()
    results.append({
        'test': 'defaults',
        'raised': 'true',
        'message': str(e)
    })

conn.close()

# Output to outputs/constraint_tests.csv
df_tests = pd.DataFrame(results)
os.makedirs('outputs', exist_ok=True)
df_tests.to_csv('outputs/constraint_tests.csv', index=False)
print(df_tests.to_string(index=False))
