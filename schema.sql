-- .bail on
-- .open "data\care.db"

-- Reset the tables created by the Python script.
DROP TABLE IF EXISTS monthly_usage;
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS agents;
DROP TABLE IF EXISTS subscribers;
DROP TABLE IF EXISTS plans;

CREATE TABLE plans (
    plan_id TEXT PRIMARY KEY,
    plan_name TEXT NOT NULL UNIQUE,
    line TEXT NOT NULL,
    monthly_price_inr INTEGER NOT NULL,
    data_cap_gb INTEGER NOT NULL
);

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

CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    city TEXT NOT NULL,
    hours_before REAL NOT NULL,
    hours_after REAL NOT NULL
);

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

CREATE TABLE monthly_usage (
    subscriber_id TEXT NOT NULL,
    month TEXT NOT NULL,
    data_gb REAL NOT NULL,
    PRIMARY KEY (subscriber_id, month),
    FOREIGN KEY (subscriber_id) REFERENCES subscribers (subscriber_id)
);

-- Import CSVs whose columns match their destination tables.
.mode csv
.import --skip 1 "data\plans.csv" plans
.import --skip 1 "data\agents.csv" agents
.import --skip 1 "data\clean\monthly_usage.csv" monthly_usage

-- Stage subscribers because the clean CSV includes extra bookkeeping columns.
CREATE TEMPORARY TABLE stg_subscribers (
    subscriber_id TEXT,
    name TEXT,
    phone TEXT,
    city TEXT,
    plan_id TEXT,
    contract TEXT,
    tenure_months TEXT,
    monthly_charges_inr TEXT,
    support_calls_30d TEXT,
    autopay TEXT,
    signup_date TEXT,
    cancellation_reason TEXT,
    retention_offer_declined TEXT,
    churned TEXT,
    tenure_months_imputed TEXT,
    monthly_charges_inr_imputed TEXT,
    support_calls_30d_imputed TEXT,
    billing_mismatch TEXT,
    signup_date_invalid TEXT
);
.import --skip 1 "data\clean\subscribers.csv" stg_subscribers

INSERT INTO subscribers (
    subscriber_id, name, phone, city, plan_id, contract, tenure_months,
    monthly_charges_inr, support_calls_30d, autopay, signup_date,
    cancellation_reason, retention_offer_declined, churned, country
)
SELECT
    subscriber_id, name, phone, city, plan_id, contract, tenure_months,
    monthly_charges_inr, support_calls_30d,
    CASE autopay WHEN 'Yes' THEN 1 WHEN 'No' THEN 0 END,
    NULLIF(signup_date, ''),
    NULLIF(cancellation_reason, ''),
    retention_offer_declined, churned, 'India'
FROM stg_subscribers;

-- Stage tickets so blank resolution_hours values become SQL NULL.
CREATE TEMP TABLE stg_tickets (
    ticket_id TEXT,
    subscriber_id TEXT,
    created_at TEXT,
    category TEXT,
    channel TEXT,
    priority TEXT,
    city TEXT,
    agent_id TEXT,
    resolution_hours TEXT,
    text TEXT
);
.import --skip 1 "data\clean\tickets.csv" stg_tickets

INSERT INTO tickets (
    ticket_id, subscriber_id, created_at, category, channel, priority,
    city, agent_id, resolution_hours, text
)
SELECT
    ticket_id, subscriber_id, created_at, category, channel, priority,
    city, agent_id, NULLIF(resolution_hours, ''), text
FROM stg_tickets;

DROP TABLE stg_subscribers;
DROP TABLE stg_tickets;

-- Export counts to outputs\db_counts.csv.
.headers on
.mode csv
.once "outputs\db_counts.csv"
SELECT 'plans' AS "table", COUNT(*) AS rows FROM plans
UNION ALL SELECT 'subscribers', COUNT(*) FROM subscribers
UNION ALL SELECT 'agents', COUNT(*) FROM agents
UNION ALL SELECT 'tickets', COUNT(*) FROM tickets
UNION ALL SELECT 'monthly_usage', COUNT(*) FROM monthly_usage;

-- Show the same counts in the SQLite CLI.
SELECT 'plans' AS "table", COUNT(*) AS rows FROM plans
UNION ALL SELECT 'subscribers', COUNT(*) FROM subscribers
UNION ALL SELECT 'agents', COUNT(*) FROM agents
UNION ALL SELECT 'tickets', COUNT(*) FROM tickets
UNION ALL SELECT 'monthly_usage', COUNT(*) FROM monthly_usage;