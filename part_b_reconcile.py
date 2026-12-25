# SQLite rounds exact halves away from zero, while pandas uses ties-to-even; q08 can therefore differ by 0.01.
import re
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "data" / "care.db"
QUERIES_PATH = ROOT / "queries.sql"
OUTPUT_DIR = ROOT / "outputs"
NUMERIC_ATOL = 0.01 + 1e-9


def load_queries() -> dict[str, str]:
    text = QUERIES_PATH.read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def pandas_q02(plans: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    joined = plans[["plan_id"]].merge(subscribers, on="plan_id", how="inner")
    summary = joined.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churned=("churned", "sum"),
    )
    summary["churn_rate_pct"] = 100.0 * summary["churned"] / summary["subscribers"]
    return summary.drop(columns="churned")


def pandas_q03(plans: pd.DataFrame, subscribers: pd.DataFrame) -> pd.DataFrame:
    joined = plans[["plan_id", "plan_name"]].merge(
        subscribers[["subscriber_id", "plan_id"]], on="plan_id", how="left"
    )
    return (
        joined.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(subscribers=("subscriber_id", "count"))
    )


def pandas_q05(tickets: pd.DataFrame) -> pd.DataFrame:
    billing = set(
        tickets.loc[tickets["category"] == "billing", "subscriber_id"].dropna()
    )
    router = set(
        tickets.loc[tickets["category"] == "router", "subscriber_id"].dropna()
    )
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing) + len(router),
                "n_union": len(billing | router),
                "n_intersect": len(billing & router),
                "n_billing_only": len(billing - router),
            }
        ]
    )


def pandas_q07(subscribers: pd.DataFrame) -> pd.DataFrame:
    ranked = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    groups = ranked.groupby("city", sort=False)
    ranked["row_num"] = groups.cumcount() + 1
    ranked["rnk"] = groups["monthly_charges_inr"].rank(
        method="min", ascending=False
    ).astype("int64")
    ranked["dense_rnk"] = groups["monthly_charges_inr"].rank(
        method="dense", ascending=False
    ).astype("int64")
    ranked["city_avg_charges_inr"] = groups["monthly_charges_inr"].transform("mean")
    return (
        ranked.loc[ranked["row_num"] <= 3]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )


def pandas_q08(monthly_usage: pd.DataFrame) -> pd.DataFrame:
    usage = monthly_usage.sort_values(
        ["subscriber_id", "month"], kind="mergesort"
    ).reset_index(drop=True)
    groups = usage.groupby("subscriber_id", sort=False)
    usage["usage_sep_gb"] = groups["data_gb"].shift(1)
    usage["usage_3m_avg_gb"] = (
        usage.groupby("subscriber_id", sort=False)["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    usage["usage_change_pct"] = (
        (usage["data_gb"] - usage["usage_sep_gb"])
        * 100.0
        / usage["usage_sep_gb"].replace(0, np.nan)
    ).round(2)
    usage["usage_3m_avg_gb"] = usage["usage_3m_avg_gb"].round(2)
    october = usage.loc[usage["month"] == "2026-10"]
    return october[
        [
            "subscriber_id",
            "data_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ]
    ].rename(columns={"data_gb": "usage_oct_gb"}).reset_index(drop=True)


def frames_match(
    sql_frame: pd.DataFrame, other_frame: pd.DataFrame, sort_by: list[str]
) -> bool:
    if list(sql_frame.columns) != list(other_frame.columns):
        return False
    if len(sql_frame) != len(other_frame):
        return False
    if sort_by:
        sql_frame = sql_frame.sort_values(sort_by).reset_index(drop=True)
        other_frame = other_frame.sort_values(sort_by).reset_index(drop=True)
    else:
        sql_frame = sql_frame.reset_index(drop=True)
        other_frame = other_frame.reset_index(drop=True)

    for column in sql_frame.columns:
        sql_values = sql_frame[column]
        other_values = other_frame[column]
        numeric = pd.api.types.is_numeric_dtype(sql_values.dtype) and (
            pd.api.types.is_numeric_dtype(other_values.dtype)
        )
        for sql_value, other_value in zip(sql_values, other_values):
            sql_missing = pd.isna(sql_value)
            other_missing = pd.isna(other_value)
            if sql_missing or other_missing:
                if not (sql_missing and other_missing):
                    return False
            elif numeric:
                if not np.isclose(
                    sql_value, other_value, atol=NUMERIC_ATOL, rtol=0
                ):
                    return False
            elif sql_value != other_value:
                return False
    return True


def timed_call(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    queries = load_queries()
    query_ids = {
        "q02": "q02_plan_summary",
        "q03": "q03_plan_leftjoin",
        "q05": "q05_set_operations",
        "q07": "q07_top_per_city",
        "q08": "q08_usage_trend",
    }
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        sql_results = {
            query_id: pd.read_sql_query(queries[query_name], connection)
            for query_id, query_name in query_ids.items()
        }
        plans = pd.read_sql_query("SELECT * FROM plans", connection)
        subscribers = pd.read_sql_query("SELECT * FROM subscribers", connection)
        tickets = pd.read_sql_query("SELECT * FROM tickets", connection)
        monthly_usage = pd.read_sql_query("SELECT * FROM monthly_usage", connection)

        unpaged_q01 = re.sub(
            r"\s+LIMIT\s+\d+(?:\s+OFFSET\s+\d+)?\s*$",
            "",
            queries["q01_filter"],
            flags=re.IGNORECASE,
        )
        if unpaged_q01 == queries["q01_filter"]:
            raise ValueError("Could not remove LIMIT/OFFSET from q01_filter")
        q01_count = len(pd.read_sql_query(unpaged_q01, connection))
    finally:
        connection.close()

    pandas_results = {
        "q02": pandas_q02(plans, subscribers),
        "q03": pandas_q03(plans, subscribers),
        "q05": pandas_q05(tickets),
    }
    pandas_q07_result, pandas_q07_seconds = timed_call(
        lambda: pandas_q07(subscribers)
    )
    pandas_q08_result, pandas_q08_seconds = timed_call(
        lambda: pandas_q08(monthly_usage)
    )
    pandas_results.update({"q07": pandas_q07_result, "q08": pandas_q08_result})

    duckdb.register("subscribers", subscribers)
    duckdb.register("monthly_usage", monthly_usage)
    try:
        duckdb_q07_result, duckdb_q07_seconds = timed_call(
            lambda: duckdb.sql(queries["q07_top_per_city"]).df()
        )
        _, duckdb_q08_seconds = timed_call(
            lambda: duckdb.sql(queries["q08_usage_trend"]).df()
        )
    finally:
        duckdb.unregister("subscribers")
        duckdb.unregister("monthly_usage")

    sort_keys = {
        "q02": ["plan_id"],
        "q03": ["plan_id"],
        "q05": [],
        "q07": ["city", "row_num"],
        "q08": ["subscriber_id"],
    }
    reconciliation = []
    for query_id, result in pandas_results.items():
        sql_frame = sql_results[query_id]
        reconciliation.append(
            {
                "query": query_id,
                "engine": "pandas",
                "rows_sql": len(sql_frame),
                "rows_other": len(result),
                "match": frames_match(sql_frame, result, sort_keys[query_id]),
            }
        )
    sql_q07 = sql_results["q07"]
    reconciliation.append(
        {
            "query": "q07",
            "engine": "duckdb",
            "rows_sql": len(sql_q07),
            "rows_other": len(duckdb_q07_result),
            "match": frames_match(sql_q07, duckdb_q07_result, sort_keys["q07"]),
        }
    )
    pd.DataFrame(
        reconciliation, columns=["query", "engine", "rows_sql", "rows_other", "match"]
    ).to_csv(OUTPUT_DIR / "sql_pandas_reconciliation.csv", index=False)

    (OUTPUT_DIR / "q01_unpaged_rows.txt").write_text(
        f"{q01_count}\n", encoding="utf-8"
    )
    engine_comparison = [
        {"engine": "sqlite", "query": "q07", "seconds": 0.0},
        {"engine": "sqlite", "query": "q08", "seconds": 0.0},
        {"engine": "pandas", "query": "q07", "seconds": pandas_q07_seconds},
        {"engine": "pandas", "query": "q08", "seconds": pandas_q08_seconds},
        {"engine": "duckdb", "query": "q07", "seconds": duckdb_q07_seconds},
        {"engine": "duckdb", "query": "q08", "seconds": duckdb_q08_seconds},
    ]
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        for row in engine_comparison[:2]:
            _, row["seconds"] = timed_call(
                lambda query=row["query"]: connection.execute(
                    queries[query_ids[query]]
                ).fetchall()
            )
    finally:
        connection.close()
    pd.DataFrame(engine_comparison, columns=["engine", "query", "seconds"]).to_csv(
        OUTPUT_DIR / "engine_comparison.csv", index=False
    )

    print(f"q01 unpaged rows: {q01_count}")
    print(pd.DataFrame(reconciliation).to_string(index=False))
    print(pd.DataFrame(engine_comparison).to_string(index=False))
    if not all(row["match"] for row in reconciliation):
        raise SystemExit("One or more SQL reconciliation comparisons failed.")


if __name__ == "__main__":
    main()
