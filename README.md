Hi
This is Aliasgar Pardawala submitting my capstone project "Airtel care and retension desk"
MASAI ID (iitreict_dsai_2605718)

Check the Requirements.txt file for the required extensions. 
Library Documentation for exact function , argument or attribute names (pandas, Numpy, Scipy, scikit-learn, imbalanced-learn, DuckDB, matplotlib, seaborn, Streamlit, pytest)
Financial attributes: Money is mentioned in INR

Environment and Setup:
- **Operating system:** Windows 10/11; the project paths and commands below use Windows paths.
- **Python:** CPython 3.15.3 (64-bit). The supported environment is a virtual environment named `.env`.
- **Package installation:** run `-m pip install -r requirements.txt`.
- **SQLite CLI:** optional for the SQL pipeline; the Python scripts use the standard-library `sqlite3` module.
- **No network or API key:** the mock LLM, RAG, extraction, guards, and Streamlit app all work offline.
-**Core direct dependencies:** `numpy==2.5.5`, `pandas==3.1.2`, `duckdb==2.0.1`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `imbalanced-learn==0.14.2`, `matplotlib==3.11.2`, `pytest==9.2.0`, `streamlit==1.69.0`, and `requests==2.34.2`.
  **Files provided:** generate_data.py , mock_api.py , mock_llm.py , run_queries.py

**Part A**: Ingest, Validate and Clean
How to run:
1) Run the generate_data.py, this file generates a simulated data structure.
2) Run part_a_ingest.py
3) Run schema_check.py
4) Run part_a_clean.py

**A1**: 
missing_tenure_months (90 rows) / tenure_out_of_range (6 rows): Tenure is one of the strongest predictors of churn. If tenure is missing or has impossible values, a model cannot learn this relationship.

missing_monthly_charges_inr (60 rows) / monthly_charges_not_positive (8 rows): Price sensitivity is heavily tied to churn decisions. Missing or negative/zero charges distort the financial signals, leading a model to reach incorrect mathematical conclusions.

key_duplicate_rows_after_exact (20 rows): These represent stale duplicate records for the same subscriber_id. If left in the dataset, this introduces duplicate or contradictory label for the same customer and the confuses the model on subscriber attributes.
**A2**
We used Plan Median (plan_median) for imputing monthly_charges_inr.
Choosing Global Mean instead of Plan Median would have cost an extra 144.13 INR in mean absolute error per subscriber.
Choosing Global Median instead of Plan Median would have cost an extra 136.90 INR in mean absolute error per subscriber.
If you cannot associate a subscriber with their specific plan then the rejected global strategies would be better.

**Part B**: Relational Layer and SQL answers
How to run:
1) Run schema.sql
2) Run build_db.py
3) Run queries.sql
4) Run part_b_reconcile.py
   
**B1**
q07 and q08 on 100 million rows both are analytical queries involving ranking or window calculations, DuckDB would be the appropriate engine 
because DuckDB can run them in SQL without loading the entire dataset into pandas memory.
For q05 UNION=1261 while UNION ALL=1501
UNION ALL counts subscribers per category
UNION counts an individual subscriber irrelevant of category.
use UNION ALL if you want to know total number of time each category is subscribed.
use UNION if you want to total number to subscribers
**B2**
fk_unknown_plan — Prevented assigning a subscriber to a nonexistent plan
pk_duplicate — Prevented a second subscriber row with the same ID
unique_phone — Prevented two subscribers sharing one phone number
not_null_name — Prevented a subscriber record with no name
fk_unknown_subscriber — Prevented a ticket for a nonexistent subscriber

**Part C**: Statistical Evidence
How to run:
1) Run part_c_stats.py
2) Run charts.py
3) Run test_charts.py

**C1**
Tl - Ho: mean resolution time = 24 hours. Hi: it differs from 24 hours - One-sample t-test compares the ticket mean with a fixed benchmark.
     Reject Ho: the observed mean is 26.07 hours, significantly above the 24-hour promise (p 0031).
T2 - Ho: weekday and weekend mean resolution times are equal. Hi: they differ. - Two indepndent ticket groups, not paired observations; the requested calculation uses the
     specified standard error and df. - Fail to reject Ho: this sample dæs not provide clear evidence that weekday and weekend resolution times differ (p = 0.180).
T3 - Ho: agents' mean before -minus-after hours = O. Hi: it differs from 0. - Paired t-test compares before and after for the same 30 agents, accounting for each agent's own
     baseline. - Reject Ho: average hours fell by about 247 per agent from 27.76 before to 25.30 after; the test shows a change, not proof of its cause (p < 0001).
T4 - Ho: all four metro-city mean resolution times are equal. Hi: at least one differs. - One-way ANOVA tests four group means together rather than making multiple pairwise tests - 
     Reject Ho: average resolution time is not the same across all four cities; Hyderabad is highest at 30.12 hours and Bengaluru lowest at 23.55 (p < 0.001).
T5 - Ho: channel mix is independent of metro city. Hi: channel mix depends on city. - Chi-square tests association in a city-by-channel count table; this is categorical data, not a              comparison of means. - Reject Ho: channel mix varies by metro city (xz = 42.39, df=6, p < O.0001); this shows association, not cause.
**C2**
Measured Type I error when the true mean is 24 hours: 6.85% with 40 tickets per study and 5.55% with 160.
 Both are near the nominal 5%; the difference can reflect simulation variability across 2,000 studies.
Measured power when the true mean is 28 hours: 26.0% with 40 tickets and 89.15% with 160.
Increasing a study from 40 to 160 tickets costs 120 additional ticket reviews per study. 
Across 2,000 simulated studies, that is 240,000 extra draws; sampling is with replacement, so these are not necessarily unique tickets.
**C3**
Metro-city bar chart — Audience: care operations leads allocating city support capacity. 
Message: Hyderabad has the highest metro mean resolution time at 30.1 hours. 
Bars suit comparing a numeric measure across named cities, and the zero baseline helps keep differences in scale.
Resolution histogram — Audience: care managers monitoring the overall service promise.
 Message: across 3,492 closed tickets, the median resolution time is 21.9 hours, 
while the distribution has a long right tail (skew 2.06). A histogram shows the spread and tail that a single average would hide.
Feature correlation heatmap — Audience: retention and analytics teams exploring subscriber patterns.
 Message: the strongest correlation is |r| = 0.82 between retention_offer_declined and churned;
 this is an association, not evidence of causation. A heatmap makes many pairwise correlations and their strengths quick to scan.
**C4**
I’d use the 1.5×IQR upper fence for a first-pass slow-ticket review: it flags 160 tickets above 59.9 hours (outliers.csv; Q3 = 32.9 and IQR = 18).
The stricter 3×IQR rule sends only 34, missing 126 tickets that the 1.5× rule would flag; the looser 1× rule sends 254, adding 94 reviews versus the 1.5× rule.


**Part D**: Churn Model Leakage and Threshold
How to run:
1) Run part_d_model.py
   every Random choice is 42

**Part E**: Care Assistant
1) Run contract.py
2) Run rag.py
3) Run guards.py
4) Run app.py
5) Run part_e_queue.py


