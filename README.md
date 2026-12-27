Hi
This is Aliasgar Pardawala submitting my capstone project "Airtel care and retension desk"
MASAI ID (iitreict_dsai_2605718)

Check the Requirements.txt file for the required extensions. 
Library Documentation for exact function , argument or attribute names (pandas, Numpy, Scipy, scikit-learn, imbalanced-learn, DuckDB, matplotlib, seaborn, Streamlit, pytest)
Financial attributes: Money is mentioned in INR

Environment and Setup:
- **Operating system:** Windows 10/11; the project paths and commands below use Windows paths.
- **Python:** CPython 3.15.3 (64-bit). The supported environment is a virtual environment named `.env`.
- **Package installation:** run `.env\Scripts\python.exe -m pip install -r requirements.txt`.
- **Required project data:** `data/` must contain `care.db`, `clean/tickets.csv`, `kb_articles.csv`, `kb_questions.csv`, `guard_tests.csv`, and `subscriber_features.csv` under `outputs/`.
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

**Part B**: Relational Layer and SQL answers
How to run:
1) Run schema.sql
2) Run build_db.py
3) Run queries.sql
4) Run part_b_reconcile.py

**Part C**: Statistical Evidence
How to run:
1) Run part_c_stats.py
2) Run charts.py
3) Run test_charts.py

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


