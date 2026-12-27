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

**Part A**: Ingest, Validate and Clean
How to run:
1) Run the generate_data.py, this file generates a simulated data structure.
2) 
