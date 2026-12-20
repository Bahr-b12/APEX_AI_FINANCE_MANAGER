"""APEX ML - automated credit-card default risk pipeline (UCI "Default of Credit Card Clients").

Each module is one pipeline stage and is plain Python, so the same functions run inside
Airflow tasks (dags/apex_credit_risk_dag.py) and from scripts/run_pipeline_local.py.
"""
