# Execution evidence (Part D, 1 mark)

Save these screenshots in this folder with the file names below; `scripts/package_submission.ps1` includes everything here in the zip.

| # | File | What to capture | How |
|---|---|---|---|
| 1 | `01_docker_containers.png` | All containers **running / healthy**: postgres, airflow-webserver, airflow-scheduler, api, dashboard (airflow-init shows *Exited (0)*) | `docker compose ps -a` in a terminal, or Docker Desktop → Containers |
| 2 | `02_airflow_dags_list.png` | `apex_credit_risk_pipeline` in the DAG list, unpaused, with a successful run | http://localhost:8080 (airflow / airflow) |
| 3 | `03_airflow_graph_success.png` | **Graph view with every task green**, including the 4 mapped `train_model` instances | DAG → *Graph* tab → select the successful run |
| 4 | `04_airflow_grid_view.png` | Grid view showing the successful run(s) and task durations | DAG → *Grid* tab |
| 5 | `05_task_log_train_model.png` | A `train_model` log showing the search, e.g. `xgboost best CV ROC-AUC 0.789` | Click a `train_model` square → *Logs* (pick map index 2 = xgboost) |
| 6 | `06_task_log_evaluate.png` | `evaluate` log line: `Test ROC-AUC … PR-AUC … F1 …` | Click `evaluate` → *Logs* |
| 7 | `07_task_log_warehouse.png` | `load_ml_results` log with the star-schema row counts | Click `load_ml_results` → *Logs* |
| 8 | `08_xcom_select_best.png` | XCom of `select_best` (artifact passing: winner, threshold, model path) | Click `select_best` → *XCom* |
| 9 | `09_dashboard_pipeline.png` | Dashboard *Pipeline Control* with the live DAG all green | http://localhost:3000 |
| 10 | `10_dashboard_models_shap.png` | Model comparison + SHAP sections | http://localhost:3000/#models |
| 11 | `11_supabase_tables.png` | Supabase Table Editor showing schema `apex_dw` tables (if SUPABASE_DB_URL is set) | Supabase dashboard |

Useful commands while capturing:

```powershell
docker compose ps -a
docker compose logs airflow-scheduler --tail 50
docker compose exec airflow-scheduler airflow dags list
docker compose exec airflow-scheduler airflow tasks states-for-dag-run apex_credit_risk_pipeline <run_id>
```
