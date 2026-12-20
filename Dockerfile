# Airflow image with the ML stack baked in. The same image also serves the FastAPI
# model API, so the model is trained and served with identical library versions.
FROM apache/airflow:2.10.5-python3.12

USER root
# libgomp1: OpenMP runtime needed by LightGBM and XGBoost.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
USER airflow

# Install together with the pinned Airflow version so pip can never up/downgrade Airflow itself.
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /requirements.txt
