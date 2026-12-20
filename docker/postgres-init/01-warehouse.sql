-- Runs once, on the first start of the postgres container.
-- A separate database for the star-schema warehouse (used when SUPABASE_DB_URL is not set).
CREATE DATABASE warehouse OWNER airflow;
