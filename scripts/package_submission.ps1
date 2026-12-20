# Build the submission zip: code, DAGs, docker setup, notebook, report, screenshots and the run's figures/reports.
# Excludes environments, caches, logs, intermediate CSVs and large model binaries.
#   powershell -ExecutionPolicy Bypass -File scripts\package_submission.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $env:TEMP "apex-ml-submission"
$zip = Join-Path $root "APEX-ML_submission.zip"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null

$include = @("README.md", "docker-compose.yml", "Dockerfile", ".env.example", ".dockerignore", ".gitignore",
             "requirements.txt", "requirements-dev.txt", "dags", "api", "notebooks", "sql", "scripts", "tests",
             "docker", "docs", "config", "plugins", "data\raw\credit_default_snapshot.csv",
             "artifacts\plots", "artifacts\reports", "artifacts\dashboard.json", "frontend")
foreach ($item in $include) {
    $src = Join-Path $root $item
    if (-not (Test-Path $src)) { continue }
    $dst = Join-Path $stage $item
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if ((Get-Item $src).PSIsContainer) {
        robocopy $src $dst /E /XD node_modules dist __pycache__ .ipynb_checkpoints /XF *.pyc /NFL /NDL /NJH /NJS | Out-Null
    } else {
        Copy-Item $src $dst
    }
}
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zip
Remove-Item $stage -Recurse -Force
"Wrote $zip ({0:N1} MB)" -f ((Get-Item $zip).Length / 1MB)
