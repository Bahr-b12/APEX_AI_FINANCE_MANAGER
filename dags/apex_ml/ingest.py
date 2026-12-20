"""Stage 1 - ingest the UCI "Default of Credit Card Clients" dataset (30,000 clients)."""
from __future__ import annotations

import io
import urllib.request
import zipfile

import pandas as pd

from . import config
from .utils import jsonable, log, save_json, sha256, utc_now


def _download(url: str, timeout: int = 60) -> pd.DataFrame:
    request = urllib.request.Request(url, headers={"User-Agent": "apex-ml-pipeline/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    archive = zipfile.ZipFile(io.BytesIO(payload))
    name = next(n for n in archive.namelist() if n.lower().endswith((".xls", ".xlsx", ".csv")))
    raw = archive.read(name)
    if name.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(raw))
    # The UCI sheet has a two-row header: X1..X23 labels first, real names second.
    return pd.read_excel(io.BytesIO(raw), header=1)


def standardise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns=config.RENAME)
    missing = [c for c in config.RENAME.values() if c not in frame.columns]
    if missing:
        raise RuntimeError(f"Unexpected schema, missing {missing}")
    return frame[list(config.RENAME.values())]


def ingest() -> dict:
    """Fetch the dataset (UCI archive -> committed snapshot) and return a JSON manifest for XCom."""
    config.ensure_dirs()
    source, errors, frame = "local_snapshot", {}, None
    if not config.OFFLINE:
        for name, url in config.DATA_SOURCES:
            try:
                log.info("Downloading %s from %s", name, url)
                frame = standardise(_download(url))
                source = name
                break
            except Exception as exc:  # network errors, maintenance pages, schema drift
                errors[name] = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("Source %s failed: %s", name, errors[name])
    if frame is None:
        if not config.SNAPSHOT_FILE.exists():
            raise FileNotFoundError(f"No source reachable and no snapshot at {config.SNAPSHOT_FILE}")
        log.info("Using committed snapshot %s", config.SNAPSHOT_FILE)
        frame = standardise(pd.read_csv(config.SNAPSHOT_FILE))

    frame.to_csv(config.RAW_FILE, index=False)
    manifest = {
        "path": str(config.RAW_FILE),
        "source": source,
        "source_errors": errors,
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "default_rate": float(frame[config.TARGET].mean()),
        "sha256": sha256(config.RAW_FILE),
        "fetched_at": utc_now(),
    }
    save_json(manifest, config.REPORT_DIR / "ingest_manifest.json")
    log.info("Ingested %s rows x %s columns from %s (default rate %.1f%%)",
             manifest["rows"], manifest["columns"], source, 100 * manifest["default_rate"])
    return jsonable(manifest)
