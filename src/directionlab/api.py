"""FastAPI backend for DirectionLab flow-based threat detection."""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from directionlab.dataset_support import inspect_csv
from directionlab.predict_nfv3 import load_checkpoint, run_prediction
from directionlab.sequences import check_no_duplicate_normalized_headers


app = FastAPI(
    title="DirectionLab Cyber Threat Detection API",
    version="1.2.0",
)


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "DIRECTIONLAB_NFV3_CHECKPOINT",
        str(PROJECT_ROOT / "reports" / "nfv3_27f" / "fold_01" / "model.pt"),
    )
)

UGR16_MODEL = Path(
    os.environ.get(
        "DIRECTIONLAB_UGR16_MODEL",
        str(PROJECT_ROOT / "reports" / "ugr16_anomaly" / "model.joblib"),
    )
)

FRONTEND_FILE = Path(__file__).resolve().parent / "static" / "index.html"

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_STORED_RESULTS = 50
RESULT_TTL_SECONDS = 3600

_TEMP_DIR = TemporaryDirectory(prefix="directionlab_api_")
RESULTS_DIR = Path(_TEMP_DIR.name)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_results_dir() -> None:
    """Enforce bounded retention on temporary prediction artifacts."""
    now = time.time()
    prediction_files = sorted(
        RESULTS_DIR.glob("*_predictions.csv"),
        key=lambda p: p.stat().st_mtime,
    )
    retained: list[Path] = []
    for path in prediction_files:
        try:
            age = now - path.stat().st_mtime
            if age > RESULT_TTL_SECONDS:
                path.unlink(missing_ok=True)
            else:
                retained.append(path)
        except OSError:
            continue

    while len(retained) > MAX_STORED_RESULTS:
        oldest = retained.pop(0)
        oldest.unlink(missing_ok=True)


def check_nfv3_checkpoint_status(checkpoint_path: Path | None = None) -> tuple[bool, bool, str | None]:
    """Validate checkpoint presence and 27-feature contract compatibility."""
    ckpt_path = checkpoint_path or DEFAULT_CHECKPOINT
    if not ckpt_path.is_file():
        return False, False, f"Checkpoint file not found: {ckpt_path}"
    try:
        load_checkpoint(ckpt_path, torch.device("cpu"))
        return True, True, None
    except Exception as exc:
        return True, False, str(exc)


# --------------------------------------------------
# Frontend
# --------------------------------------------------

@app.get("/app", response_class=HTMLResponse)
def frontend():
    if not FRONTEND_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend file not found.",
        )
    return FRONTEND_FILE.read_text(encoding="utf-8")


# --------------------------------------------------
# General API routes
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "DirectionLab Cyber Threat Detection API",
        "status": "running",
        "version": app.version,
        "docs": "/docs",
        "dashboard": "/app",
    }


@app.get("/health")
def health():
    ckpt_exists, ckpt_compatible, ckpt_error = check_nfv3_checkpoint_status()
    contract_version = None
    feature_count = None
    if ckpt_compatible:
        try:
            loaded = load_checkpoint(DEFAULT_CHECKPOINT, torch.device("cpu"))
            contract_version = str(loaded["config"]["feature_contract_version"])
            feature_count = len(loaded["feature_columns"])
        except Exception as exc:
            ckpt_compatible = False
            ckpt_error = str(exc)

    payload = {
        "status": "ok" if ckpt_compatible else "degraded",
        "available": ckpt_compatible,
        "checkpoint_exists": ckpt_exists,
        "checkpoint_compatible": ckpt_compatible,
        "checkpoint_error": ckpt_error,
        "feature_contract_version": contract_version,
        "feature_count": feature_count,
        "ugr16_model_exists": UGR16_MODEL.is_file(),
        "frontend_exists": FRONTEND_FILE.is_file(),
    }
    if not ckpt_compatible:
        return JSONResponse(status_code=503, content=payload)
    return payload


# --------------------------------------------------
# Upload validation
# --------------------------------------------------

async def save_uploaded_csv(file: UploadFile, input_path: Path) -> int:
    """Save an uploaded CSV while enforcing the upload-size limit."""
    total_bytes = 0

    with input_path.open("wb") as destination:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="CSV exceeds the 100 MB upload limit.",
                )
            destination.write(chunk)

    if total_bytes == 0:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV is empty.",
        )

    return total_bytes


def inspect_uploaded_dataset(input_path: Path) -> dict:
    """Detect the uploaded dataset using its CSV column names."""
    try:
        inspection = inspect_csv(str(input_path))
    except (UnicodeDecodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Malformed CSV upload.",
                "reason": str(exc),
            },
        ) from exc
    except ValueError as exc:
        msg = str(exc)
        status = 422 if "Ambiguous duplicate column headers" in msg else 400
        raise HTTPException(
            status_code=status,
            detail={
                "message": "Invalid CSV header or schema." if status == 422 else "Could not inspect the uploaded CSV.",
                "reason": msg,
            },
        ) from exc

    if not isinstance(inspection, dict):
        raise HTTPException(
            status_code=500,
            detail="Dataset inspection returned an unexpected result.",
        )

    return inspection


def run_ugr16_anomaly_prediction(
    input_path: Path,
    output_path: Path,
) -> dict:
    """Score UGR16 rows using the saved unsupervised detector after full schema checks."""
    if not UGR16_MODEL.is_file():
        raise HTTPException(
            status_code=503,
            detail={
                "message": "UGR16 anomaly model is unavailable.",
                "expected_model": str(UGR16_MODEL),
            },
        )

    try:
        saved = joblib.load(UGR16_MODEL)
        model = saved["model"]
        features = list(saved["features"])
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "UGR16 anomaly model failed to load.",
                "reason": str(exc),
            },
        ) from exc

    try:
        df = pd.read_csv(input_path, low_memory=False)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Malformed UGR16 CSV file.",
                "reason": str(exc),
            },
        ) from exc

    try:
        check_no_duplicate_normalized_headers(df.columns)
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid UGR16 CSV headers.",
                "reason": str(exc),
            },
        ) from exc

    if "Row" not in df.columns:
        raise HTTPException(
            status_code=422,
            detail="UGR16 CSV must contain the Row timestamp column.",
        )

    missing = [name for name in features if name not in df.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "UGR16 CSV does not match the complete expected 134-feature schema.",
                "missing_features": missing,
                "required_feature_count": len(features),
            },
        )

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail="UGR16 CSV contains no data rows.",
        )

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
    X = np.log1p(X.clip(lower=0))

    scores = -model.decision_function(X)
    flags = model.predict(X) == -1

    results = pd.DataFrame({
        "timestamp": df["Row"].astype(str),
        "anomaly_score": scores,
        "is_anomaly": flags,
    })
    results.to_csv(output_path, index=False)

    return {
        "task": "unsupervised_anomaly_detection",
        "rows_scored": int(len(results)),
        "features_used": len(features),
        "anomalies_flagged": int(flags.sum()),
        "anomaly_rate": float(flags.mean()),
        "note": (
            "Anomaly flags indicate unusual patterns, "
            "not confirmed cyberattacks."
        ),
    }


# --------------------------------------------------
# Prediction route
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Detect CSV schema and run NFv3 or UGR16 prediction off the event loop."""
    if not file.filename or Path(file.filename).suffix.lower() != ".csv":
        raise HTTPException(
            status_code=400,
            detail="Please upload a .csv file.",
        )

    cleanup_results_dir()

    result_id = uuid4().hex
    input_path = RESULTS_DIR / f"{result_id}_input.csv"
    output_path = RESULTS_DIR / f"{result_id}_predictions.csv"

    try:
        await save_uploaded_csv(file, input_path)

        dataset_info = await run_in_threadpool(inspect_uploaded_dataset, input_path)
        detected_dataset = dataset_info.get("detected_dataset", "Unknown dataset")
        is_compatible = dataset_info.get("compatible_with_current_nfv3_schema", False)
        detection_basis = dataset_info.get("detection_basis", "")

        is_ugr16 = (
            "UGR16" in str(detected_dataset).upper()
            or "UGR16" in str(detection_basis).upper()
        )

        if is_ugr16:
            summary = await run_in_threadpool(
                run_ugr16_anomaly_prediction,
                input_path,
                output_path,
            )
            return {
                "status": "complete",
                "result_id": result_id,
                "dataset": {
                    "detected_dataset": detected_dataset,
                    "detection_basis": detection_basis,
                    "task": "unsupervised anomaly detection",
                    "compatible_with_current_nfv3_schema": False,
                },
                "summary": summary,
                "download_url": f"/results/{result_id}",
            }

        if not is_compatible:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        "This CSV cannot be processed by the current "
                        "NF-UNSW-NB15-v3 model."
                    ),
                    "detected_dataset": detected_dataset,
                    "detection_basis": detection_basis,
                    "compatible_with_current_nfv3_schema": False,
                    "nfv3_feature_matches": dataset_info.get("nfv3_feature_matches"),
                    "nfv3_required_feature_count": dataset_info.get("nfv3_required_feature_count"),
                    "missing_nfv3_features": dataset_info.get("missing_nfv3_features", []),
                    "next_step": (
                        "Upload a CSV containing the required 27 NF-UNSW-NB15-v3 "
                        "model features, or use a model trained for this dataset."
                    ),
                },
            )

        ckpt_exists, ckpt_compatible, ckpt_error = await run_in_threadpool(check_nfv3_checkpoint_status)
        if not ckpt_exists or not ckpt_compatible:
            raise HTTPException(
                status_code=503,
                detail={
                    "message": "NFv3 model checkpoint is unavailable or incompatible.",
                    "checkpoint": str(DEFAULT_CHECKPOINT),
                    "reason": ckpt_error,
                },
            )

        try:
            summary = await run_in_threadpool(
                run_prediction,
                str(input_path),
                str(DEFAULT_CHECKPOINT),
                str(output_path),
            )
        except (UnicodeDecodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise HTTPException(
                status_code=400,
                detail={"message": "Malformed CSV input.", "reason": str(exc)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": "Invalid NFv3 input CSV.", "reason": str(exc)},
            ) from exc

        return {
            "status": "complete",
            "result_id": result_id,
            "dataset": {
                "detected_dataset": detected_dataset,
                "detection_basis": detection_basis,
                "feature_contract_version": dataset_info.get("feature_contract_version"),
                "compatible_with_current_nfv3_schema": True,
                "nfv3_feature_matches": dataset_info.get("nfv3_feature_matches"),
                "nfv3_required_feature_count": dataset_info.get("nfv3_required_feature_count"),
            },
            "summary": summary,
            "download_url": f"/results/{result_id}",
        }

    except HTTPException:
        output_path.unlink(missing_ok=True)
        raise

    except Exception as exc:
        output_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Prediction failed.",
                "reason": str(exc),
            },
        ) from exc

    finally:
        await file.close()
        input_path.unlink(missing_ok=True)


# --------------------------------------------------
# Download prediction results
# --------------------------------------------------

@app.get("/results/{result_id}")
def download_results(result_id: str):
    if len(result_id) != 32 or any(char not in "0123456789abcdef" for char in result_id):
        raise HTTPException(status_code=404, detail="Result not found.")

    output_path = RESULTS_DIR / f"{result_id}_predictions.csv"
    if not output_path.is_file():
        raise HTTPException(status_code=404, detail="Result not found.")

    return FileResponse(
        path=output_path,
        media_type="text/csv",
        filename="directionlab_predictions.csv",
    )
