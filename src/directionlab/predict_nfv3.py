"""Run a trained DirectionLab NFV3 detector on a CSV."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from directionlab.models import DirectionalThreatModel
from directionlab.nfv3_preprocessing import (
    FeaturePreprocessor,
    compute_binary_evaluation_metrics,
    read_csv_with_raw_categoricals,
)
from directionlab.sequences import (
    NFV3_FEATURE_CONTRACT_VERSION,
    NFV3_MODEL_FEATURES,
    HostCausalSequenceDataset,
    assert_no_timestamp_leakage,
    check_no_duplicate_normalized_headers,
    get_contract_required_features,
    is_experimental_categorical_contract,
    order_streams_chronologically,
    resolve_canonical_columns,
)


def _compute_optional_ground_truth_metrics(
    raw_frame: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> dict | None:
    """Compute binary evaluation metrics when ground-truth labels exist in raw_frame."""
    norm_to_raw = check_no_duplicate_normalized_headers(raw_frame.columns)

    gt_col: str | None = None
    y_true: np.ndarray | None = None

    if "label_binary" in norm_to_raw:
        gt_col = norm_to_raw["label_binary"]
        numeric = pd.to_numeric(raw_frame[gt_col], errors="coerce")
        valid_mask = numeric.notna() & numeric.isin([0, 1])
        if valid_mask.sum() == len(raw_frame) and len(raw_frame) > 0:
            y_true = numeric.to_numpy(dtype=np.int64)
    elif "label" in norm_to_raw:
        gt_col = norm_to_raw["label"]
        series = raw_frame[gt_col]
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() == len(raw_frame) and numeric.isin([0, 1]).all() and len(raw_frame) > 0:
            y_true = numeric.to_numpy(dtype=np.int64)
        else:
            text = series.astype(str).str.strip()
            non_empty = series.notna() & (text != "")
            if non_empty.sum() == len(raw_frame) and len(raw_frame) > 0:
                lower = text.str.lower()
                if lower.isin({"benign", "normal", "0"}).any() or lower.isin({"attack", "malicious", "1"}).any():
                    y_true = (~lower.isin({"benign", "normal", "0"})).astype(np.int64).to_numpy()

    if gt_col is None or y_true is None:
        return None

    metrics = compute_binary_evaluation_metrics(y_true, scores, threshold)
    auroc = metrics["auroc"]
    ap = metrics["average_precision"]
    return {
        "ground_truth_column": str(gt_col),
        "rows_evaluated": int(metrics["rows"]),
        "actual_attack": int(metrics["actual_attack"]),
        "actual_benign": int(metrics["actual_benign"]),
        "tp": int(metrics["tp"]),
        "fp": int(metrics["fp"]),
        "tn": int(metrics["tn"]),
        "fn": int(metrics["fn"]),
        "accuracy": float((int(metrics["tp"]) + int(metrics["tn"])) / len(y_true)),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "mcc": float(metrics["mcc"]),
        "false_positive_rate": metrics["false_positive_rate"],
        "specificity": metrics["specificity"],
        "auroc": float(auroc) if isinstance(auroc, (int, float)) and math.isfinite(float(auroc)) else None,
        "average_precision": float(ap) if isinstance(ap, (int, float)) and math.isfinite(float(ap)) else None,
    }


def load_checkpoint(
    path: Path,
    device: torch.device,
) -> dict:
    """Load and validate a saved checkpoint against 2.0.0-nfv3-27f or 3.x contract."""
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    required = {
        "model",
        "config",
        "feature_columns",
        "scaler_mean",
        "scaler_scale",
        "results",
    }
    missing = required - set(checkpoint.keys())
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")

    feature_columns = list(checkpoint["feature_columns"])
    try:
        assert_no_timestamp_leakage(feature_columns)
    except ValueError as exc:
        raise ValueError(
            f"Legacy or timestamp-leaking checkpoint rejected ({len(feature_columns)} features): "
            f"{exc}. Train a new 27-feature checkpoint via `python -m directionlab.train_nfv3`."
        ) from exc

    config = checkpoint["config"]
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dictionary.")

    required_config_keys = {
        "input_dim",
        "hidden_dim",
        "classes",
        "dropout",
        "dilations",
        "history",
        "feature_contract_version",
    }
    missing_cfg = required_config_keys - set(config.keys())
    if missing_cfg:
        raise ValueError(f"Checkpoint config is missing architecture fields: {sorted(missing_cfg)}")

    input_dim = int(config["input_dim"])
    hidden_dim = int(config["hidden_dim"])
    classes = int(config["classes"])
    dropout = float(config["dropout"])
    dilations = tuple(int(d) for d in config["dilations"])
    history = int(config["history"])
    contract_version = str(config["feature_contract_version"])

    if hidden_dim < 1 or classes < 2 or history < 1:
        raise ValueError("Checkpoint config has invalid hidden_dim, classes, or history.")
    if not (0.0 <= dropout < 1.0):
        raise ValueError(f"Checkpoint dropout must be in [0, 1), got {dropout}.")
    if not dilations or any(d < 1 for d in dilations):
        raise ValueError(f"Checkpoint dilations must be positive integers, got {dilations}.")

    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float64)
    scaler_scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float64)

    if contract_version == NFV3_FEATURE_CONTRACT_VERSION:
        if len(feature_columns) != len(NFV3_MODEL_FEATURES) or feature_columns != list(NFV3_MODEL_FEATURES):
            raise ValueError(
                f"Checkpoint feature contract mismatch: expected {len(NFV3_MODEL_FEATURES)} canonical "
                f"NFV3_MODEL_FEATURES in exact order, got {len(feature_columns)} features."
            )
        if input_dim != len(feature_columns):
            raise ValueError(
                f"Checkpoint config input_dim ({input_dim}) does not match feature count ({len(feature_columns)})."
            )
        if scaler_mean.shape != (len(feature_columns),) or not np.all(np.isfinite(scaler_mean)):
            raise ValueError("Saved scaler_mean dimensions or values do not match checkpoint features.")
        if scaler_scale.shape != (len(feature_columns),) or not np.all(np.isfinite(scaler_scale)):
            raise ValueError("Saved scaler_scale dimensions or values do not match checkpoint features.")
    elif is_experimental_categorical_contract(contract_version):
        expected_raw = get_contract_required_features(contract_version)
        if feature_columns != expected_raw:
            raise ValueError(
                f"Checkpoint feature_columns do not match {contract_version!r} contract."
            )
        if "preprocessing" not in checkpoint:
            raise ValueError(
                f"Checkpoint for {contract_version!r} is missing required preprocessing metadata."
            )
        preprocessor = FeaturePreprocessor.from_dict(checkpoint["preprocessing"])
        if preprocessor.contract_version != contract_version:
            raise ValueError("Checkpoint preprocessing feature_contract_version mismatch.")
        if preprocessor.raw_feature_columns != feature_columns:
            raise ValueError("Checkpoint preprocessing raw_feature_columns mismatch.")
        if preprocessor.encoded_dim != input_dim:
            raise ValueError(
                f"Checkpoint config input_dim ({input_dim}) != preprocessing encoded_dim ({preprocessor.encoded_dim})."
            )
        expected_cont = len(preprocessor.continuous_features)
        if scaler_mean.shape != (expected_cont,) or not np.all(np.isfinite(scaler_mean)):
            raise ValueError("Saved scaler_mean dimensions do not match continuous feature count.")
        if scaler_scale.shape != (expected_cont,) or not np.all(np.isfinite(scaler_scale)):
            raise ValueError("Saved scaler_scale dimensions or values do not match continuous feature count.")
        if not np.allclose(scaler_mean, preprocessor.scaler_mean, rtol=1e-6, atol=1e-6) or not np.allclose(
            scaler_scale, preprocessor.scaler_scale, rtol=1e-6, atol=1e-6
        ):
            raise ValueError("Checkpoint scaler statistics disagree with preprocessing metadata.")
    else:
        raise ValueError(
            f"Unsupported feature_contract_version {contract_version!r}; "
            f"expected {NFV3_FEATURE_CONTRACT_VERSION!r} or a supported 3.x contract."
        )

    state = checkpoint["model"]
    if "static_encoder.0.weight" not in state or "multiclass_head.weight" not in state:
        raise ValueError("Checkpoint state_dict is missing expected DirectionalThreatModel layers.")
    expected_weight_shape = (hidden_dim, input_dim)
    actual_weight_shape = tuple(state["static_encoder.0.weight"].shape)
    if actual_weight_shape != expected_weight_shape:
        raise ValueError(
            f"Model input dimension mismatch: weights expect {actual_weight_shape}, "
            f"config/contract expects {expected_weight_shape}."
        )
    if tuple(state["multiclass_head.weight"].shape) != (classes, hidden_dim):
        raise ValueError("Model multiclass_head weight shape does not match checkpoint config.")

    results = checkpoint["results"]
    if not isinstance(results, dict) or "calibrated_threshold" not in results:
        raise ValueError("Checkpoint does not contain required calibrated_threshold metadata.")
    threshold = float(results["calibrated_threshold"])
    max_allowed_threshold = float(np.nextafter(1.0, math.inf))
    if not np.isfinite(threshold) or not (0.0 <= threshold <= max_allowed_threshold):
        raise ValueError(f"Checkpoint calibrated_threshold must be in [0, 1], got {threshold}.")

    return checkpoint


def load_input(
    path: Path,
    feature_columns: list[str] | None = None,
    *,
    require_host_id: bool = False,
    categorical_columns: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Load CSV, normalize headers to canonical names, and build isolated streams."""
    selected_features = list(NFV3_MODEL_FEATURES) if feature_columns is None else list(feature_columns)
    assert_no_timestamp_leakage(selected_features)
    optional_meta = ("FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "source_host_id")

    if categorical_columns:
        raw_frame, canonical_to_raw, ignored_columns = read_csv_with_raw_categoricals(
            path,
            required_features=selected_features,
            categorical_columns=categorical_columns,
            optional_metadata=optional_meta,
        )
    else:
        raw_frame = pd.read_csv(path, low_memory=False)
        canonical_to_raw, ignored_columns = resolve_canonical_columns(
            raw_frame.columns,
            required_features=selected_features,
            optional_metadata=optional_meta,
        )

    if raw_frame.empty:
        raise ValueError(f"Input CSV contains no rows: {path}")

    work_cols = list(selected_features) + [meta for meta in optional_meta if meta in canonical_to_raw]
    canonical_frame = pd.DataFrame(
        {col: raw_frame[canonical_to_raw[col]] for col in work_cols},
        index=raw_frame.index,
    )

    if "FLOW_START_MILLISECONDS" in canonical_frame.columns:
        ordered_frame, stream_ids, orig_positions, order_report = order_streams_chronologically(
            canonical_frame,
            host_col="source_host_id",
            time_col="FLOW_START_MILLISECONDS",
            end_time_col="FLOW_END_MILLISECONDS",
            require_host_col=require_host_id,
            drop_invalid_timestamps=False,
        )
        start_ts = pd.to_numeric(ordered_frame["FLOW_START_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
        valid_ts_mask = np.isfinite(start_ts) & (start_ts >= 0)
        timestamps = np.where(valid_ts_mask, start_ts, np.nan)
        fallback_reason = None
        calibration_transfer_warning = None
        if order_report.used_single_record_fallback:
            fallback_reason = (
                "source_host_id unavailable; using independent single-record windows "
                "with no cross-record temporal history"
            )
            calibration_transfer_warning = (
                "Temporal context is unavailable; single-record predictions do not borrow history, "
                "and calibrated FPR from host-history inference is not guaranteed to transfer."
            )
        elif order_report.invalid_timestamp_rows > 0:
            fallback_reason = (
                "invalid/missing FLOW_START_MILLISECONDS isolated into independent "
                "single-record windows"
            )
            calibration_transfer_warning = (
                "Some rows lacked valid timestamps and used single-record fallback; "
                "calibrated FPR from host-history inference is not guaranteed to transfer on those rows."
            )
        ordering_meta = {
            "chronological_ordering": (
                "sorted_by_source_host_id_and_FLOW_START_MILLISECONDS"
                if order_report.host_isolated_temporal
                else "single_record_or_mixed_isolation"
            ),
            "temporal_context_available": order_report.host_isolated_temporal,
            "inference_mode": order_report.inference_mode,
            "host_isolated_temporal": order_report.host_isolated_temporal,
            "used_single_record_fallback": order_report.used_single_record_fallback,
            "fallback_reason": fallback_reason,
            "calibration_transfer_warning": calibration_transfer_warning,
            "stream_column": order_report.stream_column,
            "stream_count": order_report.stream_count,
            "missing_host_rows": order_report.missing_host_rows,
            "invalid_timestamp_rows": order_report.invalid_timestamp_rows,
            "ignored_extra_columns": ignored_columns,
        }
    else:
        if require_host_id:
            raise ValueError(
                "Missing FLOW_START_MILLISECONDS column required for host-isolated temporal inference."
            )
        ordered_frame = canonical_frame.copy()
        orig_positions = np.arange(len(raw_frame), dtype=np.int64)
        stream_ids = np.array([f"__single_record_no_ts_{i}" for i in orig_positions], dtype=object)
        timestamps = None
        ordering_meta = {
            "chronological_ordering": "single_record_fallback_no_FLOW_START_MILLISECONDS",
            "temporal_context_available": False,
            "inference_mode": "single_record_fallback_no_timestamps",
            "host_isolated_temporal": False,
            "used_single_record_fallback": True,
            "fallback_reason": (
                "FLOW_START_MILLISECONDS unavailable; using independent single-record windows "
                "with no cross-record temporal history"
            ),
            "calibration_transfer_warning": (
                "Temporal context is unavailable; single-record predictions do not borrow history, "
                "and calibrated FPR from host-history inference is not guaranteed to transfer."
            ),
            "stream_column": "single_record_fallback",
            "stream_count": int(len(ordered_frame)),
            "missing_host_rows": int(len(ordered_frame)) if "source_host_id" not in ordered_frame.columns else 0,
            "invalid_timestamp_rows": 0,
            "ignored_extra_columns": ignored_columns,
        }

    if categorical_columns:
        x = np.empty((len(ordered_frame), 0), dtype=np.float32)
    else:
        x = (
            ordered_frame[selected_features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .clip(lower=0)
            .to_numpy(dtype=np.float32)
        )

    return raw_frame, ordered_frame, x, stream_ids, orig_positions, timestamps, ordering_meta


def transform(
    x: np.ndarray,
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
) -> np.ndarray:
    """Apply log1p and the saved training scaler."""
    x_log = np.log1p(x)
    safe_scale = np.where(scaler_scale == 0, 1.0, scaler_scale)
    return ((x_log - scaler_mean) / safe_scale).astype(np.float32)


def predict(
    model: torch.nn.Module,
    x: np.ndarray,
    stream_ids: np.ndarray,
    history: int,
    batch_size: int,
    device: torch.device,
    timestamps: np.ndarray | None = None,
) -> np.ndarray:
    """Generate one threat score for every ordered input row without cross-host leakage."""
    if history <= 0:
        raise ValueError("History must be greater than zero.")

    dummy_labels = np.zeros(len(x), dtype=np.float32)
    dataset = HostCausalSequenceDataset(
        x,
        dummy_labels,
        stream_ids=stream_ids,
        history=history,
        timestamps=timestamps,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    scores = []
    model.eval()
    with torch.no_grad():
        for current, history_batch, _ in loader:
            output = model(current.to(device), history_batch.to(device))
            probabilities = torch.sigmoid(output["binary_logit"])
            scores.append(probabilities.cpu().numpy())

    if not scores:
        raise ValueError("The model produced no predictions.")

    return np.concatenate(scores).astype(np.float32)


def run_prediction(
    input_path: str | Path,
    checkpoint_path: str | Path = "reports/nfv3_27f/fold_01/model.pt",
    output_path: str | Path = "reports/nfv3_prediction.csv",
    batch_size: int = 512,
    history: int | None = None,
    require_host_id: bool = False,
) -> dict:
    """Run inference on a CSV, save row-aligned predictions, and return a JSON summary."""
    input_path = Path(input_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, device)

    feature_columns = list(checkpoint["feature_columns"])
    config = checkpoint["config"]
    contract_version = str(config["feature_contract_version"])
    history_length = int(history) if history is not None else int(config["history"])
    input_dim = int(config["input_dim"])
    hidden_dim = int(config["hidden_dim"])
    classes = int(config["classes"])
    dropout = float(config["dropout"])
    dilations = tuple(int(d) for d in config["dilations"])

    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)
    threshold = float(checkpoint["results"]["calibrated_threshold"])

    if is_experimental_categorical_contract(contract_version):
        preprocessor = FeaturePreprocessor.from_dict(checkpoint["preprocessing"])
        raw_frame, ordered_frame, _, stream_ids, orig_positions, timestamps, ordering_meta = load_input(
            input_path,
            feature_columns,
            require_host_id=require_host_id,
            categorical_columns=[spec.column for spec in preprocessor.categorical_specs],
        )
        input_rows = len(raw_frame)
        x = preprocessor.transform(ordered_frame)
    else:
        raw_frame, _, x, stream_ids, orig_positions, timestamps, ordering_meta = load_input(
            input_path,
            feature_columns,
            require_host_id=require_host_id,
        )
        input_rows = len(raw_frame)
        x = transform(x, scaler_mean, scaler_scale)

    model = DirectionalThreatModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        classes=classes,
        dropout=dropout,
        dilations=dilations,
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    ordered_scores = predict(
        model=model,
        x=x,
        stream_ids=stream_ids,
        history=history_length,
        batch_size=batch_size,
        device=device,
        timestamps=timestamps,
    )

    if len(ordered_scores) != input_rows:
        raise RuntimeError(f"Got {len(ordered_scores)} predictions for {input_rows} input rows.")

    # Restore scores to original CSV row order so output matches input 1:1.
    scores = np.empty(input_rows, dtype=np.float32)
    scores[orig_positions] = ordered_scores

    predictions = (scores >= threshold).astype(np.int64)
    output_frame = raw_frame.copy()
    output_frame["source_row_index"] = np.arange(input_rows, dtype=np.int64)
    output_frame["threat_score"] = scores
    output_frame["prediction"] = np.where(predictions == 1, "ATTACK", "BENIGN")
    output_frame["threshold"] = threshold

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output_path, index=False)

    attack_count = int(predictions.sum())
    benign_count = int(len(predictions) - attack_count)
    evaluation = _compute_optional_ground_truth_metrics(raw_frame, scores, threshold)

    return {
        "status": "complete",
        "device": str(device),
        "input": str(input_path),
        "checkpoint": str(checkpoint_path),
        "output": str(output_path),
        "feature_contract_version": contract_version,
        "encoded_dim": int(input_dim),
        "input_rows": int(input_rows),
        "prediction_rows": int(len(scores)),
        "feature_count": int(len(feature_columns)),
        "history": int(history_length),
        "threshold": threshold,
        "attack_predictions": attack_count,
        "benign_predictions": benign_count,
        "attack_rate": float(attack_count / len(scores)),
        "evaluation": evaluation,
        **ordering_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the DirectionLab NFV3 detector on a CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--checkpoint", default="reports/nfv3_27f/fold_01/model.pt")
    parser.add_argument("--output", default="reports/nfv3_prediction.csv")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--history", type=int, default=None)
    parser.add_argument(
        "--require-host-id",
        action="store_true",
        help="Fail closed if source_host_id or FLOW_START_MILLISECONDS is missing.",
    )
    args = parser.parse_args()

    summary = run_prediction(
        input_path=args.input,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        batch_size=args.batch_size,
        history=args.history,
        require_host_id=args.require_host_id,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
