"""Evaluate all 12 NFv3 folds cleanly on 100% of calibration and test splits."""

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
    compute_host_level_metrics,
    read_csv_with_raw_categoricals,
    select_threshold_for_target_fpr,
)
from directionlab.predict_nfv3 import load_checkpoint, transform as baseline_transform
from directionlab.sequences import (
    NFV3_FEATURE_CONTRACT_VERSION,
    HostCausalSequenceDataset,
    get_contract_spec,
    is_experimental_categorical_contract,
    order_streams_chronologically,
)


def _load_eval_split(
    csv_path: Path,
    checkpoint: dict,
    *,
    require_host_col: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load an evaluation CSV using exact checkpoint preprocessing contract."""
    config = checkpoint["config"]
    contract_version = str(config["feature_contract_version"])
    spec = get_contract_spec(contract_version)
    feature_columns = list(checkpoint["feature_columns"])
    cat_columns = list(spec["categorical_columns"])  # type: ignore[arg-type]

    canonical_metadata = ("FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "source_host_id", "label_binary")
    frame, canonical_to_raw, _ = read_csv_with_raw_categoricals(
        csv_path,
        required_features=feature_columns,
        categorical_columns=cat_columns,
        optional_metadata=canonical_metadata,
    )
    if frame.empty:
        raise ValueError(f"Evaluation CSV is empty: {csv_path}")

    norm_frame = frame.rename(columns={raw: canon for canon, raw in canonical_to_raw.items()})
    for req in ("label_binary", "FLOW_START_MILLISECONDS"):
        if req not in norm_frame.columns:
            raise ValueError(f"Missing {req!r} in {csv_path}")
    if require_host_col and "source_host_id" not in norm_frame.columns:
        raise ValueError(f"Missing 'source_host_id' in {csv_path}")

    select_cols = list(feature_columns) + [m for m in canonical_metadata if m in norm_frame.columns]
    ordered, stream_ids, _, _ = order_streams_chronologically(
        norm_frame[select_cols].copy(),
        host_col="source_host_id",
        time_col="FLOW_START_MILLISECONDS",
        end_time_col="FLOW_END_MILLISECONDS",
        require_host_col=require_host_col,
        drop_invalid_timestamps=True,
    )

    if is_experimental_categorical_contract(contract_version):
        preprocessor = FeaturePreprocessor.from_dict(checkpoint["preprocessing"])
        x = preprocessor.transform(ordered)
    elif contract_version == NFV3_FEATURE_CONTRACT_VERSION:
        raw_x = (
            ordered[feature_columns]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .clip(lower=0)
            .to_numpy(dtype=np.float32)
        )
        mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
        scale = np.asarray(checkpoint["scaler_scale"], dtype=np.float32)
        x = baseline_transform(raw_x, mean, scale)
    else:
        raise ValueError(f"Unsupported contract version {contract_version!r}")

    y = pd.to_numeric(ordered["label_binary"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    ts = pd.to_numeric(ordered["FLOW_START_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
    return x, y, stream_ids, ts


def _score_split(
    checkpoint: dict,
    x: np.ndarray,
    y: np.ndarray,
    stream_ids: np.ndarray,
    timestamps: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    cfg = checkpoint["config"]
    model = DirectionalThreatModel(
        input_dim=int(cfg["input_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        classes=int(cfg["classes"]),
        dropout=float(cfg["dropout"]),
        dilations=tuple(int(d) for d in cfg["dilations"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    ds = HostCausalSequenceDataset(x, y, stream_ids=stream_ids, history=int(cfg["history"]), timestamps=timestamps)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    probs = []
    with torch.no_grad():
        for current, history_batch, _ in loader:
            out = model(current.to(device), history_batch.to(device))
            probs.append(torch.sigmoid(out["binary_logit"]).cpu().numpy())
    return np.concatenate(probs).astype(np.float64)


def _calibrate_from_scores(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> float:
    return select_threshold_for_target_fpr(y_true, y_prob, target_fpr)


def _json_clean(metrics: dict[str, object]) -> dict[str, object]:
    cleaned: dict[str, object] = {}
    for k, v in metrics.items():
        if isinstance(v, float) and not math.isfinite(v):
            cleaned[k] = None
        else:
            cleaned[k] = v
    return cleaned


def _macro_summary(fold_metrics: Sequence[dict[str, object]]) -> dict[str, dict[str, float] | None]:
    keys = [
        "tp",
        "fp",
        "tn",
        "fn",
        "false_positive_rate",
        "specificity",
        "precision",
        "recall",
        "f1",
        "mcc",
        "auroc",
        "average_precision",
        "threshold",
    ]
    summary: dict[str, dict[str, float] | None] = {}
    for key in keys:
        vals = [
            float(m[key])
            for m in fold_metrics
            if m.get(key) is not None and math.isfinite(float(m[key]))  # type: ignore[arg-type]
        ]
        if not vals:
            summary[key] = None
            continue
        arr = np.asarray(vals, dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    return summary


EXPECTED_NFV3_FOLDS: tuple[str, ...] = tuple(f"fold_{idx:02d}" for idx in range(1, 13))


def _pooled_summary(fold_metrics: Sequence[dict[str, object]]) -> dict[str, object]:
    """Compute micro metrics solely from summed confusion counts across all 12 folds."""
    tp = sum(int(m["tp"]) for m in fold_metrics)
    fp = sum(int(m["fp"]) for m in fold_metrics)
    tn = sum(int(m["tn"]) for m in fold_metrics)
    fn = sum(int(m["fn"]) for m in fold_metrics)
    neg = fp + tn
    pos = tp + fn
    tp_f, fp_f, tn_f, fn_f = float(tp), float(fp), float(tn), float(fn)
    denom = math.sqrt((tp_f + fp_f) * (tp_f + fn_f) * (tn_f + fp_f) * (tn_f + fn_f))

    return {
        "aggregation_method": "summed_confusion_counts_across_12_folds",
        "rows": int(tp + fp + tn + fn),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "actual_attack": int(pos),
        "actual_benign": int(neg),
        "false_positive_rate": float(fp_f / neg) if neg > 0 else None,
        "specificity": float(tn_f / neg) if neg > 0 else None,
        "precision": float(tp_f / (tp_f + fp_f)) if (tp_f + fp_f) > 0.0 else 0.0,
        "recall": float(tp_f / (tp_f + fn_f)) if (tp_f + fn_f) > 0.0 else 0.0,
        "f1": float((2.0 * tp_f) / (2.0 * tp_f + fp_f + fn_f)) if (2.0 * tp_f + fp_f + fn_f) > 0.0 else 0.0,
        "mcc": float(((tp_f * tn_f) - (fp_f * fn_f)) / denom) if denom > 0.0 else 0.0,
        "pooled_ranking_metrics_omitted_reason": (
            "Concatenated pooled AUROC and AP across independently trained fold models are omitted "
            "because raw score scales are not comparable across folds; use macro_summary AUROC and AP."
        ),
    }


def evaluate_experiment_folds(
    *,
    checkpoints_dir: str | Path,
    data_root: str | Path = "data/processed/nfv3_full_host_folds",
    output_dir: str | Path | None = None,
    target_fpr: float = 0.01,
    batch_size: int = 512,
    expected_contract: str | None = None,
) -> dict[str, object]:
    """Evaluate all 12 folds (fold_01..fold_12) on 100% of calibration and test splits."""
    ckpt_root = Path(checkpoints_dir)
    data_dir = Path(data_root)
    out_dir = Path(output_dir) if output_dir is not None else ckpt_root / "evaluation_12fold"

    if expected_contract is not None:
        get_contract_spec(expected_contract)

    missing_items: list[str] = []
    fold_paths: list[tuple[str, Path, Path, Path]] = []
    for fold_name in EXPECTED_NFV3_FOLDS:
        ckpt_path = ckpt_root / fold_name / "model.pt"
        cal_path = data_dir / fold_name / "calibration.csv"
        test_path = data_dir / fold_name / "test.csv"
        if not ckpt_path.is_file():
            missing_items.append(str(ckpt_path))
        if not cal_path.is_file():
            missing_items.append(str(cal_path))
        if not test_path.is_file():
            missing_items.append(str(test_path))
        fold_paths.append((fold_name, ckpt_path, cal_path, test_path))

    if missing_items:
        raise FileNotFoundError(
            "Complete 12-fold evaluation requires fold_01..fold_12 checkpoints and calibration/test CSVs. "
            f"Missing: {', '.join(missing_items)}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fold_cache: list[dict] = []
    pooled_cal_benign: list[np.ndarray] = []
    contract_versions_seen: set[str] = set()

    for fold_name, ckpt_path, cal_path, test_path in fold_paths:
        checkpoint = load_checkpoint(ckpt_path, device)
        contract_version = str(checkpoint["config"]["feature_contract_version"])
        contract_versions_seen.add(contract_version)
        if expected_contract is not None and contract_version != expected_contract:
            raise ValueError(
                f"Fold {fold_name} uses contract {contract_version!r}, expected {expected_contract!r}."
            )
        if len(contract_versions_seen) > 1:
            raise ValueError(
                f"Mixed feature contracts detected across 12 folds: {sorted(contract_versions_seen)}. "
                "All 12 folds must belong to the same contract."
            )

        cal_x, cal_y, cal_hosts, cal_ts = _load_eval_split(cal_path, checkpoint)
        cal_prob = _score_split(checkpoint, cal_x, cal_y, cal_hosts, cal_ts, batch_size, device)
        per_fold_thr = _calibrate_from_scores(cal_y, cal_prob, target_fpr)
        pooled_cal_benign.append(cal_prob[cal_y == 0])

        test_x, test_y, test_hosts, test_ts = _load_eval_split(test_path, checkpoint)
        test_prob = _score_split(checkpoint, test_x, test_y, test_hosts, test_ts, batch_size, device)

        fold_cache.append(
            {
                "fold": fold_name,
                "contract_version": contract_version,
                "encoded_dim": int(checkpoint["config"]["input_dim"]),
                "per_fold_threshold": per_fold_thr,
                "cal_y": cal_y,
                "cal_prob": cal_prob,
                "cal_hosts": cal_hosts,
                "test_y": test_y,
                "test_prob": test_prob,
                "test_hosts": test_hosts,
            }
        )

    single_contract_version = next(iter(contract_versions_seen))
    global_threshold = _calibrate_from_scores(
        np.zeros(sum(len(arr) for arr in pooled_cal_benign), dtype=np.float32),
        np.concatenate(pooled_cal_benign),
        target_fpr,
    )

    regime_metadata: dict[str, dict[str, str]] = {
        "per_fold_calibrated": {
            "role": "primary",
            "threshold_scope": "per_fold_calibration_only",
            "note": (
                "Primary evaluation using each fold's independent calibration-selected threshold; "
                "test data never influences threshold selection."
            ),
        },
        "fixed_0.5": {
            "role": "uncalibrated_reference",
            "threshold_scope": "fixed_0.5",
            "note": "Reference evaluation using uncalibrated probability threshold 0.5.",
        },
        "global_pooled_calibration": {
            "role": "exploratory_comparison_only",
            "threshold_scope": "pooled_12fold_calibration_benign_scores",
            "note": (
                "Exploratory comparison only: independently trained fold models may have incomparable "
                "score distributions, so pooled calibration thresholds do not establish a universal "
                "deployable threshold."
            ),
        },
    }

    regimes: dict[str, dict[str, object]] = {}
    csv_fold_rows: list[dict[str, object]] = []
    csv_host_rows: list[dict[str, object]] = []

    for regime_name in ("per_fold_calibrated", "fixed_0.5", "global_pooled_calibration"):
        cal_folds_out: list[dict[str, object]] = []
        test_folds_out: list[dict[str, object]] = []
        all_benign_host_fprs: list[float] = []

        for item in fold_cache:
            if regime_name == "per_fold_calibrated":
                thr = float(item["per_fold_threshold"])
            elif regime_name == "fixed_0.5":
                thr = 0.5
            else:
                thr = float(global_threshold)

            cm_cal = _json_clean(compute_binary_evaluation_metrics(item["cal_y"], item["cal_prob"], thr))
            cm_cal["fold"] = item["fold"]
            cm_cal["achieved_calibration_fpr"] = cm_cal["false_positive_rate"]
            cal_folds_out.append(cm_cal)

            cm_test = _json_clean(compute_binary_evaluation_metrics(item["test_y"], item["test_prob"], thr))
            cm_test["fold"] = item["fold"]
            cm_test["achieved_calibration_fpr"] = cm_cal["false_positive_rate"]
            cm_test["achieved_test_fpr"] = cm_test["false_positive_rate"]

            host_eval = compute_host_level_metrics(item["test_y"], item["test_prob"], item["test_hosts"], thr)
            cm_test["n_hosts"] = host_eval["n_hosts"]
            cm_test["n_benign_hosts"] = host_eval["n_benign_hosts"]
            cm_test["benign_host_fpr_summary"] = host_eval["benign_host_fpr_summary"]
            test_folds_out.append(cm_test)

            csv_fold_rows.append(
                {"regime": regime_name, **{k: v for k, v in cm_test.items() if k != "benign_host_fpr_summary"}}
            )

            for h in host_eval["hosts"]:  # type: ignore[attr-defined]
                h_row = {"regime": regime_name, "fold": item["fold"], **h}
                csv_host_rows.append(h_row)
                if int(h["actual_benign"]) > 0 and h["false_positive_rate"] is not None:
                    all_benign_host_fprs.append(float(h["false_positive_rate"]))

        benign_arr = np.asarray(all_benign_host_fprs, dtype=np.float64)
        benign_host_summary = (
            {
                "n_benign_hosts": int(len(benign_arr)),
                "mean": float(np.mean(benign_arr)),
                "std": float(np.std(benign_arr)),
                "median": float(np.median(benign_arr)),
                "min": float(np.min(benign_arr)),
                "max": float(np.max(benign_arr)),
            }
            if len(benign_arr) > 0
            else {"n_benign_hosts": 0}
        )

        cal_macro = _macro_summary(cal_folds_out)
        cal_macro["aggregation_method"] = "macro_fold_unweighted_over_12_folds"  # type: ignore[assignment]
        test_macro = _macro_summary(test_folds_out)
        test_macro["aggregation_method"] = "macro_fold_unweighted_over_12_folds"  # type: ignore[assignment]

        regimes[regime_name] = {
            **regime_metadata[regime_name],
            "calibration_macro_summary": cal_macro,
            "calibration_pooled_summary": _pooled_summary(cal_folds_out),
            "calibration_folds": cal_folds_out,
            "test_macro_summary": test_macro,
            "test_pooled_summary": _pooled_summary(test_folds_out),
            "test_benign_host_fpr_summary": benign_host_summary,
            "test_folds": test_folds_out,
        }

    report = {
        "checkpoints_dir": str(ckpt_root),
        "data_root": str(data_dir),
        "fold_count": len(fold_cache),
        "expected_folds": list(EXPECTED_NFV3_FOLDS),
        "contract_version": single_contract_version,
        "target_fpr": float(target_fpr),
        "global_pooled_calibration_threshold": float(global_threshold),
        "global_threshold_disclaimer": regime_metadata["global_pooled_calibration"]["note"],
        "max_eval": 0,
        "regimes": regimes,
    }
    (out_dir / "evaluation_12fold_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(csv_fold_rows).to_csv(out_dir / "per_fold_test_metrics.csv", index=False)
    pd.DataFrame(csv_host_rows).to_csv(out_dir / "per_host_test_metrics.csv", index=False)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 12 NFv3 folds without retraining.")
    parser.add_argument("--checkpoints-dir", required=True)
    parser.add_argument("--data-root", default="data/processed/nfv3_full_host_folds")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--expected-contract", default=None)
    args = parser.parse_args()

    report = evaluate_experiment_folds(
        checkpoints_dir=args.checkpoints_dir,
        data_root=args.data_root,
        output_dir=args.output_dir,
        target_fpr=args.target_fpr,
        batch_size=args.batch_size,
        expected_contract=args.expected_contract,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "fold_count": report["fold_count"],
                "contract_version": report["contract_version"],
                "global_threshold": report["global_pooled_calibration_threshold"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
