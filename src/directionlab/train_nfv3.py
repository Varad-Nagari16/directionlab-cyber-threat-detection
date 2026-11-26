"""Train the DirectionLab binary detector on direction-masked NFv3 data.

This is the dedicated NF-UNSW-NB15-v3 (NFv3) entry point. It explicitly
selects the canonical 27-feature NFV3_MODEL_FEATURES allowlist, excludes
absolute timestamps (FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS) from
model inputs, sorts records chronologically per source_host_id, and isolates
temporal windows by host and split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset

from directionlab.models import DirectionalThreatModel
from directionlab.sequences import (
    NFV3_FEATURE_CONTRACT_VERSION,
    NFV3_MODEL_FEATURES,
    PROHIBITED_TIMESTAMP_FEATURES,
    HostCausalSequenceDataset,
    OrderingReport,
    assert_no_timestamp_leakage,
    check_no_duplicate_normalized_headers,
    order_streams_chronologically,
    resolve_canonical_columns,
)


def load_split(
    path: Path,
    feature_columns: list[str] | None = None,
    *,
    require_host_col: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], OrderingReport]:
    """Load an NFv3 split CSV, map canonical 27 features, and order per host."""
    frame = pd.read_csv(path, low_memory=False)
    if frame.empty:
        raise ValueError(f"Split CSV is empty: {path}")

    # Normalize headers immediately after reading and reject ambiguous collisions.
    norm_to_raw = check_no_duplicate_normalized_headers(frame.columns)

    target_features = list(NFV3_MODEL_FEATURES) if feature_columns is None else list(feature_columns)
    assert_no_timestamp_leakage(target_features)
    if target_features != list(NFV3_MODEL_FEATURES):
        raise ValueError(
            "feature_columns must match the canonical 27-feature NFV3_MODEL_FEATURES contract."
        )

    canonical_metadata = (
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "source_host_id",
        "label_binary",
    )
    canonical_to_raw, _ = resolve_canonical_columns(
        [norm_to_raw[norm] for norm in norm_to_raw],
        required_features=target_features,
        optional_metadata=canonical_metadata,
    )

    normalized_frame = frame.rename(
        columns={raw_col: canonical for canonical, raw_col in canonical_to_raw.items()}
    )

    if "label_binary" not in normalized_frame.columns:
        raise ValueError(f"Missing label_binary in {path}")
    if "FLOW_START_MILLISECONDS" not in normalized_frame.columns:
        raise ValueError(f"Missing FLOW_START_MILLISECONDS in {path}")
    if require_host_col and "source_host_id" not in normalized_frame.columns:
        raise ValueError(f"Missing required stream identifier 'source_host_id' in {path}")

    # Select ONLY allowlisted model features and required ordering/label metadata;
    # ignore unrelated extra columns.
    selected_cols = list(target_features) + [
        meta for meta in canonical_metadata if meta in normalized_frame.columns
    ]
    work = normalized_frame[selected_cols].copy()

    ordered, stream_ids, _, order_report = order_streams_chronologically(
        work,
        host_col="source_host_id",
        time_col="FLOW_START_MILLISECONDS",
        end_time_col="FLOW_END_MILLISECONDS",
        require_host_col=require_host_col,
        drop_invalid_timestamps=True,
    )

    x = (
        ordered[target_features]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0)
        .to_numpy(dtype=np.float32)
    )
    y = pd.to_numeric(ordered["label_binary"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    timestamps = pd.to_numeric(ordered["FLOW_START_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
    return x, y, stream_ids, timestamps, target_features, order_report


def transform(train_x: np.ndarray, *others: np.ndarray) -> tuple[tuple[np.ndarray, ...], StandardScaler]:
    scaler = StandardScaler()
    train_log = np.log1p(train_x)
    output = [scaler.fit_transform(train_log).astype(np.float32)]
    for array in others:
        output.append(scaler.transform(np.log1p(array)).astype(np.float32))
    return tuple(output), scaler


def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for current, history, target in loader:
            output = model(current.to(device), history.to(device))
            probabilities.append(torch.sigmoid(output["binary_logit"]).cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "rows": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "threshold": float(threshold),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> dict[str, float]:
    y_true, y_prob = collect_predictions(model, loader, device)
    return metrics_at_threshold(y_true, y_prob, threshold)


def calibrate_threshold(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_fpr: float,
) -> tuple[float, dict[str, float]]:
    y_true, y_prob = collect_predictions(model, loader, device)
    benign_scores = np.sort(y_prob[y_true == 0])
    if len(benign_scores) == 0:
        raise ValueError("Calibration set must contain benign rows")
    index = min(len(benign_scores) - 1, int(np.ceil((1.0 - target_fpr) * len(benign_scores))) - 1)
    threshold = float(benign_scores[max(index, 0)])
    return threshold, metrics_at_threshold(y_true, y_prob, threshold)


def _eval_subset(ds: HostCausalSequenceDataset, max_eval: int) -> Subset:
    if max_eval == 0 or max_eval >= len(ds):
        indices = np.arange(len(ds), dtype=np.int64)
    else:
        indices = np.linspace(0, len(ds) - 1, max_eval, dtype=np.int64)
    return Subset(ds, indices.tolist())


def _parse_dilations(raw: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values or any(v < 1 for v in values):
        raise ValueError(f"Invalid dilations: {raw!r}")
    return values


def train_nfv3(
    *,
    data_root: str | Path = "data/processed/nfv3_full_host_folds/fold_01",
    output_dir: str | Path = "reports/nfv3_binary",
    epochs: int = 3,
    max_train: int = 300000,
    max_eval: int = 100000,
    batch_size: int = 512,
    history: int = 32,
    hidden_dim: int = 32,
    dropout: float = 0.1,
    dilations: tuple[int, ...] = (1, 2, 4, 8),
    target_fpr: float = 0.01,
) -> dict:
    """Train DirectionalThreatModel on a 27-feature NFv3 split and save checkpoint."""
    torch.manual_seed(7)
    np.random.seed(7)
    root, out = Path(data_root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_x, train_y, train_hosts, train_ts, feature_columns, train_order = load_split(root / "train.csv")
    calibration_path = root / "calibration.csv"
    calibration_x = calibration_y = cal_hosts = cal_ts = cal_order = None
    if calibration_path.exists():
        calibration_x, calibration_y, cal_hosts, cal_ts, _, cal_order = load_split(
            calibration_path, feature_columns
        )

    validation_path = root / "validation.csv"
    has_separate_validation = validation_path.exists()
    if has_separate_validation:
        val_x, val_y, val_hosts, val_ts, _, val_order = load_split(validation_path, feature_columns)
        validation_source = "validation.csv"
        validation_note = "Separate validation.csv partition evaluated independently of calibration.csv."
    elif calibration_x is not None:
        val_x, val_y = calibration_x.copy(), calibration_y.copy()
        val_hosts, val_ts, val_order = cal_hosts.copy(), cal_ts.copy(), cal_order
        validation_source = "reused_calibration_csv_not_independent"
        validation_note = (
            "validation.csv is absent; calibration.csv is reused for validation reporting only. "
            "Validation and calibration metrics are NOT independent."
        )
        print(json.dumps({"warning": validation_note}))
    else:
        raise FileNotFoundError("Need validation.csv or calibration.csv")

    test_x, test_y, test_hosts, test_ts, _, test_order = load_split(root / "test.csv", feature_columns)

    train_host_set = set(train_hosts.tolist())
    test_host_set = set(test_hosts.tolist())
    if train_host_set & test_host_set:
        raise ValueError(
            f"Cross-split host overlap detected between train and test: {sorted(train_host_set & test_host_set)}"
        )
    if cal_hosts is not None:
        cal_host_set = set(cal_hosts.tolist())
        if (train_host_set & cal_host_set) or (cal_host_set & test_host_set):
            raise ValueError("Cross-split host overlap detected involving calibration split.")
    if has_separate_validation:
        val_host_set = set(val_hosts.tolist())
        if (train_host_set & val_host_set) or (val_host_set & test_host_set):
            raise ValueError("Cross-split host overlap detected involving validation split.")

    transformed, scaler = transform(
        train_x,
        val_x,
        *([calibration_x] if calibration_x is not None else []),
        test_x,
    )
    train_x, val_x = transformed[0], transformed[1]
    if calibration_x is not None:
        calibration_x = transformed[2]
        test_x = transformed[3]
    else:
        test_x = transformed[2]

    train_ds = HostCausalSequenceDataset(train_x, train_y, train_hosts, history, timestamps=train_ts)
    val_ds = HostCausalSequenceDataset(val_x, val_y, val_hosts, history, timestamps=val_ts)
    calibration_ds = (
        HostCausalSequenceDataset(calibration_x, calibration_y, cal_hosts, history, timestamps=cal_ts)
        if calibration_x is not None
        else None
    )
    test_ds = HostCausalSequenceDataset(test_x, test_y, test_hosts, history, timestamps=test_ts)

    if max_train == 0 or max_train >= len(train_ds):
        train_indices = np.arange(len(train_ds))
    else:
        train_indices = np.linspace(0, len(train_ds) - 1, max_train, dtype=np.int64)
    train_count = len(train_indices)
    selected_labels = train_y[train_indices]
    if len(np.unique(selected_labels)) < 2:
        raise ValueError("Selected training subset contains only one class; increase --max-train")

    train_loader = DataLoader(Subset(train_ds, train_indices.tolist()), batch_size=batch_size, shuffle=False)
    val_sub = _eval_subset(val_ds, max_eval)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    cal_sub = _eval_subset(calibration_ds, max_eval) if calibration_ds is not None else None
    calibration_loader = DataLoader(cal_sub, batch_size=batch_size, shuffle=False) if cal_sub is not None else None
    test_sub = _eval_subset(test_ds, max_eval)
    test_loader = DataLoader(test_sub, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = int(train_x.shape[1])
    classes = 2
    model = DirectionalThreatModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        classes=classes,
        dropout=dropout,
        dilations=dilations,
    ).to(device)
    positive = max(float(selected_labels.sum()), 1.0)
    negative = max(float(train_count - selected_labels.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negative / positive, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    epoch_records = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for current, history_batch, target in train_loader:
            optimizer.zero_grad()
            output = model(current.to(device), history_batch.to(device))
            loss = loss_fn(output["binary_logit"], target.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": evaluate(model, val_loader, device)}
        epoch_records.append(record)
        print(json.dumps(record, sort_keys=True))

    threshold_loader = calibration_loader if calibration_loader is not None else val_loader
    calibrated_threshold, threshold_calibrated_metrics = calibrate_threshold(
        model, threshold_loader, device, target_fpr
    )
    test_metrics = evaluate(model, test_loader, device, calibrated_threshold)

    architecture_config = {
        "input_dim": input_dim,
        "hidden_dim": int(hidden_dim),
        "classes": classes,
        "dropout": float(dropout),
        "dilations": list(dilations),
        "history": int(history),
        "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
        "data_root": str(root),
        "output_dir": str(out),
        "epochs": int(epochs),
        "max_train": int(max_train),
        "max_eval": int(max_eval),
        "batch_size": int(batch_size),
        "target_fpr": float(target_fpr),
    }

    results = {
        "dataset": "NetFlow v3 NF-UNSW-NB15 direction-masked experiment (timestamp-free, host-isolated)",
        "task": "binary benign-vs-attack classification",
        "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "excluded_timestamp_features": list(PROHIBITED_TIMESTAMP_FEATURES),
        "stream_identifier": "source_host_id",
        "sequence_isolation": "per_source_host_id_within_split_left_zero_padded",
        "history_length": int(history),
        "train_rows_used": train_count,
        "validation_rows_evaluated": len(val_sub),
        "calibration_rows_evaluated": len(cal_sub) if cal_sub is not None else 0,
        "test_rows_evaluated": len(test_sub),
        "validation_source": validation_source,
        "validation_independent_of_calibration": has_separate_validation,
        "validation_calibration_note": validation_note,
        "test_used_for_selection_or_tuning": False,
        "ordering_reports": {
            "train": vars(train_order),
            "validation": vars(val_order),
            "calibration": vars(cal_order) if cal_order is not None else None,
            "test": vars(test_order),
        },
        "device": str(device),
        "epochs": epoch_records,
        "test_metrics": test_metrics,
        "calibrated_threshold": calibrated_threshold,
        "target_fpr": float(target_fpr),
        "threshold_calibration_metrics": threshold_calibrated_metrics,
        "directionality_caveat": (
            "The source NetFlow v3 archive contains both-direction fields. This experiment excludes "
            "reverse-direction fields and absolute timestamps before modeling, and isolates temporal "
            "windows per source_host_id within each split, but cannot prove physical one-way collection."
        ),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    torch.save(
        {
            "model": model.state_dict(),
            "config": architecture_config,
            "feature_columns": feature_columns,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "results": results,
        },
        out / "model.pt",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/processed/nfv3_full_host_folds/fold_01")
    parser.add_argument("--output-dir", default="reports/nfv3_binary")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-train", type=int, default=300000, help="0 uses every training row")
    parser.add_argument("--max-eval", type=int, default=100000, help="0 evaluates every row")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--history", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--dilations", default="1,2,4,8")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    args = parser.parse_args()

    results = train_nfv3(
        data_root=args.data_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        max_train=args.max_train,
        max_eval=args.max_eval,
        batch_size=args.batch_size,
        history=args.history,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        dilations=_parse_dilations(args.dilations),
        target_fpr=args.target_fpr,
    )
    print(json.dumps({"status": "complete", "test_metrics": results["test_metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
