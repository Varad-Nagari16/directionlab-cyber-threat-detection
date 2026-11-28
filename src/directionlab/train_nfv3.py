"""Train the DirectionLab binary detector on direction-masked NFv3 data.

This is the dedicated NF-UNSW-NB15-v3 (NFv3) entry point. By default it
enforces the frozen 27-feature ``2.0.0-nfv3-27f`` contract; opt-in ``3.x``
contracts apply train-only categorical encoding and feature ablations via
``FeaturePreprocessor``. All contracts exclude absolute timestamps from model
inputs, sort records chronologically per ``source_host_id``, and isolate
temporal windows by host and split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Subset

from directionlab.models import DirectionalThreatModel
from directionlab.nfv3_preprocessing import (
    FeaturePreprocessor,
    compute_binary_evaluation_metrics,
    compute_host_level_metrics,
    read_csv_with_raw_categoricals,
    select_threshold_for_target_fpr,
)
from directionlab.sequences import (
    NFV3_FEATURE_CONTRACT_VERSION,
    NFV3_MODEL_FEATURES,
    PROHIBITED_TIMESTAMP_FEATURES,
    HostCausalSequenceDataset,
    OrderingReport,
    assert_no_timestamp_leakage,
    check_no_duplicate_normalized_headers,
    get_contract_spec,
    is_experimental_categorical_contract,
    order_streams_chronologically,
    resolve_canonical_columns,
)


def _load_raw_ordered_split(
    path: Path,
    *,
    contract_version: str = NFV3_FEATURE_CONTRACT_VERSION,
    require_host_col: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str], OrderingReport]:
    """Read an NFv3 split CSV preserving raw categorical strings and host ordering."""
    spec = get_contract_spec(contract_version)
    target_features = list(spec["raw_features"])  # type: ignore[arg-type]
    cat_columns = list(spec["categorical_columns"])  # type: ignore[arg-type]
    assert_no_timestamp_leakage(target_features)

    canonical_metadata = (
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "source_host_id",
        "label_binary",
    )
    frame, canonical_to_raw, _ = read_csv_with_raw_categoricals(
        path,
        required_features=target_features,
        categorical_columns=cat_columns,
        optional_metadata=canonical_metadata,
    )
    if frame.empty:
        raise ValueError(f"Split CSV is empty: {path}")

    normalized_frame = frame.rename(
        columns={raw_col: canonical for canonical, raw_col in canonical_to_raw.items()}
    )

    if "label_binary" not in normalized_frame.columns:
        raise ValueError(f"Missing label_binary in {path}")
    if "FLOW_START_MILLISECONDS" not in normalized_frame.columns:
        raise ValueError(f"Missing FLOW_START_MILLISECONDS in {path}")
    if require_host_col and "source_host_id" not in normalized_frame.columns:
        raise ValueError(f"Missing required stream identifier 'source_host_id' in {path}")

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

    y = pd.to_numeric(ordered["label_binary"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    timestamps = pd.to_numeric(ordered["FLOW_START_MILLISECONDS"], errors="coerce").to_numpy(dtype=np.float64)
    return ordered, y, stream_ids, timestamps, target_features, order_report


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


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, object]:
    return compute_binary_evaluation_metrics(y_true, y_prob, threshold)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5) -> dict[str, object]:
    y_true, y_prob = collect_predictions(model, loader, device)
    return metrics_at_threshold(y_true, y_prob, threshold)


def calibrate_threshold(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_fpr: float,
    stream_ids: np.ndarray | None = None,
) -> tuple[float, dict[str, object], dict[str, object] | None]:
    y_true, y_prob = collect_predictions(model, loader, device)
    threshold = select_threshold_for_target_fpr(y_true, y_prob, target_fpr)
    cal_metrics = metrics_at_threshold(y_true, y_prob, threshold)
    host_metrics = (
        compute_host_level_metrics(y_true, y_prob, stream_ids, threshold)
        if stream_ids is not None
        else None
    )
    return threshold, cal_metrics, host_metrics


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
    feature_contract: str = NFV3_FEATURE_CONTRACT_VERSION,
    min_counts: dict[str, int] | None = None,
) -> dict:
    """Train DirectionalThreatModel on NFv3 split under 2.0.0-nfv3-27f or 3.x contract."""
    get_contract_spec(feature_contract)
    use_experimental = is_experimental_categorical_contract(feature_contract)

    seed = 7
    torch.manual_seed(seed)
    np.random.seed(seed)
    root, out = Path(data_root), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    calibration_path = root / "calibration.csv"
    validation_path = root / "validation.csv"
    has_separate_validation = validation_path.exists()

    preprocessor: FeaturePreprocessor | None = None
    scaler: StandardScaler | None = None

    if use_experimental:
        train_df, train_y, train_hosts, train_ts, feature_columns, train_order = _load_raw_ordered_split(
            root / "train.csv", contract_version=feature_contract
        )
        cal_df = calibration_y = cal_hosts = cal_ts = cal_order = None
        if calibration_path.exists():
            cal_df, calibration_y, cal_hosts, cal_ts, _, cal_order = _load_raw_ordered_split(
                calibration_path, contract_version=feature_contract
            )
        if has_separate_validation:
            val_df, val_y, val_hosts, val_ts, _, val_order = _load_raw_ordered_split(
                validation_path, contract_version=feature_contract
            )
            validation_source = "validation.csv"
            validation_note = "Separate validation.csv partition evaluated independently of calibration.csv."
        elif cal_df is not None:
            val_df = cal_df.copy()
            val_y, val_hosts, val_ts, val_order = calibration_y.copy(), cal_hosts.copy(), cal_ts.copy(), cal_order
            validation_source = "reused_calibration_csv_not_independent"
            validation_note = (
                "validation.csv is absent; calibration.csv is reused for validation reporting only. "
                "Training runs fixed epochs without calibration-based selection or stopping."
            )
            print(json.dumps({"warning": validation_note}))
        else:
            raise FileNotFoundError("Need validation.csv or calibration.csv")

        test_df, test_y, test_hosts, test_ts, _, test_order = _load_raw_ordered_split(
            root / "test.csv", contract_version=feature_contract
        )
    else:
        train_x, train_y, train_hosts, train_ts, feature_columns, train_order = load_split(root / "train.csv")
        calibration_x = calibration_y = cal_hosts = cal_ts = cal_order = None
        if calibration_path.exists():
            calibration_x, calibration_y, cal_hosts, cal_ts, _, cal_order = load_split(
                calibration_path, feature_columns
            )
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
                "Training runs fixed epochs without calibration-based selection or stopping."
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

    if use_experimental:
        preprocessor = FeaturePreprocessor.fit(train_df, feature_contract, min_counts=min_counts)
        train_x = preprocessor.transform(train_df)
        val_x = preprocessor.transform(val_df)
        calibration_x = preprocessor.transform(cal_df) if cal_df is not None else None
        test_x = preprocessor.transform(test_df)
    else:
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
        train_indices = np.arange(len(train_ds), dtype=np.int64)
        train_selection_rule = "all_ordered_train_rows"
    else:
        train_indices = np.linspace(0, len(train_ds) - 1, max_train, dtype=np.int64)
        train_selection_rule = "uniform_linspace_over_chronological_train"
    train_count = len(train_indices)
    selected_labels = train_y[train_indices]
    if len(np.unique(selected_labels)) < 2:
        raise ValueError("Selected training subset contains only one class; increase --max-train")

    train_loader = DataLoader(Subset(train_ds, train_indices.tolist()), batch_size=batch_size, shuffle=False)
    val_sub = _eval_subset(val_ds, max_eval)
    val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False)
    cal_sub = _eval_subset(calibration_ds, max_eval) if calibration_ds is not None else None
    calibration_loader = DataLoader(cal_sub, batch_size=batch_size, shuffle=False) if cal_sub is not None else None
    cal_sub_hosts = cal_hosts[np.asarray(cal_sub.indices, dtype=np.int64)] if cal_sub is not None else val_hosts[np.asarray(val_sub.indices, dtype=np.int64)]
    test_sub = _eval_subset(test_ds, max_eval)
    test_loader = DataLoader(test_sub, batch_size=batch_size, shuffle=False)
    test_sub_hosts = test_hosts[np.asarray(test_sub.indices, dtype=np.int64)]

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
    pos_weight_value = float(negative / positive)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_value, device=device))
    lr = 2e-3
    weight_decay = 1e-4
    grad_clip_norm = 2.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    epoch_records = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for current, history_batch, target in train_loader:
            optimizer.zero_grad()
            output = model(current.to(device), history_batch.to(device))
            loss = loss_fn(output["binary_logit"], target.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": evaluate(model, val_loader, device)}
        epoch_records.append(record)
        print(json.dumps(record, sort_keys=True))

    threshold_loader = calibration_loader if calibration_loader is not None else val_loader
    calibrated_threshold, threshold_calibration_metrics, cal_host_metrics = calibrate_threshold(
        model, threshold_loader, device, target_fpr, stream_ids=cal_sub_hosts
    )

    test_y_true, test_y_prob = collect_predictions(model, test_loader, device)
    test_metrics = metrics_at_threshold(test_y_true, test_y_prob, calibrated_threshold)
    test_metrics_at_05 = metrics_at_threshold(test_y_true, test_y_prob, 0.5)
    test_host_metrics = compute_host_level_metrics(test_y_true, test_y_prob, test_sub_hosts, calibrated_threshold)

    architecture_config = {
        "input_dim": input_dim,
        "hidden_dim": int(hidden_dim),
        "classes": classes,
        "dropout": float(dropout),
        "dilations": list(dilations),
        "history": int(history),
        "feature_contract_version": feature_contract,
        "seed": seed,
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": weight_decay,
        "loss_fn": "BCEWithLogitsLoss",
        "pos_weight": pos_weight_value,
        "grad_clip_norm": grad_clip_norm,
        "shuffle": False,
        "train_selection_rule": train_selection_rule,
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
        "feature_contract_version": feature_contract,
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "encoded_dim": input_dim,
        "excluded_timestamp_features": list(PROHIBITED_TIMESTAMP_FEATURES),
        "stream_identifier": "source_host_id",
        "sequence_isolation": "per_source_host_id_within_split_left_zero_padded",
        "history_length": int(history),
        "training_controls": {
            "seed": seed,
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "loss_fn": "BCEWithLogitsLoss",
            "pos_weight": pos_weight_value,
            "grad_clip_norm": grad_clip_norm,
            "shuffle": False,
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "max_train": int(max_train),
            "max_eval": int(max_eval),
            "train_selection_rule": train_selection_rule,
        },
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
        "test_metrics_at_05": test_metrics_at_05,
        "test_host_metrics": test_host_metrics,
        "calibrated_threshold": calibrated_threshold,
        "target_fpr": float(target_fpr),
        "achieved_calibration_fpr": threshold_calibration_metrics["false_positive_rate"],
        "achieved_test_fpr": test_metrics["false_positive_rate"],
        "threshold_calibration_metrics": threshold_calibration_metrics,
        "calibration_host_metrics": cal_host_metrics,
        "directionality_caveat": (
            "The source NetFlow v3 archive contains both-direction fields. This experiment excludes "
            "reverse-direction fields and absolute timestamps before modeling, and isolates temporal "
            "windows per source_host_id within each split, but cannot prove physical one-way collection."
        ),
    }

    if preprocessor is not None:
        prep_dict = preprocessor.to_dict()
        results["preprocessing_summary"] = {
            "ablated_features": prep_dict["ablated_features"],
            "continuous_feature_count": len(prep_dict["continuous_features"]),
            "categorical_vocab_sizes": {
                spec["column"]: len(spec["tokens"]) for spec in prep_dict["categorical_specs"]
            },
            "encoded_dim": prep_dict["encoded_dim"],
        }
        scaler_mean_list = preprocessor.scaler_mean.tolist()
        scaler_scale_list = preprocessor.scaler_scale.tolist()
    else:
        assert scaler is not None
        scaler_mean_list = scaler.mean_.tolist()
        scaler_scale_list = scaler.scale_.tolist()

    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    ckpt_payload = {
        "model": model.state_dict(),
        "config": architecture_config,
        "feature_columns": feature_columns,
        "scaler_mean": scaler_mean_list,
        "scaler_scale": scaler_scale_list,
        "results": results,
    }
    if preprocessor is not None:
        ckpt_payload["preprocessing"] = preprocessor.to_dict()

    torch.save(ckpt_payload, out / "model.pt")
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
    parser.add_argument("--feature-contract", default=NFV3_FEATURE_CONTRACT_VERSION)
    parser.add_argument("--min-counts-json", default=None)
    args = parser.parse_args()

    min_counts = json.loads(args.min_counts_json) if args.min_counts_json else None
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
        feature_contract=args.feature_contract,
        min_counts=min_counts,
    )
    print(json.dumps({"status": "complete", "test_metrics": results["test_metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
