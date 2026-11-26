"""Materialize full host-held-out folds from prepared NetFlow v3 data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from directionlab.sequences import (
    NFV3_MODEL_FEATURES,
    PROHIBITED_TIMESTAMP_FEATURES,
    order_streams_chronologically,
)


def assign(frame: pd.DataFrame, fold: dict[str, object]) -> pd.Series:
    host = frame["source_host_id"].astype(str)
    group = frame["source_host_group"].astype(str)
    output = pd.Series("drop", index=frame.index, dtype="string")
    output.loc[host.isin(set(fold["train_attack_hosts"]))] = "train"
    output.loc[host == str(fold["calibration_attack_host"])] = "calibration"
    output.loc[host == str(fold["test_attack_host"])] = "test"
    output.loc[group.isin(set(fold["train_benign_groups"]))] = "train"
    output.loc[group.isin(set(fold["calibration_benign_groups"]))] = "calibration"
    output.loc[group.isin(set(fold["test_benign_groups"]))] = "test"
    return output


def materialize(
    data_root: Path,
    output_root: Path,
    fold: dict[str, object],
    number: int,
    chunksize: int = 100_000,
) -> dict[str, object]:
    destination = output_root / f"fold_{number:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    for path in destination.glob("*.csv"):
        path.unlink()

    writers: dict[str, object] = {}
    split_names = ("train", "calibration", "test")
    rows = {name: 0 for name in split_names}
    attacks = {name: 0 for name in split_names}
    dropped_invalid = {name: 0 for name in split_names}
    hosts_by_split: dict[str, set[str]] = {name: set() for name in split_names}

    try:
        for source in (data_root / "train.csv", data_root / "calibration.csv", data_root / "test.csv"):
            for chunk in pd.read_csv(source, chunksize=chunksize, low_memory=False):
                required = {"source_host_id", "source_host_group", "label_binary", "FLOW_START_MILLISECONDS"}
                missing = required.difference(chunk.columns)
                if missing:
                    raise ValueError(f"{source} missing columns: {sorted(missing)}")
                assignment = assign(chunk, fold)
                for name in split_names:
                    part = chunk.loc[assignment == name]
                    if part.empty:
                        continue
                    path = destination / f"{name}.csv"
                    if name not in writers:
                        writers[name] = path.open("w", encoding="utf-8", newline="")
                        part.to_csv(writers[name], index=False)
                    else:
                        part.to_csv(writers[name], index=False, header=False)
    finally:
        for handle in writers.values():
            handle.close()

    # Sort each materialized split chronologically within each source_host_id
    # and explicitly drop any invalid/missing timestamps.
    for name in split_names:
        split_path = destination / f"{name}.csv"
        if not split_path.exists():
            raise ValueError(f"Fold {number:02d} split {name!r} received zero rows.")
        df = pd.read_csv(split_path, low_memory=False)
        ordered, _, _, order_report = order_streams_chronologically(
            df,
            host_col="source_host_id",
            time_col="FLOW_START_MILLISECONDS",
            end_time_col="FLOW_END_MILLISECONDS",
            require_host_col=True,
            drop_invalid_timestamps=True,
        )
        ordered.to_csv(split_path, index=False)
        rows[name] = len(ordered)
        attacks[name] = int(ordered["label_binary"].sum())
        dropped_invalid[name] = order_report.dropped_invalid_timestamps
        hosts_by_split[name] = set(ordered["source_host_id"].astype(str).unique())

    # Verify zero host overlap across train, calibration, and test splits.
    overlap_tc = hosts_by_split["train"] & hosts_by_split["calibration"]
    overlap_tt = hosts_by_split["train"] & hosts_by_split["test"]
    overlap_ct = hosts_by_split["calibration"] & hosts_by_split["test"]
    if overlap_tc or overlap_tt or overlap_ct:
        raise ValueError(
            f"Fold {number:02d} has cross-split host leakage: "
            f"train∩cal={sorted(overlap_tc)}, train∩test={sorted(overlap_tt)}, cal∩test={sorted(overlap_ct)}"
        )

    summary = {
        name: {
            "rows": rows[name],
            "attacks": attacks[name],
            "attack_rate": attacks[name] / max(rows[name], 1),
            "hosts": len(hosts_by_split[name]),
            "dropped_invalid_timestamps": dropped_invalid[name],
        }
        for name in split_names
    }
    manifest = {
        "fold_number": number,
        "fold": fold,
        "summary": summary,
        "model_features": list(NFV3_MODEL_FEATURES),
        "feature_count": len(NFV3_MODEL_FEATURES),
        "excluded_model_features": list(PROHIBITED_TIMESTAMP_FEATURES),
        "chronological_order": "sorted within each split by (source_host_id, FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS)",
        "policy": "attack hosts and benign source-host groups are both held out by fold",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/processed/nfv3_directional")
    parser.add_argument("--plan", default="reports/nfv3_full_host_folds.json")
    parser.add_argument("--output-root", default="data/processed/nfv3_full_host_folds")
    parser.add_argument("--fold", type=int, default=0, help="1-based fold number; 0 materializes all")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    folds = plan["folds"]
    if args.fold < 0 or args.fold > len(folds):
        raise ValueError(f"--fold must be between 0 and {len(folds)}")
    selected = enumerate(folds, 1) if args.fold == 0 else [(args.fold, folds[args.fold - 1])]
    for number, fold in selected:
        result = materialize(Path(args.data_root), Path(args.output_root), fold, number, args.chunksize)
        print(json.dumps({"status": "ok", "fold": number, "summary": result["summary"]}, sort_keys=True))


if __name__ == "__main__":
    main()
