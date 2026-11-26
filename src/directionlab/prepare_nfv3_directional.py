"""Prepare NetFlow v3 using only source-to-destination directional features.

The source archive includes both directions. This script excludes IN/OUT,
DST_TO_SRC, server-side, cumulative bidirectional fields, and absolute
timestamp columns (FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS) from model
inputs. Timestamps are retained only as ordering and evaluation metadata.
Splits are source-host held out by deterministic source-address hashing and
chronologically sorted per source_host_id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from directionlab.sequences import (
    NFV3_MODEL_FEATURES,
    PROHIBITED_TIMESTAMP_FEATURES,
    order_streams_chronologically,
)

MODEL_FEATURES = list(NFV3_MODEL_FEATURES)
METADATA_TIMESTAMPS = list(PROHIBITED_TIMESTAMP_FEATURES)
# Kept for reference compatibility; excludes absolute timestamps from modeling.
FEATURES = MODEL_FEATURES


def bucket(address: object) -> int:
    return int(hashlib.sha256(str(address).encode()).hexdigest()[:8], 16) % 10


def host_id(address: object) -> str:
    return hashlib.sha256(str(address).encode()).hexdigest()[:16]


def clean_label(value: object) -> str:
    return "BENIGN" if str(value).strip().lower() == "benign" else str(value).strip()


def prepare_nfv3_directional(
    input_path: str | Path,
    output_dir: str | Path,
    chunksize: int = 100_000,
) -> dict:
    input_path = Path(input_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    writers = {}
    split_names = ("train", "calibration", "test")
    counts = {name: 0 for name in split_names}
    dropped_invalid = {name: 0 for name in split_names}
    label_counts: dict[str, dict[str, int]] = {name: {} for name in split_names}

    usecols = ["IPV4_SRC_ADDR", "Label", "Attack"] + MODEL_FEATURES + METADATA_TIMESTAMPS
    attack_hosts_set: set[str] = set()
    for chunk in pd.read_csv(
        input_path,
        usecols=["IPV4_SRC_ADDR", "Attack"],
        chunksize=max(chunksize, 10_000),
        low_memory=False,
    ):
        attack_mask = chunk["Attack"].astype(str).str.strip().str.lower() != "benign"
        attack_hosts_set.update(chunk.loc[attack_mask, "IPV4_SRC_ADDR"].astype(str).unique())

    attack_hosts = sorted(attack_hosts_set)
    if len(attack_hosts) < 3:
        raise ValueError(f"Need at least three attack-bearing source hosts, found {len(attack_hosts)}")

    host_assignment = {
        host: (
            "train"
            if index < len(attack_hosts) - 2
            else "calibration"
            if index == len(attack_hosts) - 2
            else "test"
        )
        for index, host in enumerate(attack_hosts)
    }

    out_columns = (
        MODEL_FEATURES
        + METADATA_TIMESTAMPS
        + ["Label", "label_binary", "source_file", "source_host_group", "source_host_id"]
    )

    try:
        for chunk in pd.read_csv(input_path, usecols=usecols, chunksize=chunksize, low_memory=False):
            chunk["Label"] = chunk["Attack"].map(clean_label)
            groups = chunk["IPV4_SRC_ADDR"].astype(str).map(
                lambda host: host_assignment.get(host, f"benign_{bucket(host)}")
            )
            chunk["label_binary"] = (chunk["Label"] != "BENIGN").astype(np.int8)
            chunk["source_host_group"] = groups.astype(str)
            chunk["source_host_id"] = chunk["IPV4_SRC_ADDR"].map(host_id)
            chunk["source_file"] = input_path.name

            train_mask = groups.eq("train") | groups.isin([f"benign_{i}" for i in range(7)])
            cal_mask = groups.eq("calibration") | groups.eq("benign_7")
            test_mask = groups.eq("test") | groups.isin(["benign_8", "benign_9"])

            for name, mask in (("train", train_mask), ("calibration", cal_mask), ("test", test_mask)):
                part = chunk.loc[mask, out_columns].copy()
                if part.empty:
                    continue

                for col in MODEL_FEATURES:
                    part[col] = (
                        pd.to_numeric(part[col], errors="coerce")
                        .replace([np.inf, -np.inf], np.nan)
                        .fillna(0.0)
                        .clip(lower=0)
                    )

                # Parse timestamps explicitly without zero-filling missing values.
                start_ts = pd.to_numeric(part["FLOW_START_MILLISECONDS"], errors="coerce")
                valid_ts = np.isfinite(start_ts) & (start_ts >= 0)
                bad_count = int((~valid_ts).sum())
                if bad_count:
                    dropped_invalid[name] += bad_count
                    part = part.loc[valid_ts].copy()
                    if part.empty:
                        continue
                part["FLOW_START_MILLISECONDS"] = pd.to_numeric(part["FLOW_START_MILLISECONDS"], errors="coerce")

                if "FLOW_END_MILLISECONDS" in part.columns:
                    end_ts = pd.to_numeric(part["FLOW_END_MILLISECONDS"], errors="coerce")
                    part["FLOW_END_MILLISECONDS"] = end_ts.where(np.isfinite(end_ts) & (end_ts >= 0), np.nan)

                if name not in writers:
                    writers[name] = (output / f"{name}.csv").open("w", encoding="utf-8", newline="")
                    part.to_csv(writers[name], index=False)
                else:
                    part.to_csv(writers[name], index=False, header=False)
    finally:
        for handle in writers.values():
            handle.close()

    # Enforce strict per-host chronological ordering within every output split.
    for name in split_names:
        split_path = output / f"{name}.csv"
        if not split_path.exists():
            raise ValueError(f"Partition {name!r} produced zero valid rows.")
        df = pd.read_csv(split_path, low_memory=False)
        ordered, _, _, order_report = order_streams_chronologically(
            df,
            host_col="source_host_id",
            time_col="FLOW_START_MILLISECONDS",
            end_time_col="FLOW_END_MILLISECONDS",
            require_host_col=True,
            drop_invalid_timestamps=True,
        )
        dropped_invalid[name] += order_report.dropped_invalid_timestamps
        ordered.to_csv(split_path, index=False)
        counts[name] = len(ordered)
        label_counts[name] = {str(k): int(v) for k, v in ordered["Label"].value_counts().items()}

    summary = {
        name: {
            "rows": counts[name],
            "dropped_invalid_timestamps": dropped_invalid[name],
            "attack_rate": (
                sum(v for k, v in label_counts[name].items() if k != "BENIGN") / max(counts[name], 1)
            ),
            "labels": label_counts[name],
        }
        for name in split_names
    }
    manifest = {
        "policy": (
            "source-host-held-out by SHA-256 source-address bucket; "
            "train buckets 0-6 + train attack hosts, calibration bucket 7 + 1 attack host, "
            "test buckets 8-9 + 1 attack host"
        ),
        "features": MODEL_FEATURES,
        "feature_count": len(MODEL_FEATURES),
        "timestamp_metadata_columns": METADATA_TIMESTAMPS,
        "chronological_ordering": "sorted within each split by (source_host_id, FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS)",
        "excluded": (
            "source/destination identifiers, all IN/OUT fields, DST_TO_SRC fields, "
            "server-side fields, cumulative TCP flags, labels, and absolute timestamps "
            "(FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS retained as ordering/audit metadata only)"
        ),
        "summary": summary,
        "directionality_caveat": (
            "The raw source includes both directions. This experiment excludes reverse-direction "
            "features before modeling but cannot prove one-way collection provenance."
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"status": "ok", "output": str(output), "summary": summary, "feature_count": len(MODEL_FEATURES)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/processed/nfv3_directional")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()
    result = prepare_nfv3_directional(args.input, args.output, chunksize=args.chunksize)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
