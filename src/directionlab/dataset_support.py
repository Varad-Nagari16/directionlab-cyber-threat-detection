"""Dataset schema detection and validation helpers."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from directionlab.sequences import (
    NFV3_EXPERIMENTAL_CONTRACTS,
    NFV3_FEATURE_CONTRACT_VERSION,
    NFV3_MODEL_FEATURES,
    PROHIBITED_TIMESTAMP_FEATURES,
    check_no_duplicate_normalized_headers,
    get_contract_required_features,
    normalize_column_name,
)

# Canonical 27 model features required by the current NF-UNSW-NB15-v3 contract.
NFV3_REQUIRED_FEATURES = list(NFV3_MODEL_FEATURES)
NFV3_TIMESTAMP_METADATA = list(PROHIBITED_TIMESTAMP_FEATURES)

UGR16_SIGNATURE_COLUMNS = {
    normalize_column_name("Row"),
    normalize_column_name("srcip_private"),
    normalize_column_name("dport_http"),
    normalize_column_name("protocol_tcp"),
}


def normalize_column(name: str) -> str:
    """Normalize a column name for comparisons."""
    return normalize_column_name(name)


def read_csv_columns(csv_path: str | Path) -> list[str]:
    """Read the CSV header without loading the entire dataset."""
    path = Path(csv_path)

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    with path.open(
        "r",
        encoding="utf-8-sig",
        errors="strict",
        newline="",
    ) as file:
        sample = file.read(65536)
        if not sample.strip():
            raise ValueError("The CSV file is empty.")
        file.seek(0)

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|",
            )
        except csv.Error:
            dialect = csv.excel

        reader = csv.reader(file, dialect)

        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("The CSV file is empty.")

    columns = [column.strip() for column in header]

    if not columns or all(not column for column in columns):
        raise ValueError(
            "Could not find a valid header row in the CSV."
        )

    if any(not column for column in columns):
        raise ValueError("CSV header contains empty column names.")

    return columns


def detect_dataset(columns: list[str]) -> dict:
    """Guess a dataset family from column names and validate NFv3 contract compatibility."""
    norm_to_raw = check_no_duplicate_normalized_headers(columns)
    normalized = set(norm_to_raw.keys())

    required = {normalize_column(feature) for feature in NFV3_REQUIRED_FEATURES}
    nfv3_matches = len(required & normalized)
    missing_nfv3 = sorted(
        feature for feature in NFV3_REQUIRED_FEATURES if normalize_column(feature) not in normalized
    )

    has_nfv3_start_ts = normalize_column("FLOW_START_MILLISECONDS") in normalized
    has_nfv3_end_ts = normalize_column("FLOW_END_MILLISECONDS") in normalized
    has_source_host_id = normalize_column("source_host_id") in normalized

    if not missing_nfv3:
        dataset = "NF-UNSW-NB15-v3"
        confidence = "27-feature canonical NFv3 contract match"

    # Common CICFlowMeter columns.
    elif {
        "flow_duration",
        "total_fwd_packets",
        "total_backward_packets",
    }.issubset(normalized):
        dataset = "CIC-IDS2017 / CIC-IDS2018"
        confidence = "likely CICFlowMeter format"

    # Common original UNSW-NB15 fields.
    elif {
        "srcip",
        "dstip",
        "sport",
        "dport",
        "proto",
    }.issubset(normalized):
        dataset = "UNSW-NB15"
        confidence = "likely UNSW-NB15 format"

    # Require the full UGR16 header signature rather than a single column.
    elif UGR16_SIGNATURE_COLUMNS.issubset(normalized):
        dataset = "UGR16 / one-hot encoded flow data"
        confidence = "UGR16 schema signature matched"

    else:
        dataset = "Unknown / custom CSV"
        confidence = "no known schema matched"

    compatible_contracts = [
        version
        for version in NFV3_EXPERIMENTAL_CONTRACTS
        if {normalize_column(f) for f in get_contract_required_features(version)}.issubset(normalized)
    ]

    return {
        "detected_dataset": dataset,
        "detection_basis": confidence,
        "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
        "compatible_contracts": compatible_contracts,
        "column_count": len(columns),
        "nfv3_feature_matches": nfv3_matches,
        "nfv3_required_feature_count": len(required),
        "compatible_with_current_nfv3_schema": not missing_nfv3,
        "missing_nfv3_features": missing_nfv3,
        "has_nfv3_timestamps": has_nfv3_start_ts,
        "has_nfv3_end_timestamp": has_nfv3_end_ts,
        "has_source_host_id": has_source_host_id,
        "columns": columns,
    }


def inspect_csv(csv_path: str | Path) -> dict:
    """Inspect a CSV and return its dataset/schema report."""
    columns = read_csv_columns(csv_path)
    return detect_dataset(columns)


def inspect_csv_for_contract(csv_path: str | Path, contract_version: str = NFV3_FEATURE_CONTRACT_VERSION) -> dict:
    """Inspect CSV compatibility against a specific baseline or experimental NFv3 contract."""
    columns = read_csv_columns(csv_path)
    report = detect_dataset(columns)
    required = get_contract_required_features(contract_version)
    normalized = {normalize_column(c) for c in columns}
    missing = sorted(f for f in required if normalize_column(f) not in normalized)
    report["target_contract_version"] = contract_version
    report["target_contract_compatible"] = not missing
    report["target_contract_missing_features"] = missing
    return report
