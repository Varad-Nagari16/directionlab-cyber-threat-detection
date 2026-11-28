"""Chronological stream ordering and host-isolated causal sequence windows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

NFV3_FEATURE_CONTRACT_VERSION = "2.0.0-nfv3-27f"

# Absolute wall-clock timestamps may be retained in CSVs as ordering/audit
# metadata, but must never be passed into scalers or neural models.
PROHIBITED_TIMESTAMP_FEATURES = (
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
)

# Legitimate 27 direction-masked NFv3 model features (excludes absolute timestamps).
NFV3_MODEL_FEATURES = [
    "PROTOCOL",
    "L7_PROTO",
    "FLOW_DURATION_MILLISECONDS",
    "MIN_TTL",
    "MAX_TTL",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
]

# Experimental 3.x feature contracts (2.0.0-nfv3-27f remains the immutable baseline).
NFV3_EXPERIMENTAL_CONTRACTS: dict[str, dict[str, object]] = {
    "2.0.0-nfv3-27f": {
        "raw_features": list(NFV3_MODEL_FEATURES),
        "categorical_columns": (),
        "ablated_features": [],
        "mask_icmp_by_protocol": False,
    },
    "3.0.0-nfv3-cat-v1": {
        "raw_features": list(NFV3_MODEL_FEATURES),
        "categorical_columns": (
            "PROTOCOL",
            "L7_PROTO",
            "FTP_COMMAND_RET_CODE",
            "DNS_QUERY_TYPE",
        ),
        "ablated_features": [],
        "mask_icmp_by_protocol": False,
    },
    "3.1.0-nfv3-cat-no-dnsid": {
        "raw_features": [c for c in NFV3_MODEL_FEATURES if c != "DNS_QUERY_ID"],
        "categorical_columns": (
            "PROTOCOL",
            "L7_PROTO",
            "FTP_COMMAND_RET_CODE",
            "DNS_QUERY_TYPE",
        ),
        "ablated_features": ["DNS_QUERY_ID"],
        "mask_icmp_by_protocol": False,
    },
    "3.2.0-nfv3-cat-icmp-ipv4-only": {
        "raw_features": [c for c in NFV3_MODEL_FEATURES if c not in {"DNS_QUERY_ID", "ICMP_TYPE"}],
        "categorical_columns": (
            "PROTOCOL",
            "L7_PROTO",
            "FTP_COMMAND_RET_CODE",
            "DNS_QUERY_TYPE",
        ),
        "ablated_features": ["DNS_QUERY_ID", "ICMP_TYPE"],
        "mask_icmp_by_protocol": False,
    },
    "3.2.1-nfv3-cat-icmp-masked": {
        "raw_features": [c for c in NFV3_MODEL_FEATURES if c not in {"DNS_QUERY_ID", "ICMP_TYPE"}],
        "categorical_columns": (
            "PROTOCOL",
            "L7_PROTO",
            "FTP_COMMAND_RET_CODE",
            "DNS_QUERY_TYPE",
            "ICMP_IPV4_TYPE",
        ),
        "ablated_features": ["DNS_QUERY_ID", "ICMP_TYPE"],
        "mask_icmp_by_protocol": True,
    },
    "3.2.2-nfv3-cat-no-icmp": {
        "raw_features": [
            c for c in NFV3_MODEL_FEATURES if c not in {"DNS_QUERY_ID", "ICMP_TYPE", "ICMP_IPV4_TYPE"}
        ],
        "categorical_columns": (
            "PROTOCOL",
            "L7_PROTO",
            "FTP_COMMAND_RET_CODE",
            "DNS_QUERY_TYPE",
        ),
        "ablated_features": ["DNS_QUERY_ID", "ICMP_TYPE", "ICMP_IPV4_TYPE"],
        "mask_icmp_by_protocol": False,
    },
}


def get_contract_spec(contract_version: str) -> dict[str, object]:
    """Return the immutable spec dictionary for a supported NFv3 contract."""
    if contract_version not in NFV3_EXPERIMENTAL_CONTRACTS:
        supported = ", ".join(sorted(NFV3_EXPERIMENTAL_CONTRACTS))
        raise ValueError(
            f"Unsupported NFv3 feature contract {contract_version!r}; expected one of: {supported}."
        )
    return NFV3_EXPERIMENTAL_CONTRACTS[contract_version]


def get_contract_required_features(contract_version: str) -> list[str]:
    """Return raw required CSV features for a baseline or experimental NFv3 contract."""
    return list(get_contract_spec(contract_version)["raw_features"])  # type: ignore[arg-type]


def is_experimental_categorical_contract(contract_version: str) -> bool:
    """Return True if the contract uses 3.x categorical feature encoding."""
    return contract_version != NFV3_FEATURE_CONTRACT_VERSION and contract_version in NFV3_EXPERIMENTAL_CONTRACTS


def normalize_column_name(name: object) -> str:
    """Normalize a column header consistently for schema matching."""
    text = str(name).strip().replace("\ufeff", "").lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


def check_no_duplicate_normalized_headers(columns: Sequence[object]) -> dict[str, str]:
    """Build normalized->raw header map, failing on ambiguous collisions."""
    mapping: dict[str, str] = {}
    duplicates: list[str] = []
    for raw in columns:
        raw_str = str(raw)
        norm = normalize_column_name(raw_str)
        if not norm:
            continue
        if norm in mapping:
            duplicates.append(norm)
        else:
            mapping[norm] = raw_str
    if duplicates:
        raise ValueError(
            f"Ambiguous duplicate column headers after normalization: {sorted(set(duplicates))}"
        )
    return mapping


def resolve_canonical_columns(
    columns: Sequence[object],
    required_features: Sequence[str] = NFV3_MODEL_FEATURES,
    *,
    optional_metadata: Sequence[str] = (),
) -> tuple[dict[str, str], list[str]]:
    """Map raw CSV headers to canonical column names.

    Rejects missing required features and ambiguous duplicate normalized headers,
    while ignoring unrelated extra columns. Returns ``(canonical_to_raw, ignored_raw)``.
    """
    norm_to_raw = check_no_duplicate_normalized_headers(columns)
    canonical_to_raw: dict[str, str] = {}
    missing: list[str] = []
    used_raw: set[str] = set()

    for canonical in required_features:
        norm = normalize_column_name(canonical)
        if norm not in norm_to_raw:
            missing.append(canonical)
        else:
            raw_col = norm_to_raw[norm]
            canonical_to_raw[canonical] = raw_col
            used_raw.add(raw_col)

    if missing:
        raise ValueError("Missing required model features: " + ", ".join(missing))

    for meta in optional_metadata:
        norm = normalize_column_name(meta)
        if norm in norm_to_raw:
            raw_col = norm_to_raw[norm]
            canonical_to_raw[meta] = raw_col
            used_raw.add(raw_col)

    ignored = [str(col) for col in columns if str(col) not in used_raw]
    return canonical_to_raw, ignored


@dataclass(frozen=True)
class OrderingReport:
    input_rows: int
    output_rows: int
    dropped_invalid_timestamps: int
    invalid_timestamp_rows: int
    missing_host_rows: int
    stream_count: int
    stream_column: str
    used_single_record_fallback: bool
    host_isolated_temporal: bool
    inference_mode: str


def assert_no_timestamp_leakage(feature_columns: Sequence[str]) -> None:
    """Fail closed if any prohibited absolute timestamp column is a model feature."""
    prohibited = {name.lower() for name in PROHIBITED_TIMESTAMP_FEATURES}
    found = [col for col in feature_columns if str(col).strip().lower() in prohibited]
    if found:
        raise ValueError(
            f"Absolute timestamp columns are prohibited as model inputs: {found}"
        )


def order_streams_chronologically(
    frame: pd.DataFrame,
    *,
    host_col: str = "source_host_id",
    time_col: str = "FLOW_START_MILLISECONDS",
    end_time_col: str = "FLOW_END_MILLISECONDS",
    require_host_col: bool = True,
    drop_invalid_timestamps: bool = True,
    tie_break_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, OrderingReport]:
    """Order flow records chronologically within each independent host stream.

    Returns ``(ordered_frame, stream_ids, original_positions, report)`` where
    ``stream_ids`` gives the isolated stream identifier per row of
    ``ordered_frame`` and ``original_positions`` maps each row in
    ``ordered_frame`` back to its positional index (``0..len(frame)-1``) in
    the input ``frame``.

    When ``require_host_col=False`` and ``host_col`` is absent (or missing on
    specific rows), records without a valid host identity are NEVER merged into
    a shared pseudo-stream. Instead, each such record receives an independent
    singleton stream ID (``__single_record_no_host_<orig_pos>``) so no history
    is borrowed from unrelated records.
    """
    if time_col not in frame.columns:
        raise ValueError(f"Missing required timestamp column {time_col!r} for chronological ordering.")

    work = frame.copy()
    work["__orig_pos"] = np.arange(len(work), dtype=np.int64)

    has_host_col = host_col in work.columns
    missing_host_rows = 0
    used_single_record_fallback = False

    if has_host_col:
        host_series = work[host_col].astype("string").str.strip()
        missing_host_mask = host_series.isna() | (host_series == "")
        missing_host_rows = int(missing_host_mask.sum())
        if missing_host_rows > 0:
            if require_host_col:
                raise ValueError(f"Found {missing_host_rows} rows with missing {host_col!r}.")
            used_single_record_fallback = True
            stream_vals = host_series.astype(object).to_numpy(copy=True)
            orig_pos_arr = work["__orig_pos"].to_numpy()
            for idx in np.flatnonzero(missing_host_mask.to_numpy()):
                stream_vals[idx] = f"__single_record_no_host_{orig_pos_arr[idx]}"
            work["__stream_id"] = pd.Series(stream_vals, index=work.index, dtype=object)
        else:
            work["__stream_id"] = host_series.astype(str)
    else:
        if require_host_col:
            raise ValueError(
                f"Missing required stream identifier {host_col!r}; "
                "refusing to mix hosts into a single temporal stream."
            )
        used_single_record_fallback = True
        missing_host_rows = len(work)
        work["__stream_id"] = "__single_record_no_host_" + work["__orig_pos"].astype(str)

    start_ts = pd.to_numeric(work[time_col], errors="coerce")
    invalid_mask = start_ts.isna() | (~np.isfinite(start_ts)) | (start_ts < 0)
    invalid_count = int(invalid_mask.sum())

    if drop_invalid_timestamps:
        if invalid_count:
            work = work.loc[~invalid_mask].copy()
            start_ts = start_ts.loc[~invalid_mask]
        if work.empty:
            raise ValueError(f"No rows with valid non-negative {time_col!r} remain.")
        dropped_count = invalid_count
        work["__sort_start"] = start_ts.to_numpy(dtype=np.float64)
    else:
        dropped_count = 0
        # Isolate invalid-timestamp rows into singleton streams so they cannot
        # enter any valid host's history window while preserving row alignment.
        if invalid_count:
            work.loc[invalid_mask, "__stream_id"] = (
                "__invalid_ts_" + work.loc[invalid_mask, "__orig_pos"].astype(str)
            )
        work["__sort_start"] = np.where(
            invalid_mask.to_numpy(),
            np.inf,
            start_ts.to_numpy(dtype=np.float64),
        )

    if end_time_col in work.columns:
        end_ts = pd.to_numeric(work[end_time_col], errors="coerce")
        end_valid = np.isfinite(end_ts) & (end_ts >= 0)
        work["__sort_end"] = np.where(end_valid.to_numpy(), end_ts.to_numpy(dtype=np.float64), np.inf)
    else:
        work["__sort_end"] = 0.0

    # Rows in singleton fallback (no host identity) keep deterministic order or
    # sort individually without borrowing history from any other record.
    sort_cols = ["__stream_id", "__sort_start", "__sort_end"]

    # Deterministic, label-free tie-breaking ensures identical chronological order
    # even if CSV rows are arbitrarily shuffled and timestamps collide.
    extra_tie_cols = list(tie_break_columns) if tie_break_columns is not None else [
        col for col in NFV3_MODEL_FEATURES if col in work.columns
    ]
    for idx, col in enumerate(extra_tie_cols):
        tie_name = f"__tie_{idx}"
        work[tie_name] = pd.to_numeric(work[col], errors="coerce").fillna(0.0)
        sort_cols.append(tie_name)

    work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    orig_positions = work["__orig_pos"].to_numpy(dtype=np.int64)
    stream_ids = work["__stream_id"].to_numpy(dtype=object)
    stream_count = int(pd.Series(stream_ids).nunique())

    helper_cols = [c for c in work.columns if c.startswith("__")]
    ordered = work.drop(columns=helper_cols)

    host_isolated_temporal = bool(
        has_host_col and missing_host_rows == 0 and (drop_invalid_timestamps or invalid_count == 0)
    )
    if not has_host_col:
        inference_mode = "single_record_fallback_no_host_id"
    elif used_single_record_fallback:
        inference_mode = "mixed_host_isolated_and_single_record_missing_host"
    elif not drop_invalid_timestamps and invalid_count > 0:
        inference_mode = "host_isolated_with_invalid_timestamp_singletons"
    else:
        inference_mode = "host_isolated_temporal"

    report = OrderingReport(
        input_rows=int(len(frame)),
        output_rows=int(len(ordered)),
        dropped_invalid_timestamps=dropped_count,
        invalid_timestamp_rows=invalid_count,
        missing_host_rows=missing_host_rows,
        stream_count=stream_count,
        stream_column=host_col if has_host_col and missing_host_rows == 0 else "single_record_fallback",
        used_single_record_fallback=used_single_record_fallback,
        host_isolated_temporal=host_isolated_temporal,
        inference_mode=inference_mode,
    )
    return ordered, stream_ids, orig_positions, report


class HostCausalSequenceDataset(Dataset):
    """Causal history windows strictly isolated per stream/host and split.

    For row ``i`` belonging to stream ``s`` at within-stream chronological step
    ``p``, the window contains at most ``history`` rows from stream ``s`` ending
    at step ``p`` (``[max(0, p - history + 1) : p + 1]``). When fewer than
    ``history`` prior rows exist for that stream, the left side of the window is
    zero-padded. Rows from other hosts or partitions never enter the window.
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        stream_ids: Sequence[object] | np.ndarray,
        history: int = 32,
        timestamps: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        self.x = np.array(x, dtype=np.float32, copy=True)
        self.y = np.array(y, dtype=np.float32, copy=True)
        if self.x.ndim != 2:
            raise ValueError("x must be a 2D array [rows, features]")
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have equal length")
        if len(stream_ids) != len(self.x):
            raise ValueError("stream_ids and x must have equal length")
        if history < 1:
            raise ValueError("history must be positive")

        self.history = int(history)
        self.stream_ids = np.asarray([str(s) for s in stream_ids], dtype=object)

        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=np.float64)
            if len(ts) != len(self.x):
                raise ValueError("timestamps and x must have equal length")
            self.timestamps: np.ndarray | None = ts
        else:
            self.timestamps = None

        # Precompute per-stream index arrays so windows are isolated even if
        # rows of different hosts are interleaved, and verify monotonic order.
        stream_positions: dict[str, list[int]] = {}
        row_stream_pos = np.empty(len(self.x), dtype=np.int64)
        for idx, sid in enumerate(self.stream_ids):
            pos_list = stream_positions.setdefault(sid, [])
            if self.timestamps is not None:
                cur_t = self.timestamps[idx]
                if pos_list:
                    prev_idx = pos_list[-1]
                    prev_t = self.timestamps[prev_idx]
                    if not (np.isfinite(cur_t) and cur_t >= 0) or not (np.isfinite(prev_t) and prev_t >= 0):
                        raise ValueError(
                            f"Multi-row stream {sid!r} contains invalid/missing timestamp at row {idx}"
                        )
                    if cur_t < prev_t:
                        raise ValueError(
                            f"Timestamps are not non-decreasing within stream {sid!r}: "
                            f"{cur_t} < {prev_t} at row {idx}"
                        )
            row_stream_pos[idx] = len(pos_list)
            pos_list.append(idx)

        self._stream_arrays: dict[str, np.ndarray] = {
            sid: np.asarray(idxs, dtype=np.int64) for sid, idxs in stream_positions.items()
        }
        self._row_stream_pos = row_stream_pos

    def __len__(self) -> int:
        return len(self.x)

    def window_indices(self, index: int) -> np.ndarray:
        """Return the exact row indices included in the causal window for ``index``."""
        sid = self.stream_ids[index]
        pos = int(self._row_stream_pos[index])
        start_pos = max(0, pos - self.history + 1)
        return self._stream_arrays[sid][start_pos : pos + 1]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = self.window_indices(index)
        sequence = np.zeros((self.history, self.x.shape[1]), dtype=np.float32)
        chunk = self.x[indices]
        sequence[-len(chunk) :] = chunk
        current = self.x[index]
        return (
            torch.from_numpy(current),
            torch.from_numpy(sequence),
            torch.tensor(self.y[index]),
        )
