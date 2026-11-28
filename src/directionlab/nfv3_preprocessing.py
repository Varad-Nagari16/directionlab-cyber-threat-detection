"""Train-only categorical and continuous preprocessing for NFv3 3.x contracts.

Baseline ``2.0.0-nfv3-27f`` behavior stays completely separate and unchanged.
All categorical formatters operate on raw un-imputed CSV values prior to any
numeric zero-filling so missing values (<NA>), zero tokens ("0"), and unseen
in-domain values (<UNK>) remain semantically distinct.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import os
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from directionlab.sequences import (
    NFV3_FEATURE_CONTRACT_VERSION,
    assert_no_timestamp_leakage,
    get_contract_spec,
    resolve_canonical_columns,
)

NA_TOKEN = "<NA>"
UNK_TOKEN = "<UNK>"
SPECIAL_TOKENS = (NA_TOKEN, UNK_TOKEN)

_MISSING_TEXT = {"", "na", "nan", "none", "null", "inf", "-inf", "+inf", "infinity", "-infinity"}

DEFAULT_MIN_COUNTS: dict[str, int] = {
    "PROTOCOL": 10,
    "L7_PROTO": 50,
    "FTP_COMMAND_RET_CODE": 1,
    "DNS_QUERY_TYPE": 5,
    "ICMP_IPV4_TYPE": 1,
}


def _is_missing_raw(value: object) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, (float, np.floating)):
        return not math.isfinite(float(value))
    text = str(value).strip().lower()
    return text in _MISSING_TEXT


def _to_decimal(value: object) -> Decimal | None:
    if _is_missing_raw(value):
        return None
    if isinstance(value, (int, np.integer)):
        return Decimal(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return Decimal(str(fval))
    text = str(value).strip()
    try:
        dec = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite():
        return None
    return dec


def format_protocol_token(value: object) -> str:
    """Format raw PROTOCOL without collapsing valid IANA protocol 0 into <NA>."""
    if _is_missing_raw(value):
        return NA_TOKEN
    dec = _to_decimal(value)
    if dec is None:
        return NA_TOKEN
    if dec != dec.to_integral_value():
        return UNK_TOKEN
    ival = int(dec)
    if 0 <= ival <= 255:
        return str(ival)
    return UNK_TOKEN


def format_l7_proto_token(value: object) -> str:
    """Canonicalize raw L7_PROTO into an opaque atomic token.

    Uses Decimal directly on raw CSV strings without rounding to 6 decimals so
    no extra precision collisions are introduced during tokenization. Note that
    upstream CSV float serialization (e.g. "7.50" -> "7.5") is already
    irreversible on disk and cannot be recovered from numeric CSV inputs.
    """
    if _is_missing_raw(value):
        return NA_TOKEN
    dec = _to_decimal(value)
    if dec is None or dec < 0:
        return NA_TOKEN
    if dec == 0:
        return "0"
    if dec == dec.to_integral_value():
        return str(int(dec))
    text = format(dec.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_zero_na_positive_int_token(value: object) -> str:
    """Format FTP_COMMAND_RET_CODE or DNS_QUERY_TYPE (0 -> <NA>, pos int -> str)."""
    if _is_missing_raw(value):
        return NA_TOKEN
    dec = _to_decimal(value)
    if dec is None or dec < 0 or dec != dec.to_integral_value():
        return NA_TOKEN
    ival = int(dec)
    if ival == 0:
        return NA_TOKEN
    return str(ival)


def format_icmp_ipv4_type_masked_token(proto_value: object, icmp_value: object) -> str:
    """Preserve genuine ICMP type 0 only when PROTOCOL == 1 and raw ICMP is valid."""
    if format_protocol_token(proto_value) != "1":
        return NA_TOKEN
    if _is_missing_raw(icmp_value):
        return NA_TOKEN
    dec = _to_decimal(icmp_value)
    if dec is None or dec != dec.to_integral_value():
        return NA_TOKEN
    ival = int(dec)
    if 0 <= ival <= 255:
        return str(ival)
    return NA_TOKEN


def _sort_tokens_deterministically(column: str, tokens: Sequence[str]) -> list[str]:
    if column == "L7_PROTO":
        return sorted(tokens, key=lambda tok: Decimal(tok))
    return sorted(tokens, key=lambda tok: int(tok))


def _extract_column_tokens(frame: pd.DataFrame, column: str, *, protocol_mask: str | None) -> list[str]:
    if column not in frame.columns:
        raise ValueError(f"Missing required categorical input column {column!r}.")
    values = frame[column].tolist()
    if column == "PROTOCOL":
        return [format_protocol_token(v) for v in values]
    if column == "L7_PROTO":
        return [format_l7_proto_token(v) for v in values]
    if column in {"FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE"}:
        return [format_zero_na_positive_int_token(v) for v in values]
    if column == "ICMP_IPV4_TYPE" and protocol_mask == "PROTOCOL==1":
        if "PROTOCOL" not in frame.columns:
            raise ValueError("Masked ICMP_IPV4_TYPE encoding requires PROTOCOL column.")
        protos = frame["PROTOCOL"].tolist()
        return [format_icmp_ipv4_type_masked_token(p, v) for p, v in zip(protos, values)]
    raise ValueError(f"Unsupported categorical column specification: {column!r} (mask={protocol_mask!r}).")


@dataclass(frozen=True)
class CategoricalSpec:
    column: str
    formatter: str
    min_count: int
    zero_policy: str
    tokens: tuple[str, ...]
    protocol_mask: str | None = None

    def validate(self) -> None:
        if len(self.tokens) < 2 or tuple(self.tokens[-2:]) != SPECIAL_TOKENS:
            raise ValueError(
                f"Categorical vocabulary for {self.column!r} must end with fixed ['<NA>', '<UNK>'] order."
            )
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError(f"Categorical vocabulary for {self.column!r} contains duplicate tokens.")
        kept = list(self.tokens[:-2])
        try:
            expected_sorted = _sort_tokens_deterministically(self.column, kept)
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Categorical tokens for {self.column!r} are malformed: {exc}") from exc
        if kept != expected_sorted:
            raise ValueError(
                f"Categorical vocabulary for {self.column!r} is not deterministically sorted."
            )

    def to_dict(self) -> dict:
        return {
            "column": self.column,
            "formatter": self.formatter,
            "min_count": int(self.min_count),
            "zero_policy": self.zero_policy,
            "tokens": list(self.tokens),
            "protocol_mask": self.protocol_mask,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> CategoricalSpec:
        required = {"column", "formatter", "min_count", "zero_policy", "tokens"}
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(f"Categorical spec missing keys: {sorted(missing)}")
        spec = cls(
            column=str(payload["column"]),
            formatter=str(payload["formatter"]),
            min_count=int(payload["min_count"]),
            zero_policy=str(payload["zero_policy"]),
            tokens=tuple(str(t) for t in payload["tokens"]),
            protocol_mask=payload.get("protocol_mask"),
        )
        spec.validate()
        return spec


class FeaturePreprocessor:
    """Train-fitted preprocessor combining continuous scaling and categorical OHE."""

    def __init__(
        self,
        *,
        contract_version: str,
        raw_feature_columns: list[str],
        continuous_features: list[str],
        ablated_features: list[str],
        categorical_specs: list[CategoricalSpec],
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        encoded_feature_names: list[str],
        encoded_dim: int,
    ) -> None:
        assert_no_timestamp_leakage(raw_feature_columns)
        assert_no_timestamp_leakage(continuous_features)
        self.contract_version = contract_version
        self.raw_feature_columns = list(raw_feature_columns)
        self.continuous_features = list(continuous_features)
        self.ablated_features = list(ablated_features)
        self.categorical_specs = list(categorical_specs)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64)
        self.encoded_feature_names = list(encoded_feature_names)
        self.encoded_dim = int(encoded_dim)
        self._token_index_maps = [
            {tok: idx for idx, tok in enumerate(spec.tokens)} for spec in self.categorical_specs
        ]
        self.validate()

    def validate(self) -> None:
        if self.contract_version == NFV3_FEATURE_CONTRACT_VERSION:
            raise ValueError(
                f"Baseline contract {NFV3_FEATURE_CONTRACT_VERSION!r} does not use FeaturePreprocessor."
            )
        contract_spec = get_contract_spec(self.contract_version)
        expected_raw = list(contract_spec["raw_features"])  # type: ignore[arg-type]
        expected_cat = list(contract_spec["categorical_columns"])  # type: ignore[arg-type]
        expected_ablated = list(contract_spec["ablated_features"])  # type: ignore[arg-type]
        expected_mask_icmp = bool(contract_spec["mask_icmp_by_protocol"])
        expected_cont = [c for c in expected_raw if c not in expected_cat]

        if self.raw_feature_columns != expected_raw:
            raise ValueError(
                f"Preprocessor raw_feature_columns do not match contract {self.contract_version!r}."
            )
        actual_cat = [spec.column for spec in self.categorical_specs]
        if actual_cat != expected_cat:
            raise ValueError(
                f"Preprocessor categorical columns {actual_cat} do not match expected {expected_cat} "
                f"for contract {self.contract_version!r}."
            )
        if self.continuous_features != expected_cont:
            raise ValueError(
                f"Preprocessor continuous_features do not match contract {self.contract_version!r}."
            )
        if self.ablated_features != expected_ablated:
            raise ValueError(
                f"Preprocessor ablated_features do not match contract {self.contract_version!r}."
            )

        for spec in self.categorical_specs:
            spec.validate()
            if spec.column == "PROTOCOL":
                if spec.formatter != "iana_protocol_0_255" or spec.zero_policy != "valid_category_0" or spec.protocol_mask is not None:
                    raise ValueError(f"Invalid PROTOCOL preprocessing config for {self.contract_version!r}.")
            elif spec.column == "L7_PROTO":
                if spec.formatter != "decimal_opaque_token" or spec.zero_policy != "valid_category_0" or spec.protocol_mask is not None:
                    raise ValueError(f"Invalid L7_PROTO preprocessing config for {self.contract_version!r}.")
            elif spec.column in {"FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE"}:
                if spec.formatter != "positive_int_zero_na" or spec.zero_policy != "mapped_to_NA" or spec.protocol_mask is not None:
                    raise ValueError(f"Invalid {spec.column} preprocessing config for {self.contract_version!r}.")
            elif spec.column == "ICMP_IPV4_TYPE":
                if (
                    not expected_mask_icmp
                    or spec.formatter != "icmp_ipv4_masked_proto1"
                    or spec.zero_policy != "valid_category_0_when_PROTOCOL_1_else_NA"
                    or spec.protocol_mask != "PROTOCOL==1"
                ):
                    raise ValueError(
                        f"ICMP masking configuration mismatch for contract {self.contract_version!r}."
                    )

        if self.scaler_mean.shape != (len(self.continuous_features),) or not np.all(np.isfinite(self.scaler_mean)):
            raise ValueError("Preprocessor scaler_mean dimensions or values are invalid.")
        if self.scaler_scale.shape != (len(self.continuous_features),) or not np.all(np.isfinite(self.scaler_scale)):
            raise ValueError("Preprocessor scaler_scale dimensions or values are invalid.")
        expected_names = list(self.continuous_features)
        for spec in self.categorical_specs:
            expected_names.extend(f"{spec.column}__{tok}" for tok in spec.tokens)
        if self.encoded_feature_names != expected_names:
            raise ValueError("Preprocessor encoded_feature_names do not match feature/vocabulary definition.")
        if self.encoded_dim != len(expected_names):
            raise ValueError(
                f"Preprocessor encoded_dim ({self.encoded_dim}) != expected ({len(expected_names)})."
            )

    @classmethod
    def fit(
        cls,
        train_frame: pd.DataFrame,
        contract_version: str,
        *,
        min_counts: dict[str, int] | None = None,
    ) -> FeaturePreprocessor:
        if contract_version == NFV3_FEATURE_CONTRACT_VERSION:
            raise ValueError("Use baseline 27f pipeline for 2.0.0-nfv3-27f.")
        spec_def = get_contract_spec(contract_version)
        raw_features = list(spec_def["raw_features"])  # type: ignore[arg-type]
        cat_cols = list(spec_def["categorical_columns"])  # type: ignore[arg-type]
        ablated = list(spec_def["ablated_features"])  # type: ignore[arg-type]
        mask_icmp = bool(spec_def["mask_icmp_by_protocol"])
        continuous_features = [c for c in raw_features if c not in cat_cols]

        counts_cfg = {**DEFAULT_MIN_COUNTS, **(min_counts or {})}
        categorical_specs: list[CategoricalSpec] = []
        for col in cat_cols:
            pmask = "PROTOCOL==1" if (col == "ICMP_IPV4_TYPE" and mask_icmp) else None
            tokens_raw = _extract_column_tokens(train_frame, col, protocol_mask=pmask)
            freq = Counter(t for t in tokens_raw if t not in SPECIAL_TOKENS)
            threshold = int(counts_cfg.get(col, 1))
            kept = [tok for tok, cnt in freq.items() if cnt >= threshold]
            sorted_kept = _sort_tokens_deterministically(col, kept)
            vocab = tuple(sorted_kept) + SPECIAL_TOKENS

            if col == "PROTOCOL":
                fmt, zpolicy = "iana_protocol_0_255", "valid_category_0"
            elif col == "L7_PROTO":
                fmt, zpolicy = "decimal_opaque_token", "valid_category_0"
            elif col in {"FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE"}:
                fmt, zpolicy = "positive_int_zero_na", "mapped_to_NA"
            else:
                fmt, zpolicy = "icmp_ipv4_masked_proto1", "valid_category_0_when_PROTOCOL_1_else_NA"

            categorical_specs.append(
                CategoricalSpec(
                    column=col,
                    formatter=fmt,
                    min_count=threshold,
                    zero_policy=zpolicy,
                    tokens=vocab,
                    protocol_mask=pmask,
                )
            )

        cont_x = (
            train_frame[continuous_features]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .clip(lower=0)
            .to_numpy(dtype=np.float32)
        )
        scaler = StandardScaler()
        if len(continuous_features) > 0:
            scaler.fit(np.log1p(cont_x))
            mean = scaler.mean_.copy()
            scale = scaler.scale_.copy()
        else:
            mean = np.empty(0, dtype=np.float64)
            scale = np.empty(0, dtype=np.float64)

        encoded_names = list(continuous_features)
        for spec in categorical_specs:
            encoded_names.extend(f"{spec.column}__{tok}" for tok in spec.tokens)

        return cls(
            contract_version=contract_version,
            raw_feature_columns=raw_features,
            continuous_features=continuous_features,
            ablated_features=ablated,
            categorical_specs=categorical_specs,
            scaler_mean=mean,
            scaler_scale=scale,
            encoded_feature_names=encoded_names,
            encoded_dim=len(encoded_names),
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform raw ordered frame identically during training and inference."""
        n_rows = len(frame)
        out = np.zeros((n_rows, self.encoded_dim), dtype=np.float32)

        n_cont = len(self.continuous_features)
        if n_cont > 0:
            cont_x = (
                frame[self.continuous_features]
                .apply(pd.to_numeric, errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .clip(lower=0)
                .to_numpy(dtype=np.float32)
            )
            cont_log = np.log1p(cont_x).astype(np.float64)
            safe_scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
            out[:, :n_cont] = ((cont_log - self.scaler_mean) / safe_scale).astype(np.float32)

        offset = n_cont
        for spec, tok_map in zip(self.categorical_specs, self._token_index_maps):
            unk_idx = tok_map[UNK_TOKEN]
            tokens = _extract_column_tokens(frame, spec.column, protocol_mask=spec.protocol_mask)
            col_indices = np.fromiter(
                (tok_map.get(tok, unk_idx) for tok in tokens),
                dtype=np.int64,
                count=n_rows,
            )
            out[np.arange(n_rows), offset + col_indices] = 1.0
            offset += len(spec.tokens)

        return out

    def to_dict(self) -> dict:
        return {
            "feature_contract_version": self.contract_version,
            "raw_feature_columns": list(self.raw_feature_columns),
            "continuous_features": list(self.continuous_features),
            "ablated_features": list(self.ablated_features),
            "categorical_specs": [spec.to_dict() for spec in self.categorical_specs],
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "encoded_feature_names": list(self.encoded_feature_names),
            "encoded_dim": int(self.encoded_dim),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> FeaturePreprocessor:
        if not isinstance(payload, dict):
            raise ValueError("Preprocessing metadata must be a dictionary.")
        required = {
            "feature_contract_version",
            "raw_feature_columns",
            "continuous_features",
            "ablated_features",
            "categorical_specs",
            "scaler_mean",
            "scaler_scale",
            "encoded_feature_names",
            "encoded_dim",
        }
        missing = required - set(payload.keys())
        if missing:
            raise ValueError(f"Preprocessing metadata missing keys: {sorted(missing)}")
        specs = [CategoricalSpec.from_dict(item) for item in payload["categorical_specs"]]
        return cls(
            contract_version=str(payload["feature_contract_version"]),
            raw_feature_columns=list(payload["raw_feature_columns"]),
            continuous_features=list(payload["continuous_features"]),
            ablated_features=list(payload["ablated_features"]),
            categorical_specs=specs,
            scaler_mean=np.asarray(payload["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(payload["scaler_scale"], dtype=np.float64),
            encoded_feature_names=list(payload["encoded_feature_names"]),
            encoded_dim=int(payload["encoded_dim"]),
        )


def read_csv_with_raw_categoricals(
    path: str | os.PathLike[str],
    *,
    required_features: Sequence[str],
    categorical_columns: Sequence[str],
    optional_metadata: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Read a CSV preserving raw un-imputed strings for categorical columns."""
    header_df = pd.read_csv(path, nrows=0, low_memory=False)
    canonical_to_raw, ignored = resolve_canonical_columns(
        header_df.columns,
        required_features=required_features,
        optional_metadata=optional_metadata,
    )
    cat_set = set(categorical_columns)
    dtype_map = {
        canonical_to_raw[col]: "string"
        for col in cat_set
        if col in canonical_to_raw
    }
    raw_frame = pd.read_csv(path, dtype=dtype_map or None, low_memory=False)
    return raw_frame, canonical_to_raw, ignored


def select_threshold_for_target_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float,
) -> float:
    """Select the smallest threshold where calibration FPR (score >= threshold) <= target_fpr."""
    target = float(target_fpr)
    if not math.isfinite(target) or not (0.0 <= target <= 1.0):
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr!r}.")

    yt = np.asarray(y_true)
    yp = np.asarray(y_prob, dtype=np.float64)
    benign_scores = np.sort(yp[yt == 0])
    n_benign = len(benign_scores)
    if n_benign == 0:
        raise ValueError("Calibration set must contain benign rows.")

    max_fp = 0 if target <= 0.0 else min(n_benign, int(math.floor(target * n_benign + 1e-12)))
    if max_fp >= n_benign:
        return float(benign_scores[0])
    if max_fp == 0:
        return float(np.nextafter(float(benign_scores[-1]), math.inf))

    cutoff = n_benign - max_fp
    candidate = float(benign_scores[cutoff])
    # Under score >= threshold, tied values at or below cutoff would exceed max_fp.
    if cutoff > 0 and benign_scores[cutoff - 1] == candidate:
        next_idx = int(np.searchsorted(benign_scores, candidate, side="right"))
        if next_idx >= n_benign:
            return float(np.nextafter(float(benign_scores[-1]), math.inf))
        return float(benign_scores[next_idx])
    return candidate


def compute_binary_evaluation_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Compute full confusion matrix, FPR, specificity, and ranking metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_pred = (yp >= float(threshold)).astype(np.int64)

    tp = int(((yt == 1) & (y_pred == 1)).sum())
    fp = int(((yt == 0) & (y_pred == 1)).sum())
    tn = int(((yt == 0) & (y_pred == 0)).sum())
    fn = int(((yt == 1) & (y_pred == 0)).sum())
    neg = fp + tn
    pos = tp + fn
    unique_true = np.unique(yt)

    return {
        "rows": int(len(yt)),
        "positive_rate": float(yt.mean()) if len(yt) else 0.0,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "false_positive_rate": float(fp / neg) if neg > 0 else None,
        "specificity": float(tn / neg) if neg > 0 else None,
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(yt, y_pred)) if len(unique_true) > 1 or len(np.unique(y_pred)) > 1 else 0.0,
        "average_precision": float(average_precision_score(yt, yp)) if len(unique_true) == 2 else float("nan"),
        "auroc": float(roc_auc_score(yt, yp)) if len(unique_true) == 2 else float("nan"),
        "actual_attack": int(pos),
        "actual_benign": int(neg),
        "threshold": float(threshold),
    }


def _summarize_values(values: Sequence[float]) -> dict[str, float] | None:
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(arr) == 0:
        return None
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def compute_host_level_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    stream_ids: Sequence[object] | np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Aggregate confusion metrics per source_host_id including benign-host FPR."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    hosts = np.asarray([str(s) for s in stream_ids], dtype=object)

    per_host: list[dict[str, object]] = []
    benign_host_fprs: list[float] = []
    for host in sorted(set(hosts.tolist())):
        mask = hosts == host
        m = compute_binary_evaluation_metrics(yt[mask], yp[mask], threshold)
        m["source_host_id"] = host
        # Convert NaN to None for clean JSON serialization in host breakdowns.
        for rk in ("auroc", "average_precision"):
            val = m[rk]
            if isinstance(val, float) and not math.isfinite(val):
                m[rk] = None
        per_host.append(m)
        if int(m["actual_benign"]) > 0 and m["false_positive_rate"] is not None:
            benign_host_fprs.append(float(m["false_positive_rate"]))

    return {
        "n_hosts": int(len(per_host)),
        "n_benign_hosts": int(len(benign_host_fprs)),
        "benign_host_fpr_summary": _summarize_values(benign_host_fprs),
        "hosts": per_host,
    }