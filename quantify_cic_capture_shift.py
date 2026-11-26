from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# ------------------------------------------------------------
# Paths and configuration
# ------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "CIC-IDS2017" / "MachineLearningCVE"
OUT_DIR = ROOT / "reports" / "cic_capture_shift"

OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLUMN = "Label"
BENIGN_LABEL = "BENIGN"

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]

# In these two features, -1 is treated as a sentinel, not a
# normal numeric window size.
SENTINEL_FEATURES = {
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
}
SENTINEL_VALUE = -1

# Number of quantile bins used for PSI.
PSI_BINS = 10

# KS is computed on samples for speed. PSI uses all valid rows.
KS_SAMPLE_MAX = 100_000
RANDOM_SEED = 42


# ------------------------------------------------------------
# Load only the columns needed
# ------------------------------------------------------------
def load_captures():
    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in: {DATA_DIR}")

    wanted_columns = set(FEATURES + [LABEL_COLUMN])
    captures = {}

    for path in files:
        print(f"Loading: {path.name}")

        # usecols avoids loading the many unused CIC-IDS2017 columns.
        df = pd.read_csv(
            path,
            low_memory=False,
            usecols=lambda column: column.strip() in wanted_columns,
        )

        df.columns = df.columns.str.strip()

        if LABEL_COLUMN not in df.columns:
            raise ValueError(
                f"'{LABEL_COLUMN}' not found in {path.name}. "
                f"Columns found: {df.columns.tolist()}"
            )

        df[LABEL_COLUMN] = (
            df[LABEL_COLUMN]
            .astype("string")
            .str.strip()
            .str.upper()
        )

        for feature in FEATURES:
            if feature in df.columns:
                df[feature] = pd.to_numeric(
                    df[feature], errors="coerce"
                )
            else:
                print(f"  WARNING: missing feature '{feature}'")

        # Keep only benign rows for this drift analysis.
        benign = df.loc[
            df[LABEL_COLUMN].eq(BENIGN_LABEL),
            [column for column in FEATURES if column in df.columns],
        ].copy()

        captures[path.stem] = benign
        print(f"  Benign rows: {len(benign):,}")

    return captures


# ------------------------------------------------------------
# Prepare values and summary statistics
# ------------------------------------------------------------
def clean_values(series, feature):
    values = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64
    )

    # Remove NaN and +/- infinity.
    values = values[np.isfinite(values)]

    # For TCP window features, exclude -1 from the numeric
    # distribution comparison. Its rate is reported separately.
    if feature in SENTINEL_FEATURES:
        values = values[values != SENTINEL_VALUE]

    return values


def get_missing_and_sentinel_rates(series, feature):
    total_rows = len(series)
    missing_count = int(series.isna().sum())

    if total_rows:
        missing_pct = 100.0 * missing_count / total_rows
    else:
        missing_pct = np.nan

    sentinel_count = 0
    sentinel_pct = np.nan

    if feature in SENTINEL_FEATURES:
        numeric = pd.to_numeric(series, errors="coerce")
        sentinel_count = int((numeric == SENTINEL_VALUE).sum())

        if total_rows:
            sentinel_pct = 100.0 * sentinel_count / total_rows

    return {
        "rows": total_rows,
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "sentinel_count": sentinel_count,
        "sentinel_pct": sentinel_pct,
    }


# ------------------------------------------------------------
# PSI: use bins defined from the reference distribution
# ------------------------------------------------------------
def make_psi_edges(reference_values, number_of_bins=PSI_BINS):
    if len(reference_values) == 0:
        return None

    quantiles = np.linspace(0, 1, number_of_bins + 1)
    internal_edges = np.quantile(
        reference_values,
        quantiles[1:-1],
    )

    # Duplicate edges can occur for discrete or highly repeated
    # values. Keep only unique internal edges.
    internal_edges = np.unique(internal_edges)

    # Infinite outer edges ensure values outside the reference
    # range are still counted.
    edges = np.concatenate((
        [-np.inf],
        internal_edges,
        [np.inf],
    ))

    if len(edges) < 2:
        return np.array([-np.inf, np.inf])

    return edges


def calculate_psi(reference_values, target_values):
    if len(reference_values) == 0 or len(target_values) == 0:
        return np.nan

    edges = make_psi_edges(reference_values)

    if edges is None:
        return np.nan

    reference_counts, _ = np.histogram(
        reference_values, bins=edges
    )
    target_counts, _ = np.histogram(
        target_values, bins=edges
    )

    # Small smoothing prevents log(0) when a bin is empty.
    epsilon = 1e-6

    reference_pct = (
        reference_counts + epsilon
    ) / (
        reference_counts.sum() + epsilon * len(reference_counts)
    )

    target_pct = (
        target_counts + epsilon
    ) / (
        target_counts.sum() + epsilon * len(target_counts)
    )

    psi = np.sum(
        (target_pct - reference_pct)
        * np.log(target_pct / reference_pct)
    )

    return float(psi)


# ------------------------------------------------------------
# KS statistic: sample large arrays to limit runtime
# ------------------------------------------------------------
def calculate_ks(reference_values, target_values, seed):
    if len(reference_values) == 0 or len(target_values) == 0:
        return np.nan, 0, 0

    rng = np.random.default_rng(seed)

    if len(reference_values) > KS_SAMPLE_MAX:
        reference_sample = rng.choice(
            reference_values,
            size=KS_SAMPLE_MAX,
            replace=False,
        )
    else:
        reference_sample = reference_values

    if len(target_values) > KS_SAMPLE_MAX:
        target_sample = rng.choice(
            target_values,
            size=KS_SAMPLE_MAX,
            replace=False,
        )
    else:
        target_sample = target_values

    result = ks_2samp(
        reference_sample,
        target_sample,
        alternative="two-sided",
        method="asymp",
    )

    return (
        float(result.statistic),
        len(reference_sample),
        len(target_sample),
    )


# ------------------------------------------------------------
# Compare each capture against all other captures
# ------------------------------------------------------------
def make_drift_report(captures):
    rows = []

    capture_names = list(captures.keys())

    for heldout_name in capture_names:
        print(f"\nComparing held-out capture: {heldout_name}")

        target_df = captures[heldout_name]

        reference_frames = [
            df
            for name, df in captures.items()
            if name != heldout_name
        ]

        reference_df = pd.concat(
            reference_frames,
            ignore_index=True,
        )

        for feature_index, feature in enumerate(FEATURES):
            if (
                feature not in target_df.columns
                or feature not in reference_df.columns
            ):
                print(f"  Skipping missing feature: {feature}")
                continue

            target_series = target_df[feature]
            reference_series = reference_df[feature]

            target_values = clean_values(target_series, feature)
            reference_values = clean_values(reference_series, feature)

            target_rates = get_missing_and_sentinel_rates(
                target_series, feature
            )
            reference_rates = get_missing_and_sentinel_rates(
                reference_series, feature
            )

            psi = calculate_psi(
                reference_values,
                target_values,
            )

            ks, ks_reference_n, ks_target_n = calculate_ks(
                reference_values,
                target_values,
                seed=RANDOM_SEED + feature_index,
            )

            rows.append({
                "heldout_capture": heldout_name,
                "feature": feature,

                "reference_capture_count": len(capture_names) - 1,
                "reference_rows": len(reference_series),
                "target_rows": len(target_series),

                "reference_valid_n": len(reference_values),
                "target_valid_n": len(target_values),

                "psi": psi,
                "ks_statistic": ks,
                "ks_reference_sample_n": ks_reference_n,
                "ks_target_sample_n": ks_target_n,

                "reference_missing_pct": reference_rates["missing_pct"],
                "target_missing_pct": target_rates["missing_pct"],

                "reference_sentinel_pct": reference_rates["sentinel_pct"],
                "target_sentinel_pct": target_rates["sentinel_pct"],
            })

            print(
                f"  {feature}: PSI={psi:.4f}, "
                f"KS={ks:.4f}"
            )

    result = pd.DataFrame(rows)

    output_path = OUT_DIR / "feature_drift.csv"
    result.to_csv(output_path, index=False)

    # Average across the eight leave-one-capture-out comparisons.
    summary = (
        result.groupby("feature", as_index=False)
        .agg(
            mean_psi=("psi", "mean"),
            max_psi=("psi", "max"),
            mean_ks=("ks_statistic", "mean"),
            max_ks=("ks_statistic", "max"),
            mean_target_missing_pct=("target_missing_pct", "mean"),
            mean_target_sentinel_pct=("target_sentinel_pct", "mean"),
        )
        .sort_values("mean_psi", ascending=False)
    )

    summary_path = OUT_DIR / "feature_drift_summary.csv"
    summary.to_csv(summary_path, index=False)

    return result, summary


def main():
    captures = load_captures()

    print(f"\nFound {len(captures)} captures.")

    drift, summary = make_drift_report(captures)

    print("\nFeature drift summary:")
    print(summary.to_string(index=False))

    print("\nReports saved to:")
    print(OUT_DIR)
    print(" - feature_drift.csv")
    print(" - feature_drift_summary.csv")


if __name__ == "__main__":
    main()