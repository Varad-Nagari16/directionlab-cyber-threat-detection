from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "CIC-IDS2017" / "MachineLearningCVE"
OUT_DIR = ROOT / "reports" / "cic_capture_shift" / "label_analysis"

LABEL_COLUMN = "Label"
BENIGN_LABEL = "BENIGN"
MAX_PLOT_ROWS = 20000

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]


def safe_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("_")


def load_captures():
    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

    captures = {}

    for path in files:
        print(f"Loading: {path.name}")
        df = pd.read_csv(path, low_memory=False)
        df.columns = df.columns.str.strip()

        if LABEL_COLUMN not in df.columns:
            raise ValueError(f"Missing '{LABEL_COLUMN}' in {path.name}")

        df[LABEL_COLUMN] = (
            df[LABEL_COLUMN].astype("string").str.strip()
        )

        for feature in FEATURES:
            if feature not in df.columns:
                print(f"  Warning: missing feature '{feature}'")
                continue

            df[feature] = pd.to_numeric(
                df[feature], errors="coerce"
            )

        captures[path.stem] = df

    return captures


def sample_values(series):
    values = series.dropna()

    if len(values) > MAX_PLOT_ROWS:
        values = values.sample(
            n=MAX_PLOT_ROWS, random_state=42
        )

    return values


def plot_values(series, feature):
    """Use log1p for nonnegative features; exclude negative sentinels."""
    values = sample_values(series)

    if values.empty:
        return np.array([]), 0

    negative_count = int((values < 0).sum())
    values = values[values >= 0]

    if values.empty:
        return np.array([]), negative_count

    # All selected features are expected to be nonnegative
    # except that some TCP window fields may contain -1 sentinels.
    return np.log1p(values.to_numpy()), negative_count


def save_histogram(series_list, title, xlabel, output_path):
    plotted = []

    for label, series in series_list:
        values, negative_count = plot_values(series, xlabel)

        if len(values) == 0:
            continue

        plotted.append((label, values, negative_count))

    if not plotted:
        return

    fig, ax = plt.subplots(figsize=(11, 6))

    for label, values, negative_count in plotted:
        legend = label
        if negative_count:
            legend += f" (negative sampled: {negative_count})"

        ax.hist(
            values,
            bins=60,
            density=True,
            alpha=0.35,
            label=legend,
        )

    ax.set_title(title)
    ax.set_xlabel(f"log1p({xlabel})")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def make_label_counts(captures):
    rows = []

    for capture, df in captures.items():
        counts = df[LABEL_COLUMN].value_counts(dropna=False)

        for label, count in counts.items():
            rows.append({
                "capture": capture,
                "label": str(label),
                "count": int(count),
            })

    result = pd.DataFrame(rows)
    result.to_csv(OUT_DIR / "label_counts.csv", index=False)
    return result


def make_label_feature_summary(captures):
    rows = []

    for capture, df in captures.items():
        for label, group in df.groupby(
            LABEL_COLUMN, dropna=False, sort=True
        ):
            for feature in FEATURES:
                if feature not in group.columns:
                    continue

                values = group[feature]
                valid = values.dropna()
                nonnegative = valid[valid >= 0]

                rows.append({
                    "capture": capture,
                    "label": str(label),
                    "feature": feature,
                    "rows": len(group),
                    "valid_count": len(valid),
                    "missing_count": int(values.isna().sum()),
                    "negative_count": int((valid < 0).sum()),
                    "missing_pct": float(values.isna().mean() * 100),
                    "negative_pct": (
                        float((valid < 0).mean() * 100)
                        if len(valid) else np.nan
                    ),
                    "mean": valid.mean(),
                    "std": valid.std(),
                    "min": valid.min(),
                    "p01": valid.quantile(0.01),
                    "p25": valid.quantile(0.25),
                    "median": valid.median(),
                    "p75": valid.quantile(0.75),
                    "p99": valid.quantile(0.99),
                    "max": valid.max(),
                    "nonnegative_median": nonnegative.median(),
                })

    result = pd.DataFrame(rows)
    result.to_csv(
        OUT_DIR / "label_feature_summary.csv", index=False
    )
    return result


def make_benign_comparisons(captures):
    """Compare benign traffic across captures, feature by feature."""
    plot_dir = OUT_DIR / "benign_by_capture"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for feature in FEATURES:
        series_list = []

        for capture, df in captures.items():
            if feature not in df.columns:
                continue

            benign = df.loc[
                df[LABEL_COLUMN].eq(BENIGN_LABEL), feature
            ]

            if not benign.empty:
                series_list.append((capture, benign))

        save_histogram(
            series_list,
            title=f"Benign traffic across captures: {feature}",
            xlabel=feature,
            output_path=plot_dir / f"{safe_name(feature)}.png",
        )


def make_attack_vs_benign(captures):
    """For every attack label, compare it with benign in that capture."""
    plot_root = OUT_DIR / "attack_vs_benign"
    plot_root.mkdir(parents=True, exist_ok=True)

    for capture, df in captures.items():
        capture_dir = plot_root / safe_name(capture)
        capture_dir.mkdir(parents=True, exist_ok=True)

        benign_mask = df[LABEL_COLUMN].eq(BENIGN_LABEL)
        benign_df = df.loc[benign_mask]

        labels = sorted(
            label for label in df[LABEL_COLUMN].dropna().unique()
            if label != BENIGN_LABEL
        )

        if benign_df.empty:
            print(f"Warning: no BENIGN rows in {capture}")
            continue

        for label in labels:
            attack_df = df.loc[df[LABEL_COLUMN].eq(label)]

            if attack_df.empty:
                continue

            label_dir = capture_dir / safe_name(label)
            label_dir.mkdir(parents=True, exist_ok=True)

            print(
                f"Plotting {capture} | {label}: "
                f"{len(attack_df)} attack, "
                f"{len(benign_df)} benign"
            )

            for feature in FEATURES:
                if feature not in df.columns:
                    continue

                save_histogram(
                    [
                        ("BENIGN", benign_df[feature]),
                        (str(label), attack_df[feature]),
                    ],
                    title=f"{capture}\n{label} vs BENIGN: {feature}",
                    xlabel=feature,
                    output_path=(
                        label_dir / f"{safe_name(feature)}.png"
                    ),
                )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    captures = load_captures()
    print(f"\nFound {len(captures)} captures.")

    make_label_counts(captures)
    make_label_feature_summary(captures)
    make_benign_comparisons(captures)
    make_attack_vs_benign(captures)

    print("\nAnalysis complete.")
    print(f"Reports saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()