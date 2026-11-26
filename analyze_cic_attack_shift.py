from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "CIC-IDS2017" / "MachineLearningCVE"
OUT_DIR = ROOT / "reports" / "cic_attack_shift"

OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLUMN = "Label"

FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
]

SENTINEL = -1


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
            raise ValueError(f"Missing Label column in {path.name}")

        df[LABEL_COLUMN] = (
            df[LABEL_COLUMN].astype("string").str.strip()
        )

        for feature in FEATURES:
            if feature in df.columns:
                df[feature] = pd.to_numeric(
                    df[feature], errors="coerce"
                )

        captures[path.stem] = df

    return captures


def summarize(captures):
    rows = []

    for capture, df in captures.items():
        if LABEL_COLUMN not in df.columns:
            continue

        # Keep the label-level breakdown; don't merge different attacks.
        for label, group in df.groupby(
            LABEL_COLUMN, dropna=False, sort=True
        ):
            label = str(label)
            is_benign = label.strip().upper() == "BENIGN"

            for feature in FEATURES:
                if feature not in group.columns:
                    continue

                values = group[feature].dropna()

                if values.empty:
                    continue

                row = {
                    "capture": capture,
                    "label": label,
                    "traffic_type": (
                        "benign" if is_benign else "attack"
                    ),
                    "feature": feature,
                    "rows": len(group),
                    "valid_values": len(values),
                    "missing_pct": (
                        group[feature].isna().mean() * 100
                    ),
                    "mean": values.mean(),
                    "std": values.std(),
                    "min": values.min(),
                    "p01": values.quantile(0.01),
                    "p25": values.quantile(0.25),
                    "median": values.median(),
                    "p75": values.quantile(0.75),
                    "p99": values.quantile(0.99),
                    "max": values.max(),
                }

                # Treat -1 as a special value for TCP window features.
                if feature in (
                    "Init_Win_bytes_forward",
                    "Init_Win_bytes_backward",
                ):
                    row["sentinel_pct"] = (
                        values.eq(SENTINEL).mean() * 100
                    )

                    normal_values = values[values.ne(SENTINEL)]
                    row["non_sentinel_rows"] = len(normal_values)

                    if not normal_values.empty:
                        row["non_sentinel_median"] = (
                            normal_values.median()
                        )
                        row["non_sentinel_p25"] = (
                            normal_values.quantile(0.25)
                        )
                        row["non_sentinel_p75"] = (
                            normal_values.quantile(0.75)
                        )
                    else:
                        row["non_sentinel_median"] = None
                        row["non_sentinel_p25"] = None
                        row["non_sentinel_p75"] = None
                else:
                    row["sentinel_pct"] = None
                    row["non_sentinel_rows"] = None
                    row["non_sentinel_median"] = None
                    row["non_sentinel_p25"] = None
                    row["non_sentinel_p75"] = None

                rows.append(row)

    result = pd.DataFrame(rows)
    output = OUT_DIR / "attack_feature_summary.csv"
    result.to_csv(output, index=False)

    return result, output


def main():
    captures = load_captures()
    print(f"\nFound {len(captures)} captures.")

    result, output = summarize(captures)

    counts = (
        result[
            ["capture", "label", "traffic_type", "rows"]
        ]
        .drop_duplicates()
        .sort_values(["capture", "traffic_type", "label"])
    )

    counts.to_csv(OUT_DIR / "capture_label_counts.csv", index=False)

    print("\nAttack labels and row counts:")
    print(
        counts[counts["traffic_type"] == "attack"][
            ["capture", "label", "rows"]
        ].to_string(index=False)
    )

    print("\nReports saved:")
    print(output)
    print(OUT_DIR / "capture_label_counts.csv")


if __name__ == "__main__":
    main()