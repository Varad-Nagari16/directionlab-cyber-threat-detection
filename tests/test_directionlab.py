import numpy as np
import pandas as pd
import torch

from directionlab.data_contract import validate_frame
from directionlab.features import build_current_features, make_causal_windows
from directionlab.models import CausalConv1d, DirectionalThreatModel


def test_contract_rejects_reverse_flow_columns():
    frame = pd.DataFrame(
        {
            "record_id": ["a", "b"],
            "timestamp": pd.date_range("2026-01-01", periods=2, freq="s"),
            "duration_s": [1.0, 2.0],
            "bytes": [100, 200],
            "packets": [2, 4],
            "transport_protocol": ["TCP", "UDP"],
            "src_port": [1234, 53],
            "dst_port": [443, 5353],
            "label": [0, 1],
            "reverse_bytes": [10, 20],
        }
    )
    report = validate_frame(frame)
    assert not report.valid
    assert "reverse_bytes" in report.forbidden_columns


def test_causal_windows_never_read_future_rows():
    features = np.arange(5, dtype=np.float32).reshape(-1, 1)
    windows, _ = make_causal_windows(features, np.zeros(5), history=3)
    assert windows[0, -1, 0] == 0
    assert windows[2, :, 0].tolist() == [0.0, 1.0, 2.0]
    assert windows[2].max() == 2.0


def test_model_forward_shapes_and_causal_prefix_invariance():
    torch.manual_seed(7)
    model = DirectionalThreatModel(input_dim=10, hidden_dim=16, classes=3)
    model.eval()
    current = torch.randn(2, 10)
    history = torch.randn(2, 8, 10)
    with torch.no_grad():
        result = model(current, history)
    assert result["binary_logit"].shape == (2,)
    assert result["multiclass_logits"].shape == (2, 3)
    assert result["severity"].shape == (2,)
    assert result["embedding"].shape == (2, 16)
    assert result["gate"].min() >= 0 and result["gate"].max() <= 1
    assert not torch.isnan(result["binary_logit"]).any()


def test_causal_convolution_prefix_ignores_future_values():
    torch.manual_seed(7)
    layer = CausalConv1d(2, 3, kernel_size=3, dilation=2)
    layer.eval()
    values = torch.randn(1, 2, 10)
    changed = values.clone()
    changed[:, :, 6:] += 1000
    with torch.no_grad():
        original = layer(values)
        altered = layer(changed)
    torch.testing.assert_close(original[:, :, :6], altered[:, :, :6])


def test_feature_builder_is_allowlisted():
    frame = pd.DataFrame(
        {
            "duration_s": [0, 2], "bytes": [10, 20], "packets": [1, 2],
            "src_port": [1, 2], "dst_port": [80, 443], "transport_protocol": ["tcp", "udp"],
            "payload_length": [100, 200],
        }
    )
    output = build_current_features(frame)
    assert "payload_length" not in output.columns
    assert "reverse_bytes" not in output.columns
    assert output.shape == (2, 10)


def _synthetic_nfv3_raw_frame() -> pd.DataFrame:
    """Create a small out-of-order synthetic raw NFv3-style DataFrame."""
    from directionlab.sequences import NFV3_MODEL_FEATURES

    rows = []
    # 4 attack hosts + benign hosts across train/cal/test buckets.
    hosts = [
        ("10.0.0.1", "Exploits", 1000, 1010),
        ("10.0.0.1", "BENIGN", 3000, 3020),
        ("10.0.0.1", "Exploits", 2000, 2015),
        ("10.0.0.2", "Fuzzers", 5000, 5010),
        ("10.0.0.2", "BENIGN", 4000, 4020),
        ("10.0.0.3", "DoS", 6000, 6030),
        ("10.0.0.4", "Generic", 7000, 7050),
    ]
    for i in range(10, 30):
        hosts.append((f"192.168.1.{i}", "BENIGN", 8000 + i * 10, 8005 + i * 10))
        if i % 2 == 0:
            hosts.append((f"192.168.1.{i}", "BENIGN", 7000 + i * 10, 7005 + i * 10))
    for idx, (ip, attack, start_ms, end_ms) in enumerate(hosts):
        row = {
            "IPV4_SRC_ADDR": ip,
            "Label": 0 if attack == "BENIGN" else 1,
            "Attack": attack,
            "FLOW_START_MILLISECONDS": start_ms,
            "FLOW_END_MILLISECONDS": end_ms,
        }
        for f_idx, feat in enumerate(NFV3_MODEL_FEATURES):
            row[feat] = float((idx + 1) * (f_idx + 1))
        rows.append(row)
    return pd.DataFrame(rows)


def test_nfv3_excludes_absolute_timestamps_and_keeps_legitimate_temporal_features(tmp_path):
    from directionlab.prepare_nfv3_directional import prepare_nfv3_directional
    from directionlab.sequences import NFV3_MODEL_FEATURES, PROHIBITED_TIMESTAMP_FEATURES, assert_no_timestamp_leakage
    from directionlab.train_nfv3 import load_split

    assert len(NFV3_MODEL_FEATURES) == 27
    for forbidden_col in PROHIBITED_TIMESTAMP_FEATURES:
        assert forbidden_col not in NFV3_MODEL_FEATURES
    assert "FLOW_DURATION_MILLISECONDS" in NFV3_MODEL_FEATURES
    assert "SRC_TO_DST_IAT_MIN" in NFV3_MODEL_FEATURES
    assert "SRC_TO_DST_IAT_MAX" in NFV3_MODEL_FEATURES
    assert "SRC_TO_DST_IAT_AVG" in NFV3_MODEL_FEATURES
    assert "SRC_TO_DST_IAT_STDDEV" in NFV3_MODEL_FEATURES

    raw_csv = tmp_path / "raw_nfv3.csv"
    _synthetic_nfv3_raw_frame().to_csv(raw_csv, index=False)
    out_dir = tmp_path / "prepared"
    result = prepare_nfv3_directional(raw_csv, out_dir, chunksize=5)
    assert result["feature_count"] == 27

    x, y, stream_ids, timestamps, feature_columns, _ = load_split(out_dir / "train.csv")
    assert len(feature_columns) == 27
    assert x.shape[1] == 27
    assert "FLOW_START_MILLISECONDS" not in feature_columns
    assert "FLOW_END_MILLISECONDS" not in feature_columns
    assert "FLOW_DURATION_MILLISECONDS" in feature_columns
    assert len(y) == len(stream_ids) == len(timestamps) == len(x)

    # Explicit guard fails closed if prohibited timestamps are forced in.
    try:
        assert_no_timestamp_leakage(feature_columns + ["FLOW_START_MILLISECONDS"])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when FLOW_START_MILLISECONDS is passed as a model feature")


def test_nfv3_chronological_ordering_and_shuffle_invariance(tmp_path):
    from directionlab.sequences import NFV3_MODEL_FEATURES, HostCausalSequenceDataset, order_streams_chronologically
    from directionlab.train_nfv3 import load_split

    rows = []
    # Deliberately unsorted across two hosts, with distinct timestamps.
    records = [
        ("host_b", 500, 510, 1.0, 1),
        ("host_a", 300, 310, 2.0, 0),
        ("host_a", 100, 110, 3.0, 1),
        ("host_b", 200, 210, 4.0, 0),
        ("host_a", 200, 205, 5.0, 1),
    ]
    for host, start_ms, end_ms, marker, label in records:
        row = {
            "source_host_id": host,
            "FLOW_START_MILLISECONDS": start_ms,
            "FLOW_END_MILLISECONDS": end_ms,
            "label_binary": label,
            "Label": "ATTACK" if label else "BENIGN",
        }
        for feat in NFV3_MODEL_FEATURES:
            row[feat] = marker
        rows.append(row)

    df = pd.DataFrame(rows)
    shuffled_df = df.sample(frac=1.0, random_state=123).reset_index(drop=True)

    p1 = tmp_path / "split_orig.csv"
    p2 = tmp_path / "split_shuf.csv"
    df.to_csv(p1, index=False)
    shuffled_df.to_csv(p2, index=False)

    x1, y1, hosts1, ts1, cols1, _ = load_split(p1)
    x2, y2, hosts2, ts2, cols2, _ = load_split(p2)

    assert cols1 == cols2
    assert hosts1.tolist() == ["host_a", "host_a", "host_a", "host_b", "host_b"]
    assert ts1.tolist() == [100.0, 200.0, 300.0, 200.0, 500.0]
    np.testing.assert_allclose(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(ts1, ts2)
    assert hosts1.tolist() == hosts2.tolist()

    ds1 = HostCausalSequenceDataset(x1, y1, hosts1, history=4, timestamps=ts1)
    ds2 = HostCausalSequenceDataset(x2, y2, hosts2, history=4, timestamps=ts2)
    for i in range(len(ds1)):
        c1, h1, l1 = ds1[i]
        c2, h2, l2 = ds2[i]
        torch.testing.assert_close(c1, c2)
        torch.testing.assert_close(h1, h2)
        torch.testing.assert_close(l1, l2)

    # Also verify order_streams_chronologically handles equal timestamps deterministically.
    tied = pd.concat([df, df.iloc[[0]].assign(FLOW_DURATION_MILLISECONDS=999.0)], ignore_index=True)
    tied_shuf = tied.sample(frac=1.0, random_state=99).reset_index(drop=True)
    o1, _, _, _ = order_streams_chronologically(tied)
    o2, _, _, _ = order_streams_chronologically(tied_shuf)
    pd.testing.assert_frame_equal(o1, o2)


def test_host_causal_sequence_dataset_isolates_hosts_and_left_pads():
    from directionlab.sequences import HostCausalSequenceDataset

    # Two hosts: host_a (rows 0, 1, 2) and host_b (rows 3, 4).
    x = np.arange(10, dtype=np.float32).reshape(5, 2) + 1.0
    y = np.array([0, 1, 0, 1, 0], dtype=np.float32)
    hosts = np.array(["host_a", "host_a", "host_a", "host_b", "host_b"])
    ts = np.array([10.0, 20.0, 30.0, 5.0, 15.0])

    ds = HostCausalSequenceDataset(x, y, stream_ids=hosts, history=4, timestamps=ts)

    for idx in range(len(ds)):
        win_idxs = ds.window_indices(idx)
        assert len(set(hosts[win_idxs])) == 1
        assert hosts[win_idxs[0]] == hosts[idx]
        assert np.all(win_idxs <= idx)

    # First row of host_b (idx=3) must have left zero-padding and ZERO host_a rows.
    cur_b0, seq_b0, _ = ds[3]
    assert torch.all(seq_b0[:3] == 0)
    torch.testing.assert_close(seq_b0[3], torch.from_numpy(x[3]))
    torch.testing.assert_close(cur_b0, torch.from_numpy(x[3]))

    # Second row of host_b (idx=4) sees only host_b rows 3 and 4.
    _, seq_b1, _ = ds[4]
    assert torch.all(seq_b1[:2] == 0)
    torch.testing.assert_close(seq_b1[2:], torch.from_numpy(x[3:5]))


def test_fold_materialization_isolates_splits_and_prevents_cross_split_sequences(tmp_path):
    from directionlab.make_nfv3_full_host_folds import materialize
    from directionlab.prepare_nfv3_directional import prepare_nfv3_directional
    from directionlab.sequences import HostCausalSequenceDataset
    from directionlab.train_nfv3 import load_split

    raw_csv = tmp_path / "raw.csv"
    _synthetic_nfv3_raw_frame().to_csv(raw_csv, index=False)
    prepared_dir = tmp_path / "prepared"
    prepare_nfv3_directional(raw_csv, prepared_dir, chunksize=4)

    # Build a synthetic fold plan from actual host IDs and benign groups in prepared_dir.
    frames = [pd.read_csv(prepared_dir / f"{s}.csv") for s in ("train", "calibration", "test")]
    all_df = pd.concat(frames, ignore_index=True)
    attack_hosts = sorted(all_df.loc[all_df["label_binary"] == 1, "source_host_id"].unique().tolist())
    benign_groups = sorted(g for g in all_df["source_host_group"].unique() if str(g).startswith("benign_"))
    assert len(attack_hosts) >= 4
    assert len(benign_groups) >= 3

    fold = {
        "train_attack_hosts": attack_hosts[:2],
        "calibration_attack_host": attack_hosts[2],
        "test_attack_host": attack_hosts[3],
        "train_benign_groups": benign_groups[:-2],
        "calibration_benign_groups": [benign_groups[-2]],
        "test_benign_groups": [benign_groups[-1]],
    }
    folds_dir = tmp_path / "folds"
    manifest = materialize(prepared_dir, folds_dir, fold, number=1, chunksize=4)
    assert manifest["feature_count"] == 27
    assert manifest["excluded_model_features"] == ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]

    fold_1 = folds_dir / "fold_01"
    tx, ty, th, tts, cols, _ = load_split(fold_1 / "train.csv")
    cx, cy, ch, cts, _, _ = load_split(fold_1 / "calibration.csv", cols)
    ex, ey, eh, ets, _, _ = load_split(fold_1 / "test.csv", cols)

    assert set(th).isdisjoint(set(ch))
    assert set(th).isdisjoint(set(eh))
    assert set(ch).isdisjoint(set(eh))

    # Each split constructs its own isolated dataset; test windows never read train/cal.
    test_ds = HostCausalSequenceDataset(ex, ey, eh, history=8, timestamps=ets)
    assert len(test_ds) == len(ex)
    for i in range(len(test_ds)):
        win = test_ds.window_indices(i)
        assert set(eh[win]).issubset(set(eh))
        assert set(eh[win]).isdisjoint(set(th))
        assert set(eh[win]).isdisjoint(set(ch))


def test_missing_timestamps_handled_safely_and_model_dims_match(tmp_path):
    from directionlab.models import DirectionalThreatModel
    from directionlab.predict_nfv3 import load_checkpoint, run_prediction
    from directionlab.sequences import NFV3_MODEL_FEATURES
    from directionlab.train_nfv3 import load_split

    rows = []
    for idx, ts_val in enumerate([300, np.nan, 100, -5, 200]):
        row = {
            "source_host_id": "host_x",
            "FLOW_START_MILLISECONDS": ts_val,
            "FLOW_END_MILLISECONDS": ts_val + 10 if pd.notna(ts_val) else np.nan,
            "label_binary": idx % 2,
            "Label": "ATTACK" if idx % 2 else "BENIGN",
        }
        for f_idx, feat in enumerate(NFV3_MODEL_FEATURES):
            row[feat] = float((idx + 1) * (f_idx + 1))
        rows.append(row)
    df = pd.DataFrame(rows)
    csv_path = tmp_path / "missing_ts.csv"
    df.to_csv(csv_path, index=False)

    # Training loader drops invalid/missing timestamps explicitly without crashing.
    x, y, hosts, ts, cols, order_report = load_split(csv_path)
    assert len(cols) == 27
    assert order_report.dropped_invalid_timestamps == 2
    assert ts.tolist() == [100.0, 200.0, 300.0]

    # Model matches revised 27-feature contract.
    from directionlab.sequences import NFV3_FEATURE_CONTRACT_VERSION
    model = DirectionalThreatModel(input_dim=len(cols), hidden_dim=16, classes=2)
    ckpt_path = tmp_path / "model_27.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "input_dim": len(cols),
                "hidden_dim": 16,
                "classes": 2,
                "dropout": 0.1,
                "dilations": [1, 2, 4, 8],
                "history": 4,
                "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
            },
            "feature_columns": cols,
            "scaler_mean": [0.0] * len(cols),
            "scaler_scale": [1.0] * len(cols),
            "results": {"calibrated_threshold": 0.5},
        },
        ckpt_path,
    )

    # Inference preserves all 5 rows while isolating missing/invalid timestamp rows.
    out_csv = tmp_path / "preds.csv"
    summary = run_prediction(csv_path, checkpoint_path=ckpt_path, output_path=out_csv, batch_size=2)
    assert summary["feature_count"] == 27
    assert summary["input_rows"] == 5
    assert summary["prediction_rows"] == 5
    assert summary["invalid_timestamp_rows"] == 2
    pred_df = pd.read_csv(out_csv)
    assert len(pred_df) == 5
    assert np.isfinite(pred_df["threat_score"]).all()

    # Old 29-feature checkpoint containing FLOW_START_MILLISECONDS must fail closed.
    bad_ckpt = tmp_path / "model_29_leaked.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {"history": 4, "hidden_dim": 16},
            "feature_columns": cols + ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"],
            "scaler_mean": [0.0] * 29,
            "scaler_scale": [1.0] * 29,
            "results": {"calibrated_threshold": 0.5},
        },
        bad_ckpt,
    )
    try:
        load_checkpoint(bad_ckpt, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected load_checkpoint to reject checkpoint with timestamp features")


def test_inference_without_host_id_uses_isolated_single_record_windows(tmp_path):
    from directionlab.models import DirectionalThreatModel
    from directionlab.predict_nfv3 import load_input, run_prediction
    from directionlab.sequences import (
        HostCausalSequenceDataset,
        NFV3_FEATURE_CONTRACT_VERSION,
        NFV3_MODEL_FEATURES,
    )

    torch.manual_seed(11)
    model = DirectionalThreatModel(input_dim=len(NFV3_MODEL_FEATURES), hidden_dim=16, classes=2)
    ckpt_path = tmp_path / "model_27.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "config": {
                "input_dim": len(NFV3_MODEL_FEATURES),
                "hidden_dim": 16,
                "classes": 2,
                "dropout": 0.1,
                "dilations": [1, 2, 4, 8],
                "history": 4,
                "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
            },
            "feature_columns": list(NFV3_MODEL_FEATURES),
            "scaler_mean": [0.0] * len(NFV3_MODEL_FEATURES),
            "scaler_scale": [1.0] * len(NFV3_MODEL_FEATURES),
            "results": {"calibrated_threshold": 0.5},
        },
        ckpt_path,
    )

    # Create 4 unrelated records WITHOUT source_host_id, ordered by timestamp.
    rows = []
    for idx, ts_val in enumerate([100, 200, 300, 400]):
        row = {
            "FLOW_START_MILLISECONDS": ts_val,
            "FLOW_END_MILLISECONDS": ts_val + 5,
        }
        for f_idx, feat in enumerate(NFV3_MODEL_FEATURES):
            row[feat] = float((idx + 1) * (f_idx + 1))
        rows.append(row)

    df = pd.DataFrame(rows)
    df_reordered = df.iloc[[3, 1, 0, 2]].reset_index(drop=True)
    csv_a = tmp_path / "no_host_a.csv"
    csv_b = tmp_path / "no_host_b.csv"
    df.to_csv(csv_a, index=False)
    df_reordered.to_csv(csv_b, index=False)

    # Must not place unrelated records in the same temporal window.
    _, _, x_a, streams_a, _, ts_a, meta_a = load_input(csv_a, list(NFV3_MODEL_FEATURES))
    assert meta_a["host_isolated_temporal"] is False
    assert meta_a["used_single_record_fallback"] is True
    assert meta_a["inference_mode"] == "single_record_fallback_no_host_id"
    assert len(set(streams_a)) == len(df)

    ds_a = HostCausalSequenceDataset(x_a, np.zeros(len(x_a)), streams_a, history=4, timestamps=ts_a)
    for i in range(len(ds_a)):
        assert ds_a.window_indices(i).tolist() == [i]

    # Because each record is isolated, reordering or changing neighbors leaves scores invariant.
    out_a = tmp_path / "out_a.csv"
    out_b = tmp_path / "out_b.csv"
    sum_a = run_prediction(csv_a, checkpoint_path=ckpt_path, output_path=out_a)
    sum_b = run_prediction(csv_b, checkpoint_path=ckpt_path, output_path=out_b)
    assert sum_a["host_isolated_temporal"] is False
    assert sum_a["used_single_record_fallback"] is True
    assert sum_b["used_single_record_fallback"] is True

    pred_a = pd.read_csv(out_a).sort_values("FLOW_START_MILLISECONDS").reset_index(drop=True)
    pred_b = pd.read_csv(out_b).sort_values("FLOW_START_MILLISECONDS").reset_index(drop=True)
    np.testing.assert_allclose(pred_a["threat_score"], pred_b["threat_score"], atol=1e-6)

    # Strict temporal mode must fail closed when source_host_id is absent.
    try:
        run_prediction(csv_a, checkpoint_path=ckpt_path, output_path=tmp_path / "fail.csv", require_host_id=True)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected require_host_id=True to fail closed without source_host_id")


def test_partial_missing_host_ids_and_sequence_timestamp_guards(tmp_path):
    from directionlab.predict_nfv3 import load_input
    from directionlab.sequences import HostCausalSequenceDataset, NFV3_MODEL_FEATURES

    # Partial missing host IDs must never share a window with each other or named hosts.
    rows = []
    for idx, (host, ts_val) in enumerate([("host_1", 10), (np.nan, 20), ("", 30), ("host_1", 40)]):
        row = {"source_host_id": host, "FLOW_START_MILLISECONDS": ts_val}
        for feat in NFV3_MODEL_FEATURES:
            row[feat] = float(idx + 1)
        rows.append(row)
    csv_path = tmp_path / "partial_hosts.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    _, _, x, streams, _, ts, meta = load_input(csv_path, list(NFV3_MODEL_FEATURES))
    assert meta["host_isolated_temporal"] is False
    assert meta["used_single_record_fallback"] is True
    assert meta["missing_host_rows"] == 2
    ds = HostCausalSequenceDataset(x, np.zeros(len(x)), streams, history=4, timestamps=ts)
    for i in range(len(ds)):
        win = ds.window_indices(i)
        if str(streams[i]).startswith("__single_record_no_host_"):
            assert len(win) == 1
        else:
            assert all(streams[j] == "host_1" for j in win)

    # HostCausalSequenceDataset must reject non-monotonic timestamps and NaNs in multi-row streams.
    try:
        HostCausalSequenceDataset(
            np.ones((2, 3), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            stream_ids=["h1", "h1"],
            history=2,
            timestamps=[200.0, 100.0],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for decreasing timestamp within stream")

    try:
        HostCausalSequenceDataset(
            np.ones((2, 3), dtype=np.float32),
            np.zeros(2, dtype=np.float32),
            stream_ids=["h1", "h1"],
            history=2,
            timestamps=[100.0, np.nan],
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for NaN timestamp inside multi-row stream")


def test_cicids_and_nfv3_workflows_preserved_separately(tmp_path):
    from directionlab.prepare_cicids import ALLOWLIST
    from directionlab.train_cicids_binary import load_split as load_cic_split

    # CIC-IDS2017 prepared CSVs have 26 allowlisted columns + timestamp, Label, label_binary, source_file
    # and NO source_host_id or FLOW_START_MILLISECONDS.
    rows = []
    for i in range(6):
        row = {col: float(i + 1) for col in ALLOWLIST}
        row["Label"] = "BENIGN" if i % 2 == 0 else "DDoS"
        row["label_binary"] = i % 2
        row["timestamp"] = i
        row["source_file"] = "Monday-WorkingHours.pcap_ISCX.csv"
        rows.append(row)
    cic_csv = tmp_path / "cic_train.csv"
    pd.DataFrame(rows).to_csv(cic_csv, index=False)

    x, y, cols = load_cic_split(cic_csv)
    assert len(cols) == 26
    assert cols == ALLOWLIST
    assert x.shape == (6, 26)
    assert y.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]


# ---------------------------------------------------------------------------
# Phase D: Feature contract, checkpoint validation, round-trip, and FastAPI
# ---------------------------------------------------------------------------

def _make_nfv3_rows(
    n_rows: int = 4,
    *,
    hosts: list[str] | None = None,
    timestamps: list[int] | None = None,
    include_label: bool = False,
    seed_offset: int = 0,
) -> list[dict]:
    from directionlab.sequences import NFV3_MODEL_FEATURES

    rows: list[dict] = []
    for i in range(n_rows):
        row = {
            feat: float((i + 1 + seed_offset) * (j + 1))
            for j, feat in enumerate(NFV3_MODEL_FEATURES)
        }
        if hosts is not None:
            row["source_host_id"] = hosts[i]
        if timestamps is not None:
            row["FLOW_START_MILLISECONDS"] = timestamps[i]
            row["FLOW_END_MILLISECONDS"] = timestamps[i] + 10
        if include_label:
            row["label_binary"] = int(i % 2)
        rows.append(row)
    return rows


def _make_nfv3_checkpoint(
    path,
    *,
    hidden_dim: int = 16,
    dropout: float = 0.1,
    dilations: tuple[int, ...] = (1, 2, 4, 8),
    history: int = 4,
    input_dim: int = 27,
    classes: int = 2,
    calibrated_threshold: float | None = 0.5,
    feature_columns: list[str] | None = None,
    include_config: bool = True,
    scaler_dim: int | None = None,
):
    from directionlab.models import DirectionalThreatModel
    from directionlab.sequences import NFV3_FEATURE_CONTRACT_VERSION, NFV3_MODEL_FEATURES

    cols = list(NFV3_MODEL_FEATURES) if feature_columns is None else list(feature_columns)
    s_dim = len(cols) if scaler_dim is None else scaler_dim
    model = DirectionalThreatModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        classes=classes,
        dropout=dropout,
        dilations=dilations,
    )
    payload: dict = {
        "model": model.state_dict(),
        "feature_columns": cols,
        "scaler_mean": [0.0] * s_dim,
        "scaler_scale": [1.0] * s_dim,
        "results": {},
    }
    if calibrated_threshold is not None:
        payload["results"]["calibrated_threshold"] = calibrated_threshold
    if include_config:
        payload["config"] = {
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "classes": classes,
            "dropout": dropout,
            "dilations": list(dilations),
            "history": history,
            "feature_contract_version": NFV3_FEATURE_CONTRACT_VERSION,
        }
    else:
        payload["config"] = {"history": history}
    torch.save(payload, path)
    return path


def _build_multipart_csv(filename: str, content: bytes, field_name: str = "file") -> tuple[bytes, dict[str, str]]:
    boundary = "----DirectionLabTestBoundary7MA4YWxkTrZu0gW"
    parts = [
        f"--{boundary}\r\n".encode("ascii"),
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8"),
        b"Content-Type: text/csv\r\n\r\n",
        content,
        f"\r\n--{boundary}--\r\n".encode("ascii"),
    ]
    body = b"".join(parts)
    headers = {
        "content-type": f"multipart/form-data; boundary={boundary}",
        "content-length": str(len(body)),
    }
    return body, headers


def _asgi_call(app, method: str, path: str, *, body: bytes = b"", headers: dict[str, str] | None = None):
    import json
    import anyio

    raw_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1"))
        for k, v in (headers or {}).items()
    ]

    async def _run():
        sent = False
        status_code = 500
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": raw_headers,
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 12345),
        }

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status_code, resp_headers
            if message["type"] == "http.response.start":
                status_code = message["status"]
                resp_headers = {
                    k.decode("latin-1").lower(): v.decode("latin-1")
                    for k, v in message.get("headers", [])
                }
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await app(scope, receive, send)
        raw_body = b"".join(chunks)
        parsed_json = None
        if "application/json" in resp_headers.get("content-type", ""):
            parsed_json = json.loads(raw_body.decode("utf-8"))
        return status_code, resp_headers, raw_body, parsed_json

    return anyio.run(_run)


def test_nfv3_schema_contract_missing_features_and_extra_columns(tmp_path):
    from directionlab.dataset_support import inspect_csv
    from directionlab.predict_nfv3 import load_input, run_prediction
    from directionlab.sequences import NFV3_MODEL_FEATURES
    from directionlab.train_nfv3 import load_split

    # Missing one required feature must fail schema inspection, train load_split, and predict load_input.
    rows = _make_nfv3_rows(3, hosts=["h1", "h1", "h1"], timestamps=[10, 20, 30], include_label=True)
    missing_df = pd.DataFrame(rows).drop(columns=[NFV3_MODEL_FEATURES[0]])
    missing_csv = tmp_path / "missing_feature.csv"
    missing_df.to_csv(missing_csv, index=False)

    info = inspect_csv(missing_csv)
    assert info["compatible_with_current_nfv3_schema"] is False
    assert NFV3_MODEL_FEATURES[0] in info["missing_nfv3_features"]

    for fn in (load_split, load_input):
        try:
            fn(missing_csv)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected {fn.__name__} to reject missing required NFv3 feature")

    # Unrelated extra columns must be ignored without altering the 27-feature vector.
    extra_df = pd.DataFrame(rows)
    extra_df["EXTRA_UNRELATED_COL"] = [999.0, 888.0, 777.0]
    extra_df["NOTES"] = ["a", "b", "c"]
    extra_csv = tmp_path / "extra_cols.csv"
    extra_df.to_csv(extra_csv, index=False)

    x_train, y_train, _, _, cols_train, _ = load_split(extra_csv)
    assert len(cols_train) == 27
    assert cols_train == list(NFV3_MODEL_FEATURES)
    assert x_train.shape == (3, 27)
    assert y_train.tolist() == [0.0, 1.0, 0.0]

    ckpt_path = _make_nfv3_checkpoint(tmp_path / "valid_27.pt")
    out_csv = tmp_path / "preds_extra.csv"
    summary = run_prediction(extra_csv, checkpoint_path=ckpt_path, output_path=out_csv)
    assert summary["feature_count"] == 27
    assert "EXTRA_UNRELATED_COL" in summary["ignored_extra_columns"]
    assert "NOTES" in summary["ignored_extra_columns"]


def test_header_normalization_and_ambiguous_duplicates(tmp_path):
    from directionlab.dataset_support import inspect_csv
    from directionlab.predict_nfv3 import load_input
    from directionlab.train_nfv3 import load_split

    rows = _make_nfv3_rows(2, hosts=["h1", "h1"], timestamps=[100, 200], include_label=True)
    df = pd.DataFrame(rows)
    # Non-canonical case & whitespace variants should normalize cleanly.
    df = df.rename(columns={"PROTOCOL": " protocol ", "L7_PROTO": " l7_proto\t", "label_binary": " label_binary "})
    norm_csv = tmp_path / "normalized_headers.csv"
    df.to_csv(norm_csv, index=False)

    info = inspect_csv(norm_csv)
    assert info["compatible_with_current_nfv3_schema"] is True
    assert info["has_nfv3_timestamps"] is True
    assert info["has_source_host_id"] is True

    x_train, y_train, _, _, cols_train, _ = load_split(norm_csv)
    assert x_train.shape == (2, 27)
    assert cols_train[0] == "PROTOCOL"
    assert cols_train[1] == "L7_PROTO"
    assert y_train.tolist() == [0.0, 1.0]

    raw_df, _, x_in, _, _, _, _ = load_input(norm_csv)
    assert len(raw_df) == 2
    assert x_in.shape == (2, 27)

    # Ambiguous duplicate headers after normalization must be rejected cleanly.
    dup_csv = tmp_path / "duplicate_normalized.csv"
    with dup_csv.open("w", encoding="utf-8") as handle:
        headers = list(df.columns) + ["L7_PROTO"]
        handle.write(",".join(headers) + "\n")
        handle.write(",".join(["1"] * len(headers)) + "\n")

    for fn in (inspect_csv, load_split, load_input):
        try:
            fn(dup_csv)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected {fn.__name__} to reject ambiguous duplicate headers")


def test_checkpoint_validation_rejects_defective_and_legacy_checkpoints(tmp_path):
    from directionlab.predict_nfv3 import load_checkpoint
    from directionlab.sequences import NFV3_MODEL_FEATURES

    device = torch.device("cpu")

    cases = [
        ("missing_config.pt", {"include_config": False}),
        ("missing_threshold.pt", {"calibrated_threshold": None}),
        ("invalid_threshold.pt", {"calibrated_threshold": 1.5}),
        ("scaler_mismatch.pt", {"scaler_dim": 26}),
        ("wrong_order.pt", {"feature_columns": list(reversed(NFV3_MODEL_FEATURES))}),
        (
            "legacy_29.pt",
            {
                "input_dim": 29,
                "feature_columns": list(NFV3_MODEL_FEATURES)
                + ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"],
                "scaler_dim": 29,
            },
        ),
    ]
    for filename, kwargs in cases:
        ckpt = _make_nfv3_checkpoint(tmp_path / filename, **kwargs)
        try:
            load_checkpoint(ckpt, device)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected load_checkpoint to reject {filename}")


def test_host_isolated_and_hostless_inference_warnings_and_alignment(tmp_path):
    from directionlab.predict_nfv3 import run_prediction

    ckpt = _make_nfv3_checkpoint(tmp_path / "model.pt", history=4)

    # Interleaved unsorted rows from two distinct hosts: row alignment must match input order.
    rows = _make_nfv3_rows(
        4,
        hosts=["hostB", "hostA", "hostB", "hostA"],
        timestamps=[200, 100, 100, 200],
        seed_offset=2,
    )
    df = pd.DataFrame(rows)
    df["RECORD_TAG"] = ["B200", "A100", "B100", "A200"]
    in_csv = tmp_path / "interleaved_hosts.csv"
    df.to_csv(in_csv, index=False)

    out_hosts = tmp_path / "preds_hosts.csv"
    summary_hosts = run_prediction(in_csv, checkpoint_path=ckpt, output_path=out_hosts)
    assert summary_hosts["host_isolated_temporal"] is True
    assert summary_hosts["temporal_context_available"] is True
    assert summary_hosts["used_single_record_fallback"] is False
    assert summary_hosts["calibration_transfer_warning"] is None
    pred_hosts = pd.read_csv(out_hosts)
    assert pred_hosts["source_row_index"].tolist() == [0, 1, 2, 3]
    assert pred_hosts["source_host_id"].tolist() == ["hostB", "hostA", "hostB", "hostA"]
    assert pred_hosts["RECORD_TAG"].tolist() == ["B200", "A100", "B100", "A200"]

    # Permuting input row order must yield identical threat_score per RECORD_TAG while
    # updating source_row_index to match the permuted CSV's 0-based row positions.
    reordered_csv = tmp_path / "interleaved_reordered.csv"
    df.iloc[[2, 0, 3, 1]].to_csv(reordered_csv, index=False)
    out_reordered = tmp_path / "preds_reordered.csv"
    run_prediction(reordered_csv, checkpoint_path=ckpt, output_path=out_reordered)
    pred_reordered = pd.read_csv(out_reordered)
    assert pred_reordered["source_row_index"].tolist() == [0, 1, 2, 3]
    assert pred_reordered["RECORD_TAG"].tolist() == ["B100", "B200", "A200", "A100"]
    np.testing.assert_allclose(
        pred_reordered.set_index("RECORD_TAG")["threat_score"].loc[["B200", "A100", "B100", "A200"]],
        pred_hosts.set_index("RECORD_TAG")["threat_score"].loc[["B200", "A100", "B100", "A200"]],
        atol=1e-6,
    )

    # Hostless input must fall back cleanly with explicit warning metadata.
    hostless_df = df.drop(columns=["source_host_id"])
    hostless_csv = tmp_path / "hostless.csv"
    hostless_df.to_csv(hostless_csv, index=False)
    out_hostless = tmp_path / "preds_hostless.csv"
    summary_hostless = run_prediction(hostless_csv, checkpoint_path=ckpt, output_path=out_hostless)
    assert summary_hostless["temporal_context_available"] is False
    assert summary_hostless["host_isolated_temporal"] is False
    assert summary_hostless["used_single_record_fallback"] is True
    assert summary_hostless["calibration_transfer_warning"]


def test_train_nfv3_and_predict_nfv3_end_to_end_synthetic(tmp_path):
    from directionlab.predict_nfv3 import load_checkpoint, run_prediction
    from directionlab.sequences import NFV3_FEATURE_CONTRACT_VERSION, NFV3_MODEL_FEATURES
    from directionlab.train_nfv3 import train_nfv3

    data_root = tmp_path / "nfv3_synth"
    data_root.mkdir()
    out_dir = tmp_path / "nfv3_ckpt"

    for split_name, seed_offset, n_rows in [
        ("train", 0, 16),
        ("calibration", 20, 8),
        ("test", 40, 8),
    ]:
        hosts = [f"{split_name}_h{i % 2}" for i in range(n_rows)]
        timestamps = [1000 + i * 10 for i in range(n_rows)]
        rows = _make_nfv3_rows(
            n_rows,
            hosts=hosts,
            timestamps=timestamps,
            include_label=True,
            seed_offset=seed_offset,
        )
        pd.DataFrame(rows).to_csv(data_root / f"{split_name}.csv", index=False)

    results = train_nfv3(
        data_root=data_root,
        output_dir=out_dir,
        epochs=1,
        batch_size=4,
        history=3,
        hidden_dim=12,
        dropout=0.2,
        dilations=(1, 2),
    )
    ckpt_path = out_dir / "model.pt"
    assert ckpt_path.is_file()
    assert results["feature_contract_version"] == NFV3_FEATURE_CONTRACT_VERSION
    assert results["feature_count"] == 27

    loaded = load_checkpoint(ckpt_path, torch.device("cpu"))
    assert loaded["feature_columns"] == list(NFV3_MODEL_FEATURES)
    assert loaded["config"]["hidden_dim"] == 12
    assert loaded["config"]["dropout"] == 0.2
    assert tuple(loaded["config"]["dilations"]) == (1, 2)
    assert loaded["config"]["history"] == 3

    pred_out = tmp_path / "roundtrip_preds.csv"
    pred_summary = run_prediction(data_root / "test.csv", checkpoint_path=ckpt_path, output_path=pred_out)
    assert pred_summary["prediction_rows"] == 8
    pred_df = pd.read_csv(pred_out)
    assert len(pred_df) == 8
    assert set(pred_df["prediction"].unique()).issubset({"ATTACK", "BENIGN"})


def test_api_health_and_nfv3_predict_and_download(tmp_path, monkeypatch):
    import directionlab.api as api

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(api, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(api, "UGR16_MODEL", tmp_path / "missing_ugr16.joblib")

    # 1) Missing checkpoint -> /health returns 503 degraded.
    missing_ckpt = tmp_path / "does_not_exist.pt"
    monkeypatch.setattr(api, "DEFAULT_CHECKPOINT", missing_ckpt)
    status, _, _, payload = _asgi_call(api.app, "GET", "/health")
    assert status == 503
    assert payload["status"] == "degraded"
    assert payload["checkpoint_exists"] is False
    assert payload["checkpoint_compatible"] is False

    # 2) Legacy 29-feature checkpoint -> /health 503 degraded and /predict 503.
    from directionlab.sequences import NFV3_MODEL_FEATURES

    legacy_ckpt = _make_nfv3_checkpoint(
        tmp_path / "legacy_29.pt",
        input_dim=29,
        feature_columns=list(NFV3_MODEL_FEATURES)
        + ["FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"],
        scaler_dim=29,
    )
    monkeypatch.setattr(api, "DEFAULT_CHECKPOINT", legacy_ckpt)
    status, _, _, payload = _asgi_call(api.app, "GET", "/health")
    assert status == 503
    assert payload["status"] == "degraded"
    assert payload["checkpoint_exists"] is True
    assert payload["checkpoint_compatible"] is False

    valid_csv_bytes = (
        pd.DataFrame(_make_nfv3_rows(4, hosts=["h1", "h1", "h2", "h2"], timestamps=[10, 20, 15, 25]))
        .to_csv(index=False)
        .encode("utf-8")
    )
    body, headers = _build_multipart_csv("nfv3_valid.csv", valid_csv_bytes)
    status, _, _, payload = _asgi_call(api.app, "POST", "/predict", body=body, headers=headers)
    assert status == 503

    # 3) Valid 27-feature checkpoint -> /health 200 ok, /predict 200 + downloadable results.
    valid_ckpt = _make_nfv3_checkpoint(tmp_path / "valid_27.pt")
    monkeypatch.setattr(api, "DEFAULT_CHECKPOINT", valid_ckpt)
    status, _, _, payload = _asgi_call(api.app, "GET", "/health")
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["checkpoint_compatible"] is True

    status, _, _, payload = _asgi_call(api.app, "POST", "/predict", body=body, headers=headers)
    assert status == 200
    assert payload["status"] == "complete"
    assert payload["summary"]["prediction_rows"] == 4
    dl_status, dl_headers, dl_raw, _ = _asgi_call(api.app, "GET", payload["download_url"])
    assert dl_status == 200
    assert "text/csv" in dl_headers.get("content-type", "")
    assert b"threat_score" in dl_raw

    # 4) Error handling: invalid schema (422), non-.csv extension (400), malformed UTF-8 (400), oversized (413).
    bad_schema_body, bad_schema_headers = _build_multipart_csv("bad.csv", b"COL_A,COL_B\n1,2\n")
    status, _, _, _ = _asgi_call(api.app, "POST", "/predict", body=bad_schema_body, headers=bad_schema_headers)
    assert status == 422

    bad_ext_body, bad_ext_headers = _build_multipart_csv("not_csv.txt", b"a,b\n1,2\n")
    status, _, _, _ = _asgi_call(api.app, "POST", "/predict", body=bad_ext_body, headers=bad_ext_headers)
    assert status == 400

    bad_utf8_body, bad_utf8_headers = _build_multipart_csv("corrupt.csv", b"\xff\xfe\x00\x01")
    status, _, _, _ = _asgi_call(api.app, "POST", "/predict", body=bad_utf8_body, headers=bad_utf8_headers)
    assert status == 400

    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 32)
    status, _, _, _ = _asgi_call(api.app, "POST", "/predict", body=body, headers=headers)
    assert status == 413


def test_api_ugr16_full_schema_validation_and_empty_csv(tmp_path, monkeypatch):
    import joblib
    from sklearn.ensemble import IsolationForest
    import directionlab.api as api

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(api, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(api, "DEFAULT_CHECKPOINT", _make_nfv3_checkpoint(tmp_path / "valid_27.pt"))

    features = ["srcip_private", "dport_http", "protocol_tcp"] + [f"f_{i}" for i in range(131)]
    rng = np.random.default_rng(7)
    train_df = pd.DataFrame(rng.uniform(0.0, 10.0, size=(20, len(features))), columns=features)
    iso = IsolationForest(n_estimators=10, random_state=7).fit(np.log1p(train_df))
    ugr_model_path = tmp_path / "ugr16_model.joblib"
    joblib.dump({"model": iso, "features": features}, ugr_model_path)
    monkeypatch.setattr(api, "UGR16_MODEL", ugr_model_path)

    # 1) Valid 134-feature UGR16 CSV with Row column -> 200 complete.
    ugr_valid = train_df.iloc[:3].copy()
    ugr_valid.insert(0, "Row", ["2026-01-01 00:00:00", "2026-01-01 00:01:00", "2026-01-01 00:02:00"])
    body, headers = _build_multipart_csv("ugr_valid.csv", ugr_valid.to_csv(index=False).encode("utf-8"))
    status, _, _, payload = _asgi_call(api.app, "POST", "/predict", body=body, headers=headers)
    assert status == 200
    assert payload["summary"]["rows_scored"] == 3
    assert payload["summary"]["features_used"] == 134

    # 2) Partial UGR16 CSV (signature columns present, remaining features missing) -> 422.
    partial_df = ugr_valid[["Row", "srcip_private", "dport_http", "protocol_tcp"]]
    p_body, p_headers = _build_multipart_csv("ugr_partial.csv", partial_df.to_csv(index=False).encode("utf-8"))
    status, _, _, payload = _asgi_call(api.app, "POST", "/predict", body=p_body, headers=p_headers)
    assert status == 422

    # 3) Header-only UGR16 CSV (0 data rows) -> 422.
    empty_df = ugr_valid.iloc[0:0]
    e_body, e_headers = _build_multipart_csv("ugr_empty.csv", empty_df.to_csv(index=False).encode("utf-8"))
    status, _, _, payload = _asgi_call(api.app, "POST", "/predict", body=e_body, headers=e_headers)
    assert status == 422


def test_api_default_27f_checkpoint_health_frontend_and_labeled_eval(tmp_path, monkeypatch):
    from pathlib import Path
    import io
    import directionlab.api as api

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    monkeypatch.setattr(api, "RESULTS_DIR", results_dir)

    expected_default = Path(api.PROJECT_ROOT) / "reports" / "nfv3_27f" / "fold_01" / "model.pt"
    assert api.DEFAULT_CHECKPOINT == expected_default
    assert expected_default.is_file()

    # 1) Default /health uses the corrected 27-feature checkpoint and passes.
    status, _, _, payload = _asgi_call(api.app, "GET", "/health")
    assert status == 200
    assert payload["status"] == "ok"
    assert payload["checkpoint_compatible"] is True
    assert payload["feature_contract_version"] == "2.0.0-nfv3-27f"
    assert payload["feature_count"] == 27

    # 2) Frontend dashboard expects 27 features (no legacy 29-feature copy).
    app_status, _, app_raw, _ = _asgi_call(api.app, "GET", "/app")
    assert app_status == 200
    app_html = app_raw.decode("utf-8")
    assert "27 canonical directional" in app_html
    assert "2.0.0-nfv3-27f" in app_html
    assert "29 input features" not in app_html

    # 3) Run actual inference on a small sample of data/fresh_test.csv.
    fresh_path = Path(api.PROJECT_ROOT) / "data" / "fresh_test.csv"
    assert fresh_path.is_file()
    sample_df = pd.read_csv(fresh_path, nrows=20)
    sample_bytes = sample_df.to_csv(index=False).encode("utf-8")
    body, headers = _build_multipart_csv("fresh_sample.csv", sample_bytes)
    status, _, _, pred_payload = _asgi_call(api.app, "POST", "/predict", body=body, headers=headers)
    assert status == 200
    assert pred_payload["summary"]["prediction_rows"] == 20
    assert (
        pred_payload["summary"]["attack_predictions"]
        + pred_payload["summary"]["benign_predictions"]
        == 20
    )
    assert pred_payload["summary"]["evaluation"] is None
    assert pred_payload["summary"]["temporal_context_available"] is False

    dl_status, _, dl_raw, _ = _asgi_call(api.app, "GET", pred_payload["download_url"])
    assert dl_status == 200
    dl_df = pd.read_csv(io.BytesIO(dl_raw))
    assert len(dl_df) == 20
    assert dl_df["source_row_index"].tolist() == list(range(20))

    # 4) Labeled CSV preserves ground-truth labels, row alignment, and evaluation metrics.
    labeled_rows = _make_nfv3_rows(
        6,
        hosts=["hB", "hA", "hB", "hA", "hB", "hA"],
        timestamps=[300, 100, 100, 200, 200, 300],
        include_label=True,
        seed_offset=3,
    )
    labeled_df = pd.DataFrame(labeled_rows)
    l_body, l_headers = _build_multipart_csv(
        "labeled_sample.csv", labeled_df.to_csv(index=False).encode("utf-8")
    )
    status, _, _, eval_payload = _asgi_call(api.app, "POST", "/predict", body=l_body, headers=l_headers)
    assert status == 200
    ev = eval_payload["summary"]["evaluation"]
    assert ev is not None
    assert ev["ground_truth_column"] == "label_binary"
    assert ev["rows_evaluated"] == 6
    assert ev["tp"] + ev["fp"] + ev["tn"] + ev["fn"] == 6
    assert 0.0 <= ev["precision"] <= 1.0
    assert 0.0 <= ev["recall"] <= 1.0
    assert 0.0 <= ev["f1"] <= 1.0

    dl2_status, _, dl2_raw, _ = _asgi_call(api.app, "GET", eval_payload["download_url"])
    assert dl2_status == 200
    dl2_df = pd.read_csv(io.BytesIO(dl2_raw))
    assert dl2_df["source_row_index"].tolist() == [0, 1, 2, 3, 4, 5]
    assert dl2_df["label_binary"].tolist() == labeled_df["label_binary"].tolist()
    assert dl2_df["source_host_id"].tolist() == labeled_df["source_host_id"].tolist()


# ---------------------------------------------------------------------------
# Experimental 3.x categorical feature contracts & 12-fold evaluation
# ---------------------------------------------------------------------------

def test_l7_proto_canonical_formatter_parity_and_collisions(tmp_path):
    from directionlab.nfv3_preprocessing import (
        NA_TOKEN,
        format_l7_proto_token,
        read_csv_with_raw_categoricals,
    )
    from directionlab.sequences import NFV3_MODEL_FEATURES

    assert format_l7_proto_token("7.5") == "7.5"
    assert format_l7_proto_token(7.5) == "7.5"
    assert format_l7_proto_token("7.37") == "7.37"
    assert format_l7_proto_token(7.37) == "7.37"
    assert format_l7_proto_token("7.126") == "7.126"
    assert format_l7_proto_token(np.float64(7.126)) == "7.126"
    assert format_l7_proto_token("7.0") == "7"
    assert format_l7_proto_token("0") == "0"
    assert format_l7_proto_token(0.0) == "0"
    assert format_l7_proto_token("") == NA_TOKEN
    assert format_l7_proto_token(np.nan) == NA_TOKEN
    assert format_l7_proto_token("-1") == NA_TOKEN

    # Avoid 6-decimal rounding collisions when raw strings are preserved.
    assert format_l7_proto_token("7.1234561") == "7.1234561"
    assert format_l7_proto_token("7.1234562") == "7.1234562"
    assert format_l7_proto_token("7.1234561") != format_l7_proto_token("7.1234562")
    # Demonstrate binary float32 imprecision if raw string preservation were bypassed.
    assert format_l7_proto_token(float(np.float32(7.126))) != "7.126"

    # CSV reader preserves exact decimal strings prior to float conversion.
    rows = _make_nfv3_rows(3, hosts=["h1", "h1", "h1"], timestamps=[10, 20, 30])
    df = pd.DataFrame(rows)
    df["L7_PROTO"] = ["7.5", "7.37", "7.126"]
    csv_path = tmp_path / "l7_strings.csv"
    df.to_csv(csv_path, index=False)

    raw_df, _, _ = read_csv_with_raw_categoricals(
        csv_path,
        required_features=NFV3_MODEL_FEATURES,
        categorical_columns=["L7_PROTO"],
    )
    assert [format_l7_proto_token(v) for v in raw_df["L7_PROTO"].tolist()] == ["7.5", "7.37", "7.126"]


def test_categorical_zero_na_unk_icmp_masking_and_sorted_vocabularies(tmp_path):
    from directionlab.dataset_support import inspect_csv_for_contract
    from directionlab.nfv3_preprocessing import (
        NA_TOKEN,
        UNK_TOKEN,
        FeaturePreprocessor,
        read_csv_with_raw_categoricals,
    )
    from directionlab.sequences import get_contract_required_features

    # Build a synthetic training CSV with explicit 0s, missing cells, and TCP ICMP artifacts.
    rows = _make_nfv3_rows(8, hosts=["h1"] * 8, timestamps=[i * 10 for i in range(8)])
    for i, r in enumerate(rows):
        r["PROTOCOL"] = [0, 1, 1, 6, 17, 6, 1, 6][i]
        r["L7_PROTO"] = ["0", "7.5", "7.37", "7.126", "37", "", "7.37", "0"][i]
        r["FTP_COMMAND_RET_CODE"] = [0, 0, 220, 230, 0, 220, 0, 0][i]
        r["DNS_QUERY_TYPE"] = [0, 0, 0, 0, 1, 28, 0, 0][i]
        # Row 1: valid ICMP type 0; Row 2: valid ICMP type 8; Row 6: NaN ICMP on ICMP; Rows 3,5,7: TCP ICMP artifact
        r["ICMP_IPV4_TYPE"] = [0, 0, 8, 199, 0, 56, np.nan, 212][i]

    df = pd.DataFrame(rows)
    df.loc[5, "PROTOCOL"] = np.nan
    train_csv = tmp_path / "train_cat.csv"
    df.to_csv(train_csv, index=False)

    contract = "3.2.1-nfv3-cat-icmp-masked"
    req_feats = get_contract_required_features(contract)
    cat_cols = ["PROTOCOL", "L7_PROTO", "FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE", "ICMP_IPV4_TYPE"]
    raw_train, _, _ = read_csv_with_raw_categoricals(
        train_csv,
        required_features=req_feats,
        categorical_columns=cat_cols,
    )

    prep = FeaturePreprocessor.fit(
        raw_train,
        contract,
        min_counts={"PROTOCOL": 1, "L7_PROTO": 1, "FTP_COMMAND_RET_CODE": 1, "DNS_QUERY_TYPE": 1, "ICMP_IPV4_TYPE": 1},
    )

    spec_map = {s.column: s for s in prep.categorical_specs}
    # PROTOCOL sorted numerically, preserves "0" as valid token, ends with [<NA>, <UNK>].
    assert spec_map["PROTOCOL"].tokens == ("0", "1", "6", "17", NA_TOKEN, UNK_TOKEN)
    # L7_PROTO sorted numerically by Decimal (7.126 < 7.37 < 7.5), preserves "0" separately from <NA>.
    assert spec_map["L7_PROTO"].tokens == ("0", "7.126", "7.37", "7.5", "37", NA_TOKEN, UNK_TOKEN)
    # FTP and DNS map 0 -> <NA> and retain sorted positive codes.
    assert spec_map["FTP_COMMAND_RET_CODE"].tokens == ("220", "230", NA_TOKEN, UNK_TOKEN)
    assert spec_map["DNS_QUERY_TYPE"].tokens == ("1", "28", NA_TOKEN, UNK_TOKEN)
    # Masked ICMP keeps "0" and "8" from PROTOCOL == 1 rows, ignoring TCP 199/56/212 and ICMP NaN.
    assert spec_map["ICMP_IPV4_TYPE"].tokens == ("0", "8", NA_TOKEN, UNK_TOKEN)

    # Transform inference rows with unseen values and verify exact routing.
    eval_rows = _make_nfv3_rows(4, hosts=["h2"] * 4, timestamps=[10, 20, 30, 40])
    # Row 0: PROTOCOL=0 (valid "0"), L7="999" (unseen <UNK>), FTP=0 (<NA>), DNS=999 (<UNK>), ICMP=8 on TCP (<NA>)
    # Row 1: PROTOCOL=89 (unseen <UNK>), L7=NaN (<NA>), FTP=530 (<UNK>), DNS=0 (<NA>), ICMP=42 on PROTO=1 (<UNK>)
    # Row 2: PROTOCOL=1, ICMP=NaN -> must map to <NA>, NOT "0"!
    # Row 3: PROTOCOL=1, ICMP=0 -> genuine "0"!
    eval_rows[0].update({"PROTOCOL": 0, "L7_PROTO": "999", "FTP_COMMAND_RET_CODE": 0, "DNS_QUERY_TYPE": 999, "ICMP_IPV4_TYPE": 8})
    eval_rows[1].update({"PROTOCOL": 89, "L7_PROTO": np.nan, "FTP_COMMAND_RET_CODE": 530, "DNS_QUERY_TYPE": 0, "ICMP_IPV4_TYPE": 42})
    eval_rows[1]["PROTOCOL"] = 1
    eval_rows[2].update({"PROTOCOL": 1, "L7_PROTO": "7.5", "FTP_COMMAND_RET_CODE": 0, "DNS_QUERY_TYPE": 0, "ICMP_IPV4_TYPE": np.nan})
    eval_rows[3].update({"PROTOCOL": 1, "L7_PROTO": "0", "FTP_COMMAND_RET_CODE": 0, "DNS_QUERY_TYPE": 0, "ICMP_IPV4_TYPE": 0})
    eval_csv = tmp_path / "eval_cat.csv"
    pd.DataFrame(eval_rows).to_csv(eval_csv, index=False)

    raw_eval, _, _ = read_csv_with_raw_categoricals(eval_csv, required_features=req_feats, categorical_columns=cat_cols)
    enc = prep.transform(raw_eval)
    assert enc.shape == (4, prep.encoded_dim)

    name_to_idx = {n: idx for idx, n in enumerate(prep.encoded_feature_names)}
    assert enc[0, name_to_idx["PROTOCOL__0"]] == 1.0
    assert enc[0, name_to_idx["L7_PROTO__<UNK>"]] == 1.0
    assert enc[0, name_to_idx["FTP_COMMAND_RET_CODE__<NA>"]] == 1.0
    assert enc[0, name_to_idx["DNS_QUERY_TYPE__<UNK>"]] == 1.0
    assert enc[0, name_to_idx["ICMP_IPV4_TYPE__<NA>"]] == 1.0  # TCP masked to <NA>
    assert enc[1, name_to_idx["ICMP_IPV4_TYPE__<UNK>"]] == 1.0  # unseen 42 on PROTO=1 -> <UNK>
    assert enc[2, name_to_idx["ICMP_IPV4_TYPE__<NA>"]] == 1.0  # missing ICMP on PROTO=1 -> <NA>, never "0"
    assert enc[3, name_to_idx["ICMP_IPV4_TYPE__0"]] == 1.0     # genuine ICMP type 0 on PROTO=1

    # Ablated schema inspection: dropping DNS_QUERY_ID fails 2.0.0-nfv3-27f, passes 3.1.0-nfv3-cat-no-dnsid.
    no_dnsid_csv = tmp_path / "no_dnsid.csv"
    df.drop(columns=["DNS_QUERY_ID"]).to_csv(no_dnsid_csv, index=False)
    rep_27 = inspect_csv_for_contract(no_dnsid_csv, "2.0.0-nfv3-27f")
    rep_e2 = inspect_csv_for_contract(no_dnsid_csv, "3.1.0-nfv3-cat-no-dnsid")
    assert rep_27["compatible_with_current_nfv3_schema"] is False
    assert rep_e2["target_contract_compatible"] is True


def test_categorical_sequence_left_pad_vs_missing_and_causality(tmp_path):
    from directionlab.models import DirectionalThreatModel
    from directionlab.nfv3_preprocessing import FeaturePreprocessor, read_csv_with_raw_categoricals
    from directionlab.sequences import HostCausalSequenceDataset, get_contract_required_features

    rows = _make_nfv3_rows(4, hosts=["hA", "hA", "hB", "hB"], timestamps=[10, 20, 10, 20])
    # Give hA row 0 all missing categoricals to contrast against left zero-padding.
    rows[0].update({"PROTOCOL": np.nan, "L7_PROTO": np.nan, "FTP_COMMAND_RET_CODE": 0, "DNS_QUERY_TYPE": 0})
    rows[1].update({"PROTOCOL": 6, "L7_PROTO": "7.37", "FTP_COMMAND_RET_CODE": 220, "DNS_QUERY_TYPE": 0})
    rows[2].update({"PROTOCOL": 17, "L7_PROTO": "5", "FTP_COMMAND_RET_CODE": 0, "DNS_QUERY_TYPE": 1})
    rows[3].update({"PROTOCOL": 6, "L7_PROTO": "7.5", "FTP_COMMAND_RET_CODE": 230, "DNS_QUERY_TYPE": 0})
    csv_path = tmp_path / "seq_cat.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    contract = "3.0.0-nfv3-cat-v1"
    raw_df, _, _ = read_csv_with_raw_categoricals(
        csv_path,
        required_features=get_contract_required_features(contract),
        categorical_columns=["PROTOCOL", "L7_PROTO", "FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE"],
    )
    prep = FeaturePreprocessor.fit(
        raw_df,
        contract,
        min_counts={"PROTOCOL": 1, "L7_PROTO": 1, "FTP_COMMAND_RET_CODE": 1, "DNS_QUERY_TYPE": 1},
    )
    x_enc = prep.transform(raw_df)
    n_cont = len(prep.continuous_features)
    hosts = np.array(["hA", "hA", "hB", "hB"])
    ts = np.array([10.0, 20.0, 10.0, 20.0])
    ds = HostCausalSequenceDataset(x_enc, np.zeros(4, dtype=np.float32), hosts, history=4, timestamps=ts)

    # First row of hB (idx=2): slots 0..2 are left-padded (all 0.0), slot 3 is real hB row 0.
    cur_b0, seq_b0, _ = ds[2]
    assert torch.all(seq_b0[:3] == 0.0)
    assert seq_b0[0, n_cont:].sum().item() == 0.0
    assert cur_b0[n_cont:].sum().item() == len(prep.categorical_specs)

    # First row of hA (idx=0) has all-<NA> categoricals -> categorical sum == 4.0, distinct from left-padding 0.0.
    cur_a0, seq_a0, _ = ds[0]
    assert torch.all(seq_a0[:3] == 0.0)
    assert cur_a0[n_cont:].sum().item() == len(prep.categorical_specs)

    # Modifying future row hA[1] must not change hA[0] prediction.
    model = DirectionalThreatModel(input_dim=prep.encoded_dim, hidden_dim=12, classes=2).eval()
    with torch.no_grad():
        out_before = model(cur_a0.unsqueeze(0), seq_a0.unsqueeze(0))["binary_logit"]
    raw_future = raw_df.copy()
    raw_future.loc[1, "L7_PROTO"] = "999"
    raw_future.loc[1, "FLOW_DURATION_MILLISECONDS"] = 999999.0
    ds_fut = HostCausalSequenceDataset(prep.transform(raw_future), np.zeros(4, dtype=np.float32), hosts, history=4, timestamps=ts)
    cur_a0_f, seq_a0_f, _ = ds_fut[0]
    with torch.no_grad():
        out_after = model(cur_a0_f.unsqueeze(0), seq_a0_f.unsqueeze(0))["binary_logit"]
    torch.testing.assert_close(out_before, out_after)


def test_experimental_checkpoint_tampering_and_synthetic_12fold_eval(tmp_path):
    from pathlib import Path
    import shutil
    from directionlab.evaluate_nfv3_12fold import evaluate_experiment_folds
    from directionlab.predict_nfv3 import load_checkpoint, run_prediction
    from directionlab.train_nfv3 import train_nfv3

    folds_root = tmp_path / "folds"
    ckpts_root = tmp_path / "ckpts_e3b"

    def _write_fold_csvs(fold_idx: int) -> Path:
        fold_dir = folds_root / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        for split_name, offset, n_rows, hosts in [
            ("train", 0 + fold_idx, 12, [f"f{fold_idx}_tr_{(i // 2) % 2}" for i in range(12)]),
            ("calibration", 20 + fold_idx, 8, [f"f{fold_idx}_cal_{(i // 2) % 2}" for i in range(8)]),
            ("test", 40 + fold_idx, 8, [f"f{fold_idx}_te_{(i // 2) % 2}" for i in range(8)]),
        ]:
            rows = _make_nfv3_rows(
                n_rows,
                hosts=hosts,
                timestamps=[1000 + i * 10 for i in range(n_rows)],
                include_label=True,
                seed_offset=offset,
            )
            for i, r in enumerate(rows):
                r["PROTOCOL"] = [1, 6, 17, 6][i % 4]
                r["L7_PROTO"] = ["7.37", "7.5", "5", "37"][i % 4]
                r["FTP_COMMAND_RET_CODE"] = [0, 220, 0, 230][i % 4]
                r["DNS_QUERY_TYPE"] = [0, 0, 1, 0][i % 4]
                r["ICMP_IPV4_TYPE"] = [0 if i % 8 == 0 else 8, 199, 0, 56][i % 4]
            df = pd.DataFrame(rows)
            if split_name == "test" and fold_idx == 1:
                df = df.iloc[::-1].reset_index(drop=True)
            df.to_csv(fold_dir / f"{split_name}.csv", index=False)
        return fold_dir

    # Train folds 01 and 02 directly and materialize synthetic checkpoints for folds 03..12.
    for fold_idx in range(1, 13):
        fold_dir = _write_fold_csvs(fold_idx)
        ckpt_dir = ckpts_root / f"fold_{fold_idx:02d}"
        if fold_idx <= 2:
            res = train_nfv3(
                data_root=fold_dir,
                output_dir=ckpt_dir,
                epochs=1,
                batch_size=4,
                history=3,
                hidden_dim=12,
                dropout=0.1,
                dilations=(1, 2),
                max_train=0,
                max_eval=0,
                feature_contract="3.2.1-nfv3-cat-icmp-masked",
                min_counts={"PROTOCOL": 1, "L7_PROTO": 1, "FTP_COMMAND_RET_CODE": 1, "DNS_QUERY_TYPE": 1, "ICMP_IPV4_TYPE": 1},
            )
            assert res["feature_contract_version"] == "3.2.1-nfv3-cat-icmp-masked"
            assert "tp" in res["test_metrics"] and "specificity" in res["test_metrics"]
            assert "test_metrics_at_05" in res
            assert res["test_host_metrics"]["n_benign_hosts"] == 2
            assert res["training_controls"]["optimizer"] == "AdamW"
        else:
            ckpt_dir.mkdir(parents=True)
            shutil.copy2(ckpts_root / "fold_01" / "model.pt", ckpt_dir / "model.pt")

    # Run inference on fold_01 test CSV using trained 3.x checkpoint.
    ckpt_01 = ckpts_root / "fold_01" / "model.pt"
    loaded_01 = load_checkpoint(ckpt_01, torch.device("cpu"))
    assert loaded_01["config"]["input_dim"] == loaded_01["preprocessing"]["encoded_dim"]
    pred_csv = tmp_path / "e3b_preds.csv"
    pred_sum = run_prediction(folds_root / "fold_01" / "test.csv", checkpoint_path=ckpt_01, output_path=pred_csv)
    assert pred_sum["prediction_rows"] == 8
    assert pred_sum["evaluation"]["rows_evaluated"] == 8

    # Reject tampered preprocessing metadata.
    bad_ckpt = tmp_path / "tampered.pt"
    tampered = torch.load(ckpt_01, map_location="cpu", weights_only=False)
    tampered["preprocessing"]["encoded_dim"] += 1
    torch.save(tampered, bad_ckpt)
    try:
        load_checkpoint(bad_ckpt, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected load_checkpoint to reject tampered preprocessing encoded_dim")

    bad_vocab_ckpt = tmp_path / "tampered_vocab.pt"
    tampered2 = torch.load(ckpt_01, map_location="cpu", weights_only=False)
    tampered2["preprocessing"]["categorical_specs"][0]["tokens"].reverse()
    torch.save(tampered2, bad_vocab_ckpt)
    try:
        load_checkpoint(bad_vocab_ckpt, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected load_checkpoint to reject unsorted/tampered categorical vocabulary")

    # Complete 12-fold 100%-row evaluation across all 3 threshold regimes.
    eval_out = tmp_path / "eval_summary"
    report = evaluate_experiment_folds(
        checkpoints_dir=ckpts_root,
        data_root=folds_root,
        output_dir=eval_out,
        target_fpr=0.01,
        batch_size=4,
        expected_contract="3.2.1-nfv3-cat-icmp-masked",
    )
    assert report["fold_count"] == 12
    assert report["contract_version"] == "3.2.1-nfv3-cat-icmp-masked"
    assert set(report["regimes"].keys()) == {"per_fold_calibrated", "fixed_0.5", "global_pooled_calibration"}
    assert report["regimes"]["per_fold_calibrated"]["role"] == "primary"
    assert report["regimes"]["fixed_0.5"]["role"] == "uncalibrated_reference"
    assert report["regimes"]["global_pooled_calibration"]["role"] == "exploratory_comparison_only"
    assert "universal" in report["global_threshold_disclaimer"].lower()

    for reg in report["regimes"].values():
        assert reg["test_benign_host_fpr_summary"]["n_benign_hosts"] == 24
        assert reg["test_macro_summary"]["aggregation_method"] == "macro_fold_unweighted_over_12_folds"
        assert "median" in reg["test_macro_summary"]["f1"]
        assert "auroc" in reg["test_macro_summary"]
        assert "average_precision" in reg["test_macro_summary"]
        pooled = reg["test_pooled_summary"]
        assert pooled["aggregation_method"] == "summed_confusion_counts_across_12_folds"
        assert pooled["rows"] == 96
        assert "auroc" not in pooled and "average_precision" not in pooled
        assert "pooled_ranking_metrics_omitted_reason" in pooled
        for f_rec in reg["test_folds"]:
            assert "achieved_calibration_fpr" in f_rec and "achieved_test_fpr" in f_rec
    assert (eval_out / "evaluation_12fold_summary.json").is_file()
    assert (eval_out / "per_fold_test_metrics.csv").is_file()
    assert (eval_out / "per_host_test_metrics.csv").is_file()

    # Error handling: expected_contract mismatch raises ValueError.
    try:
        evaluate_experiment_folds(
            checkpoints_dir=ckpts_root,
            data_root=folds_root,
            output_dir=tmp_path / "eval_bad_contract",
            expected_contract="3.0.0-nfv3-cat-v1",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected expected_contract mismatch to fail")

    # Error handling: mixed contract versions across folds rejected.
    ckpts_mixed = tmp_path / "ckpts_mixed"
    shutil.copytree(ckpts_root, ckpts_mixed)
    shutil.copy2(_make_nfv3_checkpoint(tmp_path / "e0_fold12.pt"), ckpts_mixed / "fold_12" / "model.pt")
    try:
        evaluate_experiment_folds(
            checkpoints_dir=ckpts_mixed,
            data_root=folds_root,
            output_dir=tmp_path / "eval_mixed",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Expected mixed feature contracts across 12 folds to fail")

    # Error handling: missing fold checkpoint rejected cleanly.
    ckpts_missing = tmp_path / "ckpts_missing"
    shutil.copytree(ckpts_root, ckpts_missing)
    (ckpts_missing / "fold_12" / "model.pt").unlink()
    try:
        evaluate_experiment_folds(
            checkpoints_dir=ckpts_missing,
            data_root=folds_root,
            output_dir=tmp_path / "eval_missing_ckpt",
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected missing fold_12 checkpoint to fail cleanly")

    # Error handling: missing fold data file rejected cleanly.
    folds_missing = tmp_path / "folds_missing"
    shutil.copytree(folds_root, folds_missing)
    (folds_missing / "fold_06" / "test.csv").unlink()
    try:
        evaluate_experiment_folds(
            checkpoints_dir=ckpts_root,
            data_root=folds_missing,
            output_dir=tmp_path / "eval_missing_data",
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected missing fold_06 test.csv to fail cleanly")


def test_preprocessor_rejects_consistent_but_contract_incompatible_metadata(tmp_path):
    from directionlab.models import DirectionalThreatModel
    from directionlab.nfv3_preprocessing import (
        NA_TOKEN,
        UNK_TOKEN,
        FeaturePreprocessor,
        read_csv_with_raw_categoricals,
    )
    from directionlab.predict_nfv3 import load_checkpoint
    from directionlab.sequences import get_contract_required_features

    rows = _make_nfv3_rows(6, hosts=["h1"] * 6, timestamps=[i * 10 for i in range(6)])
    for i, r in enumerate(rows):
        r["PROTOCOL"] = [1, 6, 17, 1, 6, 17][i]
        r["L7_PROTO"] = ["7.5", "37", "5", "7.37", "37", "5"][i]
        r["FTP_COMMAND_RET_CODE"] = [0, 220, 0, 0, 230, 0][i]
        r["DNS_QUERY_TYPE"] = [0, 0, 1, 0, 0, 28][i]
        r["ICMP_IPV4_TYPE"] = [0, 199, 0, 8, 56, 0][i]

    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    contract = "3.2.1-nfv3-cat-icmp-masked"
    cat_cols = ["PROTOCOL", "L7_PROTO", "FTP_COMMAND_RET_CODE", "DNS_QUERY_TYPE", "ICMP_IPV4_TYPE"]
    raw_df, _, _ = read_csv_with_raw_categoricals(
        csv_path,
        required_features=get_contract_required_features(contract),
        categorical_columns=cat_cols,
    )
    valid_prep = FeaturePreprocessor.fit(
        raw_df,
        contract,
        min_counts={"PROTOCOL": 1, "L7_PROTO": 1, "FTP_COMMAND_RET_CODE": 1, "DNS_QUERY_TYPE": 1, "ICMP_IPV4_TYPE": 1},
    )
    base_dict = valid_prep.to_dict()

    def _rebuild_names_and_dim(d: dict) -> dict:
        names = list(d["continuous_features"])
        for spec in d["categorical_specs"]:
            names.extend(f"{spec['column']}__{tok}" for tok in spec["tokens"])
        d["encoded_feature_names"] = names
        d["encoded_dim"] = len(names)
        return d

    # 1) Unknown contract version or baseline 2.0.0-nfv3-27f rejected.
    import copy
    for bad_ver in ("2.0.0-nfv3-27f", "9.9.9-unknown"):
        bad = copy.deepcopy(base_dict)
        bad["feature_contract_version"] = bad_ver
        try:
            FeaturePreprocessor.from_dict(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected rejection for contract_version={bad_ver!r}")

    # 2) Internally consistent payload missing ICMP_IPV4_TYPE categorical spec (moved to continuous).
    moved = copy.deepcopy(base_dict)
    moved["categorical_specs"] = [s for s in moved["categorical_specs"] if s["column"] != "ICMP_IPV4_TYPE"]
    moved["continuous_features"].append("ICMP_IPV4_TYPE")
    moved["scaler_mean"].append(0.0)
    moved["scaler_scale"].append(1.0)
    _rebuild_names_and_dim(moved)
    try:
        FeaturePreprocessor.from_dict(moved)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected rejection when categorical column moved to continuous consistently")

    # 3) Internally consistent payload with swapped categorical column order.
    swapped = copy.deepcopy(base_dict)
    swapped["categorical_specs"][0], swapped["categorical_specs"][1] = (
        swapped["categorical_specs"][1],
        swapped["categorical_specs"][0],
    )
    _rebuild_names_and_dim(swapped)
    try:
        FeaturePreprocessor.from_dict(swapped)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected rejection when categorical_specs order mismatches contract")

    # 4) Internally consistent payload with tampered raw_feature_columns & ablated_features.
    tampered_ablated = copy.deepcopy(base_dict)
    tampered_ablated["ablated_features"] = ["DNS_QUERY_ID"]
    try:
        FeaturePreprocessor.from_dict(tampered_ablated)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected rejection when ablated_features mismatches contract")

    tampered_raw = copy.deepcopy(base_dict)
    tampered_raw["raw_feature_columns"] = list(reversed(tampered_raw["raw_feature_columns"]))
    try:
        FeaturePreprocessor.from_dict(tampered_raw)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected rejection when raw_feature_columns mismatches contract")

    # 5) Internally consistent payload with ICMP masking disabled on 3.2.1-nfv3-cat-icmp-masked,
    # verified both directly and through load_checkpoint().
    unmasked_icmp = copy.deepcopy(base_dict)
    for spec in unmasked_icmp["categorical_specs"]:
        if spec["column"] == "ICMP_IPV4_TYPE":
            spec["protocol_mask"] = None
            spec["formatter"] = "positive_int_zero_na"
            spec["zero_policy"] = "mapped_to_NA"
            spec["tokens"] = ["8", NA_TOKEN, UNK_TOKEN]
    _rebuild_names_and_dim(unmasked_icmp)
    try:
        FeaturePreprocessor.from_dict(unmasked_icmp)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected rejection when ICMP masking config mismatches 3.2.1 contract")

    ckpt_path = tmp_path / "consistent_incompatible.pt"
    bad_model = DirectionalThreatModel(input_dim=unmasked_icmp["encoded_dim"], hidden_dim=8, classes=2)
    torch.save(
        {
            "model": bad_model.state_dict(),
            "config": {
                "input_dim": unmasked_icmp["encoded_dim"],
                "hidden_dim": 8,
                "classes": 2,
                "dropout": 0.1,
                "dilations": [1, 2],
                "history": 4,
                "feature_contract_version": contract,
            },
            "feature_columns": unmasked_icmp["raw_feature_columns"],
            "scaler_mean": unmasked_icmp["scaler_mean"],
            "scaler_scale": unmasked_icmp["scaler_scale"],
            "preprocessing": unmasked_icmp,
            "results": {"calibrated_threshold": 0.5},
        },
        ckpt_path,
    )
    try:
        load_checkpoint(ckpt_path, torch.device("cpu"))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected load_checkpoint to reject contract-incompatible preprocessing metadata")


def test_calibration_threshold_selection_respects_ties_zero_and_small_sets():
    from directionlab.nfv3_preprocessing import (
        compute_binary_evaluation_metrics,
        select_threshold_for_target_fpr,
    )

    # 1) All benign scores tied -> threshold must move strictly above ties so FPR <= target_fpr.
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_tied = np.array([0.2, 0.2, 0.2, 0.2, 0.9, 0.95])
    thr_tied = select_threshold_for_target_fpr(y_true, y_tied, target_fpr=0.25)
    m_tied = compute_binary_evaluation_metrics(y_true, y_tied, thr_tied)
    assert m_tied["false_positive_rate"] <= 0.25
    assert m_tied["false_positive_rate"] == 0.0

    # 2) Partial ties across cutoff boundary -> must skip tied block so achieved FPR <= target_fpr.
    y_true2 = np.array([0, 0, 0, 0, 0, 1])
    y_partial = np.array([0.1, 0.2, 0.3, 0.3, 0.8, 0.95])
    for tfpr in (0.2, 0.4):
        thr = select_threshold_for_target_fpr(y_true2, y_partial, target_fpr=tfpr)
        m = compute_binary_evaluation_metrics(y_true2, y_partial, thr)
        assert m["false_positive_rate"] <= tfpr

    # 3) Small calibration set (N=50 benign, target_fpr=0.01 -> max_fp=0) -> zero FPs allowed.
    benign_small = np.linspace(0.01, 0.9, 50)
    y_small_true = np.concatenate([np.zeros(50), np.ones(5)])
    y_small_prob = np.concatenate([benign_small, np.full(5, 0.99)])
    thr_small = select_threshold_for_target_fpr(y_small_true, y_small_prob, target_fpr=0.01)
    m_small = compute_binary_evaluation_metrics(y_small_true, y_small_prob, thr_small)
    assert m_small["false_positive_rate"] <= 0.01
    assert m_small["false_positive_rate"] == 0.0

    # 4) target_fpr = 0.0 (including max benign score = 1.0) -> achieved FPR == 0.0 under >=.
    y_zero_true = np.array([0, 0, 0, 1])
    y_zero_prob = np.array([0.2, 0.8, 1.0, 1.0])
    thr_zero = select_threshold_for_target_fpr(y_zero_true, y_zero_prob, target_fpr=0.0)
    m_zero = compute_binary_evaluation_metrics(y_zero_true, y_zero_prob, thr_zero)
    assert m_zero["false_positive_rate"] == 0.0

    # 5) target_fpr = 1.0 boundary -> achieved FPR == 1.0 <= 1.0.
    thr_one = select_threshold_for_target_fpr(y_zero_true, y_zero_prob, target_fpr=1.0)
    m_one = compute_binary_evaluation_metrics(y_zero_true, y_zero_prob, thr_one)
    assert m_one["false_positive_rate"] <= 1.0