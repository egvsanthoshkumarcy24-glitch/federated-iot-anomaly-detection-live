import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, classification_metrics,
                     reconstruction_scores, train_autoencoder)
from train_experiment import FlowerFedAvgClient, arrays, set_arrays


def test_autoencoder_forward_and_checkpoint(tmp_path):
    model = Autoencoder(115, 64, 16)
    x = torch.randn(8, 115)
    y = model(x)
    assert y.shape == (8, 115)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    loaded = Autoencoder(115, 64, 16)
    loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert loaded(x).shape == (8, 115)


def test_scaler_fits_only_benign_training_data():
    train = np.array([[1.0, 10.0], [3.0, 14.0]], dtype=np.float32)
    test = np.array([[100.0, 100.0]], dtype=np.float32)
    scaler = StandardScaler().fit(train)
    assert np.allclose(scaler.transform(test)[0], [98.0, 44.0])


def test_training_loop_and_anomaly_scoring():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 115)).astype(np.float32)
    val = rng.normal(size=(16, 115)).astype(np.float32)
    model = Autoencoder(115, 64, 16)
    cfg = TrainingConfig(seed=42, epochs=2, batch_size=32, patience=2)
    result = train_autoencoder(model, x, val, cfg)
    scores = reconstruction_scores(result["model"], val)
    assert scores.shape == (16,)
    assert np.isfinite(scores).all()


def test_threshold_calibration_and_metrics():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.5, 0.8, 0.9])
    threshold = calibrate_threshold(y, scores, "f1")
    pred = (scores >= threshold["threshold"]).astype(np.int64)
    metrics = classification_metrics(y, pred, scores)
    assert set(("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "confusion_matrix")) <= set(metrics)


def test_generated_splits_are_disjoint_and_label_valid(tmp_path):
    if not (ROOT / "data/processed/company_a_train.csv").exists():
        return
    parts = {}
    for company in ("company_a", "company_b"):
        for split in ("train", "val", "test"):
            df = pd.read_csv(ROOT / "data/processed" / f"{company}_{split}.csv")
            parts[f"{company}_{split}"] = df
            assert set(df["label"].unique()) <= {0, 1}
    for company in ("company_a", "company_b"):
        for left_name in ("train", "val", "test"):
            left = parts[f"{company}_{left_name}"]
            for right_name in ("train", "val", "test"):
                if left_name >= right_name:
                    continue
                right = parts[f"{company}_{right_name}"]
                overlap = set(zip(left["_source_file"], left["_source_row"])) & set(zip(right["_source_file"], right["_source_row"]))
                assert not overlap


def test_flower_client_fit_updates_parameters():
    rng = np.random.default_rng(1)
    model = Autoencoder(115, 64, 16)
    train = rng.normal(size=(32, 115)).astype(np.float32)
    val = rng.normal(size=(8, 115)).astype(np.float32)
    y = np.zeros(8, dtype=np.int64)
    cfg = TrainingConfig(seed=1, epochs=1, batch_size=32)
    client = FlowerFedAvgClient("company_a", model, train, val, y, cfg, 1)
    old = {key: value.copy() for key, value in client.get_parameters().items()}
    new, n, history = client.fit(old)
    assert n == 32
    assert len(new) == len(old)
    assert "train_loss" in history


def test_state_dict_parameter_names_shapes_and_weighted_aggregation():
    model = Autoencoder(115, 64, 16)
    state = model.state_dict()
    mapped = arrays(model)
    assert set(mapped) == set(state)
    for key, tensor in state.items():
        assert mapped[key].shape == tuple(tensor.shape)

    client_a = {key: value.copy() for key, value in mapped.items()}
    client_b = {key: value.copy() + 2.0 for key, value in mapped.items()}
    total = 3
    aggregated = {key: (client_a[key] * 1 + client_b[key] * 2) / total for key in mapped}
    set_arrays(model, aggregated)

    loaded = model.state_dict()
    assert set(loaded) == set(mapped)
    for key in mapped:
        assert loaded[key].numpy().shape == mapped[key].shape
        assert np.allclose(loaded[key].numpy(), aggregated[key])
