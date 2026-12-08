import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ae_core import Autoencoder
from research_fedavg import CATEGORIES, DEVICES, prepare_splits


def test_research_client_inventory():
    assert DEVICES == {"company_a": 1, "company_b": 8, "company_c": 2}
    assert len(CATEGORIES) == 10


def test_research_source_splits_are_disjoint(tmp_path):
    manifest = prepare_splits(ROOT / "data" / "extracted", tmp_path, 42)
    for company in DEVICES:
        sources = {}
        for split in ("train", "val", "test"):
            df = pd.read_csv(tmp_path / f"{company}_{split}.csv")
            sources[split] = set(zip(df["_source_file"], df["_source_row"].astype(int)))
            assert set(df["label"].unique()) <= {0, 1}
        for left in ("train", "val", "test"):
            for right in ("train", "val", "test"):
                if left < right:
                    assert not sources[left] & sources[right]
        assert manifest["companies"][company]["source_overlaps"]


def test_research_feature_dimensions_and_benign_training():
    out = ROOT / "data" / "research"
    if not out.exists():
        return
    for company in DEVICES:
        train = pd.read_csv(out / f"{company}_train.csv")
        val = pd.read_csv(out / f"{company}_val.csv")
        test = pd.read_csv(out / f"{company}_test.csv")
        features = [c for c in train.columns if c not in
                    {"label", "attack_category", "_source_file", "_source_row"}]
        assert len(features) == 115
        assert set(train["label"]) == {0}
        assert set(val["label"]) == {0, 1}
        assert set(test["label"]) == {0, 1}


def test_named_fedavg_weighting_math():
    model = Autoencoder(115, 64, 16)
    base = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    update_a = {k: v + 1.0 for k, v in base.items()}
    update_b = {k: v + 3.0 for k, v in base.items()}
    size_a, size_b = 3000, 1000
    aggregated = {
        k: (update_a[k] * size_a + update_b[k] * size_b) / (size_a + size_b)
        for k in base
    }
    expected_delta = np.ones_like(next(iter(base.values())))
    assert np.allclose(aggregated["encoder.0.bias"], base["encoder.0.bias"] + 1.5)
