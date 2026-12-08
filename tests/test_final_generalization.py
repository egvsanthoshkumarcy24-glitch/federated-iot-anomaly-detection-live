import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from final_generalization import (CATEGORIES, DEVICES, near_group_key,
                                  grouped_bootstrap_ci, exact_hashes,
                                  duplicate_aware_new_splits)


def test_supported_inventory_is_complete():
    assert DEVICES == list(range(1, 10))
    assert len(CATEGORIES) == 10


def test_near_grouping_and_exact_hashes_detect_identity():
    df = pd.DataFrame({"a": [1.0001, 1.0001, 2.0], "b": [3.0, 3.0, 4.0]})
    features = ["a", "b"]
    keys = near_group_key(df, features, decimals=3)
    assert keys[0] == keys[1]
    assert len(set(exact_hashes(df, features).tolist())) == 2


def test_duplicate_aware_split_has_no_near_boundary_overlap(tmp_path):
    combined, details = duplicate_aware_new_splits()
    assert "boundary_overlap" in details
    for overlap in details["boundary_overlap"]:
        assert overlap["exact_overlap"] == 0
        assert overlap["near_overlap"] == 0


def test_grouped_bootstrap_ci_returns_bounded_values():
    df = pd.DataFrame({"x": [1.0, 1.0, 2.0, 3.0, 4.0]})
    y = np.array([0, 0, 1, 1, 1])
    pred = np.array([0, 0, 1, 1, 0])
    ci = grouped_bootstrap_ci(df, ["x"], y, pred, resamples=20, seed=42)
    for metric in ("f1", "false_positive_rate", "accuracy"):
        assert 0 <= ci[metric]["ci95_low"] <= ci[metric]["ci95_high"] <= 1
