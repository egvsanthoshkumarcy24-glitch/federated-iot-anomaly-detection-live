"""Create deterministic, provenance-preserving N-BaIoT company splits.

Only benign rows enter training. Validation and test partitions are disjoint,
and attack categories plus raw source provenance are retained as metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import numpy as np

SEED = 42
DEFAULT_DEVICE_IDS = {"company_a": 1, "company_b": 8}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), None):
            h.update(chunk)
    return h.hexdigest()


def load_feature_frame(path: Path) -> pd.DataFrame:
    """Compatibility wrapper for small metadata/header reads."""
    df = pd.read_csv(path, nrows=1)
    df["_source_row"] = 0
    df["_source_file"] = path.name
    return df.iloc[0:0].copy()


def stream_sample(path: Path, n: int, seed: int) -> tuple[pd.DataFrame, list[str]]:
    """Reservoir-sample n rows without loading the full source CSV."""
    rng = np.random.default_rng(seed)
    reservoir = []
    seen = 0
    feature_names = None
    for chunk in pd.read_csv(path, chunksize=10000):
        start_row = seen
        if feature_names is None:
            feature_names = chunk.columns.tolist()
        chunk = chunk.copy()
        chunk["_source_row"] = np.arange(start_row, start_row + len(chunk))
        chunk["_source_file"] = path.name
        for local_row in range(len(chunk)):
            seen += 1
            if len(reservoir) < n:
                reservoir.append(chunk.iloc[[local_row]])
            else:
                replacement = int(rng.integers(0, seen))
                if replacement < n:
                    reservoir[replacement] = chunk.iloc[[local_row]]
    if seen < n:
        raise ValueError(f"Need {n} rows but source has only {seen}")
    df = pd.concat(reservoir, ignore_index=True)
    return df.sort_values("_source_row").copy(), feature_names


def prepare_company(raw_dir: Path, out_dir: Path, company: str, device_id: int,
                    seed: int = SEED) -> dict:
    benign_path = raw_dir / f"{device_id}.benign.csv"
    benign, feature_names = stream_sample(benign_path, 5000, seed)
    train_benign = benign.iloc[:3000].copy()
    val_benign = benign.iloc[3000:4000].copy()
    test_benign = benign.iloc[4000:5000].copy()

    val_attack_parts = []
    test_attack_parts = []
    attack_files = [
        (raw_dir / f"{device_id}.gafgyt.combo.csv", "gafgyt_combo"),
        (raw_dir / f"{device_id}.mirai.udp.csv", "mirai_udp"),
    ]

    for offset, (attack_path, category) in enumerate(attack_files):
        attack, attack_features = stream_sample(attack_path, 1000, seed + 100 + offset)
        if attack_features != feature_names:
            raise ValueError(f"Feature mismatch in {attack_path.name}")
        attack["attack_category"] = category
        val_attack_parts.append(attack.iloc[:500].copy())
        test_attack_parts.append(attack.iloc[500:].copy())

    def finish(df: pd.DataFrame, label: int) -> pd.DataFrame:
        df = df.copy()
        df["label"] = label
        if "attack_category" not in df:
            df["attack_category"] = "benign"
        return df[[*feature_names, "label", "attack_category", "_source_file", "_source_row"]]

    train = finish(train_benign, 0)
    val = pd.concat([
        finish(val_benign, 0),
        finish(pd.concat(val_attack_parts, ignore_index=True), 1),
    ], ignore_index=True)
    test = pd.concat([
        finish(test_benign, 0),
        finish(pd.concat(test_attack_parts, ignore_index=True), 1),
    ], ignore_index=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{company}_train.csv"
    val_path = out_dir / f"{company}_val.csv"
    test_path = out_dir / f"{company}_test.csv"
    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)
    test.to_csv(test_path, index=False)

    return {
        "company": company,
        "device_id": device_id,
        "seed": seed,
        "feature_names": feature_names,
        "paths": {"train": str(train_path), "val": str(val_path), "test": str(test_path)},
        "shapes": {"train": list(train.shape), "val": list(val.shape), "test": list(test.shape)},
        "labels": {
            "train": train["label"].value_counts().sort_index().to_dict(),
            "val": val["label"].value_counts().sort_index().to_dict(),
            "test": test["label"].value_counts().sort_index().to_dict(),
        },
        "raw_hashes": {
            path.name: sha256(path)
            for path in [benign_path, *[p for p, _ in attack_files]]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    manifest = {"dataset_version": "1.0", "seed": args.seed, "companies": {}}
    for company, device_id in DEFAULT_DEVICE_IDS.items():
        manifest["companies"][company] = prepare_company(
            args.raw_dir, args.out_dir, company, device_id, args.seed
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
