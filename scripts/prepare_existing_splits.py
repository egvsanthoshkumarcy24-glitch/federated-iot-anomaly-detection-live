"""Fast provenance-aware validation/test preparation from existing processed files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
META = {"label", "attack_category", "_source_file", "_source_row"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), None):
            h.update(chunk)
    return h.hexdigest()


def read_hash_maps(raw_dir: Path, device_id: int, feature_names: list[str]):
    maps = {}
    for category, filename in (("gafgyt_combo", f"{device_id}.gafgyt.combo.csv"),
                               ("mirai_udp", f"{device_id}.mirai.udp.csv"),
                               ("benign", f"{device_id}.benign.csv")):
        source_map = {}
        for chunk_index, chunk in enumerate(pd.read_csv(raw_dir / filename, chunksize=10000)):
            offset = chunk_index * 10000
            hashes = pd.util.hash_pandas_object(chunk[feature_names], index=False).astype("uint64")
            for row, h in enumerate(hashes):
                source_map.setdefault(int(h), (filename, offset + row))
        maps[category] = source_map
    return maps


def prepare_company(raw_dir: Path, processed_dir: Path, company: str, device_id: int) -> dict:
    train = pd.read_csv(processed_dir / f"{company}_train.csv")
    old_test = pd.read_csv(processed_dir / f"{company}_test.csv")
    feature_names = [c for c in train.columns if c not in META]

    train["attack_category"] = "benign"
    train["_source_file"] = f"{device_id}.benign.csv"
    if "_source_row" not in train:
        train["_source_row"] = np.arange(len(train))

    benign_test = old_test.loc[old_test["label"] == 0].copy()
    attacks = old_test.loc[old_test["label"] == 1].copy()

    maps = read_hash_maps(raw_dir, device_id, feature_names)
    attack_hashes = pd.util.hash_pandas_object(attacks[feature_names], index=False).astype("uint64")
    categories = []
    sources = []
    rows = []
    for h in attack_hashes:
        h = int(h)
        if h in maps["gafgyt_combo"]:
            category, source_row = "gafgyt_combo", maps["gafgyt_combo"][h]
        elif h in maps["mirai_udp"]:
            category, source_row = "mirai_udp", maps["mirai_udp"][h]
        else:
            raise ValueError(f"Attack vector in {company} test could not be attributed to a source file")
        categories.append(category); sources.append(source_row[0]); rows.append(source_row[1])
    attacks["attack_category"] = categories
    attacks["_source_file"] = sources
    attacks["_source_row"] = rows

    benign_hashes = pd.util.hash_pandas_object(benign_test[feature_names], index=False).astype("uint64")
    benign_sources = []; benign_rows = []
    for h in benign_hashes:
        h = int(h)
        if h not in maps["benign"]:
            raise ValueError(f"Benign vector in {company} test could not be attributed")
        source = maps["benign"][h]
        benign_sources.append(source[0]); benign_rows.append(source[1])
    benign_test["attack_category"] = "benign"
    benign_test["_source_file"] = benign_sources
    benign_test["_source_row"] = benign_rows

    rng = np.random.default_rng(SEED)
    benign_test = benign_test.iloc[rng.permutation(len(benign_test))].reset_index(drop=True)
    val_benign = benign_test.iloc[:500].copy()
    test_benign = benign_test.iloc[500:].copy()

    val_attack_parts = []
    test_attack_parts = []
    for category in ("gafgyt_combo", "mirai_udp"):
        subset = attacks.loc[attacks["attack_category"] == category].copy()
        subset = subset.iloc[rng.permutation(len(subset))].reset_index(drop=True)
        val_attack_parts.append(subset.iloc[:500].copy())
        test_attack_parts.append(subset.iloc[500:].copy())

    val = pd.concat([val_benign, *val_attack_parts], ignore_index=True)
    test = pd.concat([test_benign, *test_attack_parts], ignore_index=True)

    train_path = processed_dir / f"{company}_train.csv"
    val_path = processed_dir / f"{company}_val.csv"
    test_path = processed_dir / f"{company}_test.csv"

    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)
    test.to_csv(test_path, index=False)

    return {"company": company, "device_id": device_id, "seed": SEED,
            "feature_names": feature_names,
            "shapes": {"train": list(train.shape), "val": list(val.shape), "test": list(test.shape)},
            "labels": {"train": train["label"].value_counts().to_dict(),
                       "val": val["label"].value_counts().to_dict(),
                       "test": test["label"].value_counts().to_dict()},
            "raw_hashes": {filename: sha256(raw_dir / filename)
                           for filename in (f"{device_id}.benign.csv", f"{device_id}.gafgyt.combo.csv",
                                            f"{device_id}.mirai.udp.csv")}}


def main():
    root = Path(".")
    raw = root / "data/extracted"
    processed = root / "data/processed"
    manifest = {"dataset_version": "1.0-existing-processed-reprovenanced", "seed": SEED, "companies": {}}
    for company, device in (("company_a", 1), ("company_b", 8)):
        manifest["companies"][company] = prepare_company(raw, processed, company, device)
    manifest_path = processed / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
