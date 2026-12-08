"""Fast split fallback using existing processed records only.

This does not read raw source files. It creates disjoint validation/test partitions
and records the limitation for the audit report.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
META = {"label", "attack_category", "_source_file", "_source_row"}


def prepare(processed: Path, company: str):
    train = pd.read_csv(processed / f"{company}_train.csv")
    old_test = pd.read_csv(processed / f"{company}_test.csv")
    feature_names = [c for c in train.columns if c not in META]

    train["attack_category"] = "benign"
    train["_source_file"] = "unknown-existing-processed-train"
    train["_source_row"] = np.arange(len(train))

    benign = old_test.loc[old_test["label"] == 0].copy()
    attack = old_test.loc[old_test["label"] == 1].copy()
    benign = benign.sample(n=len(benign), random_state=SEED).reset_index(drop=True)
    attack = attack.sample(n=len(attack), random_state=SEED).reset_index(drop=True)

    benign_val = benign.iloc[:500].copy()
    benign_test = benign.iloc[500:].copy()
    attack_val = attack.iloc[:1000].copy()
    attack_test = attack.iloc[1000:].copy()

    for df in (benign_val, benign_test, attack_val, attack_test):
        df["attack_category"] = "benign" if int(df["label"].iloc[0]) == 0 else "attack_category_unknown"
        df["_source_file"] = "unknown-existing-processed-test"
        if "_source_row" not in df:
            df["_source_row"] = np.arange(len(df))

    val = pd.concat([benign_val, attack_val], ignore_index=True)
    test = pd.concat([benign_test, attack_test], ignore_index=True)

    train.to_csv(processed / f"{company}_train.csv", index=False)
    val.to_csv(processed / f"{company}_val.csv", index=False)
    test.to_csv(processed / f"{company}_test.csv", index=False)
    return feature_names, train, val, test


def main():
    processed = Path("data/processed")
    manifest = {"dataset_version": "1.0-processed-fallback", "seed": SEED, "companies": {}}
    for company in ("company_a", "company_b"):
        features, train, val, test = prepare(processed, company)
        manifest["companies"][company] = {
            "company": company, "seed": SEED, "feature_names": features,
            "shapes": {"train": list(train.shape), "val": list(val.shape), "test": list(test.shape)},
            "labels": {"train": train.label.value_counts().to_dict(),
                       "val": val.label.value_counts().to_dict(),
                       "test": test.label.value_counts().to_dict()},
            "provenance_limit": "Source rows could not be recovered efficiently; existing processed provenance is unknown.",
        }
    (processed / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
