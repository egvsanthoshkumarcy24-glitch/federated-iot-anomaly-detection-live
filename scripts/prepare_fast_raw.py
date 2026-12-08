"""Fast deterministic split generator using bounded raw-file prefixes.

Used only for a local, reproducible experiment; provenance and source rows are retained.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SEED = 42


def sample(path: Path, n: int, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=max(n * 20, n))
    if len(df) < n:
        raise ValueError(f"Need {n} rows from {path.name}, got {len(df)}")
    return df.assign(_source_file=path.name, _source_row=range(len(df))).sample(n=n, random_state=seed).sort_index()


def prepare_company(raw: Path, out: Path, company: str, device: int):
    features = pd.read_csv(raw / f"{device}.benign.csv", nrows=1).columns.tolist()
    benign = sample(raw / f"{device}.benign.csv", 4000, SEED)
    train_ben = benign.iloc[:3000].copy()
    val_ben = benign.iloc[3000:3500].copy()
    test_ben = benign.iloc[3500:4000].copy()

    attack_parts = []
    for offset, (filename, category) in enumerate((
        (f"{device}.gafgyt.combo.csv", "gafgyt_combo"),
        (f"{device}.mirai.udp.csv", "mirai_udp"),
    )):
        attack = sample(raw / filename, 1000, SEED + 100 + offset)
        attack["attack_category"] = category
        attack_parts.append(attack)

    def finish(df, label):
        df = df.copy(); df["label"] = label
        if "attack_category" not in df:
            df["attack_category"] = "benign"
        return df[[*features, "label", "attack_category", "_source_file", "_source_row"]]

    train = finish(train_ben, 0)
    val_attack_parts = []
    test_attack_parts = []
    for attack in attack_parts:
        category = attack["attack_category"].iloc[0]
        val_attack_parts.append(attack.iloc[:500].copy())
        test_attack_parts.append(attack.iloc[500:].copy())
    val_attacks = pd.concat(val_attack_parts, ignore_index=True)
    test_attacks = pd.concat(test_attack_parts, ignore_index=True)

    val = pd.concat([finish(val_ben, 0), finish(val_attacks, 1)], ignore_index=True)
    test = pd.concat([finish(test_ben, 0), finish(test_attacks, 1)], ignore_index=True)

    train_feature_hashes = set(pd.util.hash_pandas_object(train[features], index=False).astype("uint64"))
    for split_df in (val, test):
        hashes = pd.util.hash_pandas_object(split_df[features], index=False).astype("uint64")
        keep = ~pd.Series(hashes).isin(train_feature_hashes)
        if split_df is val:
            val = split_df.loc[keep.to_numpy()].reset_index(drop=True)
        else:
            test = split_df.loc[keep.to_numpy()].reset_index(drop=True)

    train.to_csv(out / f"{company}_train.csv", index=False)
    val.to_csv(out / f"{company}_val.csv", index=False)
    test.to_csv(out / f"{company}_test.csv", index=False)
    return {"feature_names": features, "shapes": {"train": list(train.shape), "val": list(val.shape), "test": list(test.shape)},
            "labels": {"train": train.label.value_counts().to_dict(), "val": val.label.value_counts().to_dict(), "test": test.label.value_counts().to_dict()}}


def main():
    raw = Path("data/extracted"); out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)
    manifest={"dataset_version":"1.1-fast-raw-prefix","seed":SEED,"companies":{}}
    for company,device in (("company_a",1),("company_b",8)):
        manifest["companies"][company]={"company":company,"device_id":device,**prepare_company(raw,out,company,device)}
    (out/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))

if __name__=="__main__": main()
