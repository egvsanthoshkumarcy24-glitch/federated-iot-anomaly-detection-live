"""Automated data-quality and leakage audit for processed N-BaIoT splits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

META = {"label", "attack_category", "_source_file", "_source_row"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), None):
            h.update(chunk)
    return h.hexdigest()


def feature_hashes(df: pd.DataFrame, feature_names: list[str]) -> set[int]:
    return set(pd.util.hash_pandas_object(df[feature_names], index=False).astype("uint64"))


def audit_partition(path: Path, feature_names: list[str]) -> dict:
    df = pd.read_csv(path)
    missing = sorted(set(feature_names) - set(df.columns))
    extra = sorted(set(df.columns) - set(feature_names) - META)
    x = df[feature_names].to_numpy(dtype=np.float64)
    labels = df["label"] if "label" in df else pd.Series(dtype="int64")
    if set(labels.dropna().unique()) - {0, 1}:
        raise ValueError(f"Invalid labels in {path}: {labels.unique()}")

    duplicate_feature_count = int(df.duplicated(feature_names, keep=False).sum())
    duplicate_rows = int(df.duplicated(keep=False).sum())

    return {
        "path": str(path), "sha256": file_sha256(path), "shape": list(df.shape),
        "missing_features": missing, "unexpected_columns": extra,
        "nan_count": int(np.isnan(x).sum()), "infinite_count": int(~np.isfinite(x).sum()),
        "constant_feature_count": int((df[feature_names].nunique(dropna=False) <= 1).sum()),
        "duplicate_feature_rows_including_copies": duplicate_feature_count,
        "duplicate_complete_rows_including_copies": duplicate_rows,
        "label_counts": labels.value_counts(dropna=False).sort_index().astype(int).to_dict(),
        "attack_category_counts": df["attack_category"].value_counts().to_dict()
        if "attack_category" in df else {},
    }


def run_audit(processed_dir: Path) -> dict:
    files = {
        company: {
            split: processed_dir / f"{company}_{split}.csv"
            for split in ("train", "val", "test")
        }
        for company in ("company_a", "company_b")
    }

    first = pd.read_csv(files["company_a"]["train"], nrows=1)
    feature_names = [c for c in first.columns if c not in META]
    frames = {key: pd.read_csv(path) for company, paths in files.items()
              for key, path in ((f"{company}_{split}", p) for split, p in paths.items())}

    partitions = {
        key: audit_partition(path, feature_names)
        for company, paths in files.items()
        for key, path in ((f"{company}_{split}", p) for split, p in paths.items())
    }

    # Exact source-record overlap is stronger than feature-vector overlap and
    # remains detectable even if attack files contain repeated feature vectors.
    sources = {}
    for key, df in frames.items():
        required = {"_source_file", "_source_row"}
        if not required.issubset(df.columns):
            continue
        sources[key] = set(zip(df["_source_file"], df["_source_row"]))

    overlap = []
    keys = list(frames)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            common_features = len(feature_hashes(frames[left], feature_names)
                                  & feature_hashes(frames[right], feature_names))
            common_sources = len(sources.get(left, set()) & sources.get(right, set()))
            overlap.append({
                "left": left, "right": right,
                "common_feature_vectors": common_features,
                "common_source_records": common_sources,
            })

    # Hash-based duplicate feature-vector / conflicting-label check.
    labels_by_hash = {}
    for key, df in frames.items():
        hashes = pd.util.hash_pandas_object(df[feature_names], index=False).astype("uint64")
        for h, label in zip(hashes, df["label"]):
            h = int(h)
            labels_by_hash.setdefault(h, set()).add(int(label))
    conflicts_count = sum(len(labels) > 1 for labels in labels_by_hash.values())

    unresolved = {
        key: {
            "nan_or_infinite": info["nan_count"] + info["infinite_count"] > 0,
            "constant_features": info["constant_feature_count"] > 0,
        }
        for key, info in partitions.items()
    }

    report = {
        "dataset_version": "1.0",
        "feature_count": len(feature_names),
        "feature_names_match_across_partitions": len({tuple(df.columns.tolist()) for df in frames.values()}) == 1,
        "partitions": partitions,
        "pairwise_overlap": overlap,
        "conflicting_label_feature_vectors": conflicts_count,
        "unresolved_partition_issues": unresolved,
        "risk_assessment": {
            "temporal_split": "No timestamps or capture-session identifiers are available. Random row-level deterministic splits are used; temporal generalization is not claimed.",
            "privacy": "Federated updates are exchanged, but raw data is not; no differential privacy or secure aggregation was applied.",
        },
    }

    out_dir = processed_dir.parent / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "leakage_audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    report = run_audit(args.processed_dir)
    serious = any(v["nan_or_infinite"] for v in report["unresolved_partition_issues"].values())
    if serious:
        raise SystemExit("Experiment stopped: NaN or infinite values detected")


if __name__ == "__main__":
    main()
