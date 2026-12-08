"""Rigorous three-company N-BaIoT benchmark.

Creates separate source-provenance splits under data/research and writes
experiments/research_fedavg/. Existing processed/test artifacts are not modified.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, classification_metrics,
                     reconstruction_scores, set_seed, train_autoencoder)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DEVICES = {"company_a": 1, "company_b": 8, "company_c": 2}
CATEGORIES = [
    "gafgyt.combo", "gafgyt.junk", "gafgyt.scan", "gafgyt.tcp", "gafgyt.udp",
    "mirai.ack", "mirai.scan", "mirai.syn", "mirai.udp", "mirai.udpplain",
]


def sample_source(path: Path, n: int, seed: int, category: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if len(df) < n:
        raise ValueError(f"{path.name}: need {n} rows, found {len(df)}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(df), size=n, replace=False)
    df = df.iloc[chosen].copy()
    df["label"] = 0 if category == "benign" else 1
    df["attack_category"] = category
    df["_source_file"] = path.name
    df["_source_row"] = chosen.astype(np.int64)
    return df.reset_index(drop=True)


def prepare_splits(raw_dir: Path, out_dir: Path, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "companies": {}}

    for offset, (company, device) in enumerate(DEVICES.items()):
        benign = sample_source(raw_dir / f"{device}.benign.csv", 4000,
                               seed + offset, "benign")
        train_ben = benign.iloc[:3000].copy()
        val_ben = benign.iloc[3000:3500].copy()
        test_ben = benign.iloc[3500:4000].copy()

        val_attacks, test_attacks = [], []
        attack_categories = []
        for cat_index, category in enumerate(CATEGORIES):
            path = raw_dir / f"{device}.{category}.csv"
            if not path.exists():
                continue
            attack_categories.append(category)
            attack = sample_source(path, 300, seed + 100 + cat_index + offset,
                                   category.replace(".", "_"))
            val_attacks.append(attack.iloc[:150].copy())
            test_attacks.append(attack.iloc[150:300].copy())

        feature_names = [c for c in benign.columns
                         if c not in {"label", "attack_category", "_source_file", "_source_row"}]

        def finish(df: pd.DataFrame, label: int) -> pd.DataFrame:
            df = df.copy()
            df["label"] = label
            if "attack_category" not in df:
                df["attack_category"] = "benign"
            return df[[*feature_names, "label", "attack_category", "_source_file", "_source_row"]]

        train = finish(train_ben, 0)
        val = pd.concat([finish(val_ben, 0), finish(pd.concat(val_attacks, ignore_index=True), 1)],
                        ignore_index=True)
        test = pd.concat([finish(test_ben, 0), finish(pd.concat(test_attacks, ignore_index=True), 1)],
                         ignore_index=True)

        # Source-level and exact-vector integrity checks before writing.
        source_sets = {
            name: set(zip(df["_source_file"], df["_source_row"].astype(int)))
            for name, df in (("train", train), ("val", val), ("test", test))
        }
        overlaps = {}
        for left in ("train", "val", "test"):
            for right in ("train", "val", "test"):
                if left < right:
                    overlaps[f"{left}_vs_{right}_sources"] = len(source_sets[left] & source_sets[right])
        if any(v != 0 for v in overlaps.values()):
            raise RuntimeError(f"Source overlap detected for {company}: {overlaps}")

        frames = {"train": train, "val": val, "test": test}
        for split, df in frames.items():
            df.to_csv(out_dir / f"{company}_{split}.csv", index=False)

        manifest["companies"][company] = {
            "device": device,
            "attack_categories": attack_categories,
            "feature_names": feature_names,
            "shapes": {name: list(df.shape) for name, df in frames.items()},
            "labels": {name: df["label"].value_counts().sort_index().to_dict()
                       for name, df in frames.items()},
            "source_overlaps": overlaps,
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_company(out_dir: Path, company: str, features: list[str]) -> dict:
    out = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(out_dir / f"{company}_{split}.csv")
        x = df[features].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy(dtype=np.int64)
        if not np.isfinite(x).all():
            raise RuntimeError(f"Non-finite values in {company}_{split}")
        out[split] = {"x": x, "y": y, "df": df}
    if not np.all(out["train"]["y"] == 0):
        raise RuntimeError(f"Attack rows found in {company} training data")
    return out


def train_local(clients: dict, features: list[str], seed: int, epochs: int):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16,
                         learning_rate=1e-3, weight_decay=1e-5,
                         batch_size=256, epochs=epochs, patience=5)
    models, scalers, thresholds = {}, {}, {}
    histories = {}
    for company, data in clients.items():
        scaler = StandardScaler().fit(data["train"]["x"])
        train_x = scaler.transform(data["train"]["x"])
        val_x = scaler.transform(data["val"]["x"])
        val_y = data["val"]["y"]
        trained = train_autoencoder(Autoencoder(len(features), 64, 16), train_x,
                                    val_x[val_y == 0], cfg)
        model = trained["model"]
        val_scores = reconstruction_scores(model, val_x)
        thresholds[company] = calibrate_threshold(val_y, val_scores, "f1")
        models[company], scalers[company], histories[company] = model, scaler, trained["history"]
    return models, scalers, thresholds, histories


def train_central(clients: dict, features: list[str], seed: int, epochs: int):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16,
                         learning_rate=1e-3, weight_decay=1e-5,
                         batch_size=256, epochs=epochs, patience=5)
    train_raw = np.concatenate([v["train"]["x"] for v in clients.values()], axis=0)
    scaler = StandardScaler().fit(train_raw)
    train_x = scaler.transform(train_raw)
    val_benign = np.concatenate([
        scaler.transform(v["val"]["x"])[v["val"]["y"] == 0]
        for v in clients.values()
    ], axis=0)
    trained = train_autoencoder(Autoencoder(len(features), 64, 16), train_x,
                                val_benign, cfg)
    model = trained["model"]
    thresholds = {}
    for company, data in clients.items():
        val_x = scaler.transform(data["val"]["x"])
        scores = reconstruction_scores(model, val_x)
        thresholds[company] = calibrate_threshold(data["val"]["y"], scores, "f1")
    return model, scaler, thresholds, trained["history"]


def train_fedavg(clients: dict, features: list[str], seed: int, rounds: int,
                 local_epochs: int):
    set_seed(seed)
    pooled_train = np.concatenate([v["train"]["x"] for v in clients.values()], axis=0)
    scaler = StandardScaler().fit(pooled_train)
    global_model = Autoencoder(len(features), 64, 16)
    logs = []

    for round_id in range(1, rounds + 1):
        updates, sizes, losses = [], [], []
        for company, data in clients.items():
            train_x = scaler.transform(data["train"]["x"])
            val_x = scaler.transform(data["val"]["x"])
            val_y = data["val"]["y"]
            cfg = TrainingConfig(seed=seed + round_id,
                                 hidden_dim=64, latent_dim=16,
                                 learning_rate=1e-3, weight_decay=1e-5,
                                 batch_size=256, epochs=local_epochs, patience=3)
            local = copy.deepcopy(global_model)
            trained = train_autoencoder(local, train_x, val_x[val_y == 0], cfg)
            local_model = trained["model"]
            update = {key: value.detach().cpu().numpy().astype(np.float32)
                      for key, value in local_model.state_dict().items()}
            updates.append(update)
            sizes.append(len(train_x))
            losses.append(float(trained["history"]["train_loss"][-1]))

        total = sum(sizes)
        aggregated = {
            key: sum(update[key] * size for update, size in zip(updates, sizes)) / total
            for key in updates[0]
        }
        global_model.load_state_dict(
            {key: torch.from_numpy(value) for key, value in aggregated.items()}, strict=True
        )
        logs.append({"round": round_id,
                     "participating_clients": len(clients),
                     "mean_client_train_loss": float(np.mean(losses)),
                     "client_training_rows": dict(zip(clients.keys(), sizes))})

    thresholds = {}
    for company, data in clients.items():
        val_x = scaler.transform(data["val"]["x"])
        scores = reconstruction_scores(global_model, val_x)
        thresholds[company] = calibrate_threshold(data["val"]["y"], scores, "f1")
    return global_model, scaler, thresholds, logs


def evaluate_model(model, scaler, data, threshold, out_dir, prefix):
    test_x, test_y, test_df = data["test"]["x"], data["test"]["y"], data["test"]["df"]
    scores = reconstruction_scores(model, scaler.transform(test_x))
    pred = (scores >= threshold).astype(np.int64)
    result = classification_metrics(test_y, pred, scores)

    categories = {}
    for category in sorted(test_df["attack_category"].dropna().unique()):
        if category == "benign":
            continue
        mask = test_df["attack_category"].eq(category).to_numpy()
        if mask.sum():
            categories[category] = classification_metrics(test_y[mask], pred[mask], scores[mask])

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(scores[test_y == 0], bins=50, alpha=.55, density=True, label="benign")
    ax.hist(scores[test_y == 1], bins=50, alpha=.55, density=True, label="attack")
    ax.set_title(prefix)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_errors.png", dpi=150)
    plt.close(fig)

    return result | {"per_attack_category": categories, "threshold": threshold}


def run(seed: int, rounds: int, local_epochs: int, epochs: int):
    raw_dir = ROOT / "data" / "extracted"
    data_dir = ROOT / "data" / "research"
    manifest = prepare_splits(raw_dir, data_dir, seed)
    companies = list(DEVICES)
    feature_names = manifest["companies"]["company_a"]["feature_names"]
    clients = {company: load_company(data_dir, company, feature_names)
               for company in companies}

    exp_dir = ROOT / "experiments" / "research_fedavg" / f"seed-{seed}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    local_models, local_scalers, local_thresholds, local_history = train_local(
        clients, feature_names, seed, epochs
    )
    central_model, central_scaler, central_thresholds, central_history = train_central(
        clients, feature_names, seed, epochs
    )
    fed_model, fed_scaler, fed_thresholds, fed_logs = train_fedavg(
        clients, feature_names, seed, rounds, local_epochs
    )

    report = {"seed": seed, "manifest": manifest,
              "fedavg_rounds": fed_logs,
              "test_results": {}}

    rows = []
    for company in companies:
        data = clients[company]
        local = evaluate_model(local_models[company], local_scalers[company], data,
                               local_thresholds[company]["threshold"], exp_dir,
                               f"{company}_local")
        central = evaluate_model(central_model, central_scaler, data,
                                 central_thresholds[company]["threshold"], exp_dir,
                                 f"{company}_central")
        fed = evaluate_model(fed_model, fed_scaler, data,
                             fed_thresholds[company]["threshold"], exp_dir,
                             f"{company}_fedavg")
        report["test_results"][company] = {
            "local": local, "central": central, "fedavg": fed
        }
        for method, result in (("local", local), ("central", central), ("fedavg", fed)):
            row = {"seed": seed, "company": company, "method": method}
            for metric in ("accuracy", "precision", "recall", "f1", "specificity",
                           "false_positive_rate", "false_negative_rate",
                           "balanced_accuracy", "roc_auc", "pr_auc"):
                row[metric] = result.get(metric)
            rows.append(row)

    pd.DataFrame(rows).to_csv(exp_dir / "comparative_metrics.csv", index=False)
    (exp_dir / "experiment_report.json").write_text(json.dumps(report, indent=2, default=str),
                                                     encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    run(args.seed, args.rounds, args.local_epochs, args.epochs)


if __name__ == "__main__":
    main()
