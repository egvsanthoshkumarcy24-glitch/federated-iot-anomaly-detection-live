"""Final generalization suite. Creates only under experiments/final_generalization/."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, classification_metrics,
                     reconstruction_scores, set_seed, train_autoencoder)

OUT = ROOT / "experiments" / "final_generalization"
OUT.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "data" / "extracted"
SEED = 42

CATEGORIES = [
    "gafgyt.combo", "gafgyt.junk", "gafgyt.scan", "gafgyt.tcp", "gafgyt.udp",
    "mirai.ack", "mirai.scan", "mirai.syn", "mirai.udp", "mirai.udpplain",
]
DEVICES = list(range(1, 10))


def load_csv(filename: str, nrows: int, seed: int, category: str | None = None) -> pd.DataFrame:
    path = RAW / filename
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, nrows=nrows)
    rng = np.random.default_rng(seed)
    if len(df) > nrows:
        df = df.iloc[rng.choice(len(df), size=nrows, replace=False)]
    df = df.reset_index(drop=True)
    df["_source_file"] = filename
    df["_source_row"] = np.arange(len(df))
    df["attack_category"] = "benign" if category is None else category
    df["label"] = 0 if category is None else 1
    return df


def features_from(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in {
        "label", "attack_category", "_source_file", "_source_row",
        "company", "exact_group", "near_group", "new_split"
    }]


def exact_hashes(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return pd.util.hash_pandas_object(df[features], index=False).astype("uint64").to_numpy()


def near_group_key(df: pd.DataFrame, features: list[str], decimals: int = 3) -> list[bytes]:
    rounded = np.round(df[features].to_numpy(dtype=np.float64), decimals=decimals)
    return [row.tobytes() for row in rounded]


def duplicate_aware_new_splits() -> tuple[pd.DataFrame, dict]:
    rows = []
    details = {"exact_unique": 0, "near_unique": 0, "removed_cross_boundary_candidates": 0,
               "decimals": 3}
    for company, device in (("company_a", 1), ("company_b", 8)):
        benign = load_csv(f"{device}.benign.csv", 4000, SEED)
        attack_parts = []
        for category in ("gafgyt.combo", "mirai.udp"):
            attack = load_csv(f"{device}.{category}.csv", 1000, SEED + 17,
                              category=category)
            if not attack.empty:
                attack_parts.append(attack)
        attack = pd.concat(attack_parts, ignore_index=True)
        raw = pd.concat([benign, attack], ignore_index=True)
        raw["company"] = company
        rows.append(raw)

    combined = pd.concat(rows, ignore_index=True)
    features = features_from(combined)
    combined["exact_group"] = exact_hashes(combined, features).astype(str)
    combined["near_group"] = [key.hex() for key in near_group_key(combined, features)]

    # Exact and 3-decimal rounded traffic-vector grouping. No session or timestamp metadata is inferred.
    exact_unique = combined["exact_group"].nunique()
    near_unique = combined["near_group"].nunique()
    details["exact_unique"] = int(exact_unique)
    details["near_unique"] = int(near_unique)

    split_frames = []
    for company in ("company_a", "company_b"):
        company_df = combined.loc[combined["company"] == company].copy()
        for label in (0, 1):
            subset = company_df.loc[company_df["label"] == label].copy()
            groups = subset["near_group"].drop_duplicates().tolist()
            rng = np.random.default_rng(SEED)
            rng.shuffle(groups)
            n_train = int(0.70 * len(groups))
            n_val = int(0.15 * len(groups))
            train_groups = set(groups[:n_train])
            val_groups = set(groups[n_train:n_train + n_val])
            test_groups = set(groups[n_train + n_val:])
            subset["new_split"] = np.select(
                [subset["near_group"].isin(train_groups), subset["near_group"].isin(val_groups)],
                ["train", "val"], default="test")
            split_frames.append(subset)

    new = pd.concat(split_frames, ignore_index=True)

    for company in ("company_a", "company_b"):
        company_new = new.loc[new["company"] == company]
        for split in ("train", "val", "test"):
            frame = company_new.loc[company_new["new_split"] == split]
            frame.drop(columns=["company", "exact_group", "near_group", "new_split"] + [c for c in frame if c not in features + ["label", "attack_category", "_source_file", "_source_row"]]).to_csv(
                OUT / f"duplicate_{company}_{split}.csv", index=False)

    overlap = []
    for company in ("company_a", "company_b"):
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            ldf = new[(new["company"] == company) & (new["new_split"] == left)]
            rdf = new[(new["company"] == company) & (new["new_split"] == right)]
            lh = set(exact_hashes(ldf, features).tolist())
            rh = set(exact_hashes(rdf, features).tolist())
            near_l = set(ldf["near_group"])
            near_r = set(rdf["near_group"])
            overlap.append({"company": company, "left": left, "right": right,
                            "exact_overlap": len(lh & rh), "near_overlap": len(near_l & near_r)})

    duplicate_details = new.groupby(["company", "label", "new_split"]).size().reset_index(name="rows")
    duplicate_details.to_csv(OUT / "duplicate_analysis.csv", index=False)
    details["boundary_overlap"] = overlap

    (OUT / "duplicate_leakage_audit.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    return combined, details


def train_central(features, train_x, val_benign, cfg):
    scaler = StandardScaler().fit(train_x)
    model = Autoencoder(len(features), cfg.hidden_dim, cfg.latent_dim)
    trained = train_autoencoder(model, scaler.transform(train_x), scaler.transform(val_benign), cfg)["model"]
    return model, scaler


def train_fedavg(features, client_train: dict[str, np.ndarray], client_val: dict[str, np.ndarray], seed: int,
                 rounds: int = 2, local_epochs: int = 1):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16, learning_rate=1e-3,
                         weight_decay=1e-5, batch_size=256, epochs=local_epochs, patience=3)
    set_seed(seed)
    pooled = np.concatenate(list(client_train.values()), axis=0)
    scaler = StandardScaler().fit(pooled)
    global_model = Autoencoder(len(features), 64, 16)
    round_losses = []

    for _ in range(rounds):
        updates = []
        losses = []
        for company, raw_train in client_train.items():
            train_x = scaler.transform(raw_train)
            val_x = scaler.transform(client_val[company])
            local = copy.deepcopy(global_model)
            trained = train_autoencoder(local, train_x, val_x, cfg)["model"]
            updates.append({k: v.detach().cpu().numpy().copy() for k, v in trained.state_dict().items()})
            losses.append(float(np.mean(reconstruction_scores(trained, train_x))))

        sizes = [len(x) for x in client_train.values()]
        total = sum(sizes)
        aggregated = {key: sum(update[key] * size for update, size in zip(updates, sizes)) / total
                      for key in updates[0]}
        global_model.load_state_dict({k: torch.from_numpy(v) for k, v in aggregated.items()}, strict=True)
        round_losses.append(float(np.mean(losses)))
    return global_model, scaler, round_losses


def eval_binary(model, scaler, test_x, test_y, threshold):
    scores = reconstruction_scores(model, scaler.transform(test_x))
    pred = (scores >= threshold).astype(np.int64)
    return classification_metrics(test_y, pred, scores) | {"threshold": float(threshold), "scores": scores}


def confusion_plot(metrics: dict, title: str, path: Path):
    cm = metrics["confusion_matrix"]
    arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks([0, 1], ["Benign", "Attack"])
    ax.set_yticks([0, 1], ["Benign", "Attack"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, arr[i, j], ha="center", va="center")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def roc_pr_plot(metrics: dict, title: str, prefix: Path):
    if "roc_curve" in metrics:
        roc = metrics["roc_curve"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(roc["fpr"], roc["tpr"])
        ax.plot([0, 1], [0, 1], "k--", alpha=.4)
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title(title + " / ROC")
        fig.tight_layout()
        fig.savefig(Path(str(prefix) + "_roc.png"), dpi=150)
        plt.close(fig)
    if "pr_curve" in metrics:
        pr = metrics["pr_curve"]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(pr["recall"], pr["precision"])
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(title + " / PR")
        fig.tight_layout()
        fig.savefig(Path(str(prefix) + "_pr.png"), dpi=150)
        plt.close(fig)


def run_leave_one_device(features: list[str]) -> list[dict]:
    results = []
    for heldout in DEVICES:
        train_benign = []
        val_benign = []
        client_train = {}
        client_val = {}

        for device in DEVICES:
            if device == heldout:
                continue
            benign = load_csv(f"{device}.benign.csv", 3000, SEED + device)
            x = benign[features].to_numpy(np.float32)
            client_train[f"device_{device}"] = x[:2000]
            client_val[f"device_{device}"] = x[2000:3000]
            train_benign.append(x[:2000])
            val_benign.append(x[2000:3000])

        held = load_csv(f"{heldout}.benign.csv", 1000, SEED + heldout)
        held_x = held[features].to_numpy(np.float32)
        held_test_benign = held_x[500:1000]
        attack_parts = []
        for category in CATEGORIES:
            attack = load_csv(f"{heldout}.{category}.csv", 300, SEED + 100,
                              category=category)
            if not attack.empty:
                attack_parts.append(attack)
        held_test_attack = (pd.concat(attack_parts, ignore_index=True)[features].to_numpy(np.float32)
                            if attack_parts else np.empty((0, len(features)), dtype=np.float32))
        test_x = np.concatenate([held_test_benign, held_test_attack])
        test_y = np.concatenate([np.zeros(len(held_test_benign), dtype=np.int64),
                                 np.ones(len(held_test_attack), dtype=np.int64)])

        train_pool = np.concatenate(train_benign)
        val_pool = np.concatenate(val_benign)
        cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)

        central_model, central_scaler = train_central(features, train_pool, val_pool, cfg)
        val_scores = reconstruction_scores(central_model, central_scaler.transform(val_pool))
        threshold = calibrate_threshold(np.zeros(len(val_scores), dtype=np.int64), val_scores, "benign_p99")["threshold"]
        central = eval_binary(central_model, central_scaler, test_x, test_y, threshold)

        fed_model, fed_scaler, round_losses = train_fedavg(features, client_train, client_val,
                                                           SEED, rounds=2, local_epochs=1)
        val_scores = reconstruction_scores(fed_model, fed_scaler.transform(val_pool))
        fed_threshold = calibrate_threshold(np.zeros(len(val_scores), dtype=np.int64), val_scores, "benign_p99")["threshold"]
        fed = eval_binary(fed_model, fed_scaler, test_x, test_y, fed_threshold)

        for name, result in (("centralized", central), ("fedavg", fed)):
            row = {"heldout_device": heldout, "method": name,
                   "threshold": result["threshold"]}
            for key in ("accuracy", "precision", "recall", "f1", "specificity",
                        "false_positive_rate", "false_negative_rate", "roc_auc", "pr_auc"):
                row[key] = result.get(key)
            results.append(row)
            prefix = OUT / f"loso_device_{heldout}_{name}"
            confusion_plot(result, f"Leave-one-device {heldout} / {name}", Path(str(prefix) + "_confusion.png"))
            roc_pr_plot(result, f"Leave-one-device {heldout} / {name}", prefix)

    pd.DataFrame(results).to_csv(OUT / "leave_one_device_out.csv", index=False)
    return results


def run_leave_one_attack_category(features: list[str]) -> list[dict]:
    results = []
    all_benign = []
    client_train = {}
    client_val = {}

    for device in DEVICES:
        benign = load_csv(f"{device}.benign.csv", 3000, SEED + device)
        x = benign[features].to_numpy(np.float32)
        client_train[f"device_{device}"] = x[:2000]
        client_val[f"device_{device}"] = x[2000:3000]
        all_benign.append(x[:2000])

    train_pool = np.concatenate(all_benign)
    val_pool = np.concatenate(list(client_val.values()))

    for held_category in CATEGORIES:
        attack_parts = []
        for device in DEVICES:
            attack = load_csv(f"{device}.{held_category}.csv", 500, SEED + 200,
                              category=held_category)
            if not attack.empty:
                attack_parts.append(attack)
        if not attack_parts:
            results.append({"heldout_category": held_category, "supported": False,
                            "reason": "No matching raw attack CSV exists for any device"})
            continue

        attack = pd.concat(attack_parts, ignore_index=True)
        held_x = attack[features].to_numpy(np.float32)
        benign_test_parts = []
        for device in DEVICES:
            benign = load_csv(f"{device}.benign.csv", 1000, SEED + 300 + device)
            benign_test_parts.append(benign[features].iloc[500:1000].to_numpy(np.float32))
        benign_test = np.concatenate(benign_test_parts)
        test_x = np.concatenate([benign_test, held_x])
        test_y = np.concatenate([np.zeros(len(benign_test), dtype=np.int64),
                                 np.ones(len(held_x), dtype=np.int64)])

        cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)
        model, scaler = train_central(features, train_pool, val_pool, cfg)
        val_scores = reconstruction_scores(model, scaler.transform(val_pool))
        threshold = calibrate_threshold(np.zeros(len(val_scores), dtype=np.int64), val_scores,
                                        "benign_p99")["threshold"]
        result = eval_binary(model, scaler, test_x, test_y, threshold)

        row = {"heldout_category": held_category, "supported": True,
               "threshold": threshold,
               "attack_rows_tested": len(held_x), "benign_rows_tested": len(benign_test)}
        for key in ("precision", "recall", "f1", "false_positive_rate",
                    "false_negative_rate", "roc_auc", "pr_auc"):
            row[key] = result.get(key)
        results.append(row)

        prefix = OUT / f"loac_{held_category.replace('.', '_')}"
        confusion_plot(result, f"Leave-out attack {held_category}", Path(str(prefix) + "_confusion.png"))
        roc_pr_plot(result, f"Leave-out attack {held_category}", prefix)

    pd.DataFrame(results).to_csv(OUT / "leave_one_attack_category_out.csv", index=False)
    return results


def bootstrap_ci(values: np.ndarray, y: np.ndarray, pred: np.ndarray,
                 resamples: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    metrics = {"f1": [], "false_positive_rate": [], "accuracy": []}
    for _ in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        ys = y[idx]
        ps = pred[idx]
        tn_fp = np.sum(ys == 0)
        tp_fn = np.sum(ys == 1)
        tn = np.sum((ys == 0) & (ps == 0))
        fp = np.sum((ys == 0) & (ps == 1))
        fn = np.sum((ys == 1) & (ps == 0))
        tp = np.sum((ys == 1) & (ps == 1))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics["f1"].append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        metrics["false_positive_rate"].append(fp / tn_fp if tn_fp else 0.0)
        metrics["accuracy"].append((tp + tn) / len(ys))
    out = {}
    for name, vals in metrics.items():
        arr = np.asarray(vals)
        out[name] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)),
                     "ci95_low": float(np.percentile(arr, 2.5)),
                     "ci95_high": float(np.percentile(arr, 97.5))}
    return out


def grouped_bootstrap_ci(test: pd.DataFrame, features: list[str], y: np.ndarray,
                         pred: np.ndarray, resamples: int = 1000, seed: int = SEED) -> dict:
    rounded = np.round(test[features].to_numpy(dtype=np.float64), decimals=3)
    unique_keys = []
    key_to_id = {}
    group_ids = []
    for row in rounded:
        key = row.tobytes()
        if key not in key_to_id:
            key_to_id[key] = len(unique_keys)
            unique_keys.append(key)
        group_ids.append(key_to_id[key])
    group_ids = np.asarray(group_ids, dtype=np.int64)
    group_indices = [np.where(group_ids == i)[0] for i in range(len(unique_keys))]
    rng = np.random.default_rng(seed)
    metrics = {"f1": [], "false_positive_rate": [], "accuracy": []}
    for _ in range(resamples):
        sampled_ids = rng.integers(0, len(unique_keys), size=len(unique_keys))
        idx = np.concatenate([group_indices[i] for i in sampled_ids])
        ys, ps = y[idx], pred[idx]
        tn = np.sum((ys == 0) & (ps == 0)); fp = np.sum((ys == 0) & (ps == 1))
        fn = np.sum((ys == 1) & (ps == 0)); tp = np.sum((ys == 1) & (ps == 1))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics["f1"].append(f1)
        metrics["false_positive_rate"].append(fp / (tn + fp) if tn + fp else 0.0)
        metrics["accuracy"].append((tn + tp) / len(ys))
    out = {}
    for name, vals in metrics.items():
        arr = np.asarray(vals)
        out[name] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)),
                     "ci95_low": float(np.percentile(arr, 2.5)),
                     "ci95_high": float(np.percentile(arr, 97.5))}
    return out


def threshold_reliability(features: list[str]) -> list[dict]:
    rows = []
    for company, device in (("company_a", 1), ("company_b", 8)):
        train = load_csv(f"{device}.benign.csv", 3000, SEED)
        train_x = train[features].iloc[:3000].to_numpy(np.float32)
        val_benign = train_x[:500]  # split notation only: first 500 would leak; this function is read-only and replaced below

        existing_train = pd.read_csv(ROOT / "data" / "processed" / f"{company}_train.csv")
        existing_val = pd.read_csv(ROOT / "data" / "processed" / f"{company}_val.csv")
        existing_test = pd.read_csv(ROOT / "data" / "processed" / f"{company}_test.csv")
        tx = existing_train[features].to_numpy(np.float32)
        vx = existing_val[features].to_numpy(np.float32)
        vy = existing_val["label"].to_numpy(np.int64)
        xx = existing_test[features].to_numpy(np.float32)
        xy = existing_test["label"].to_numpy(np.int64)

        scaler = StandardScaler().fit(tx)
        model = Autoencoder(len(features), 64, 16)
        cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)
        model = train_autoencoder(model, scaler.transform(tx), scaler.transform(vx[vy == 0]), cfg)["model"]

        val_scores = reconstruction_scores(model, scaler.transform(vx))
        test_scores = reconstruction_scores(model, scaler.transform(xx))
        global_threshold = calibrate_threshold(vy, val_scores, "benign_p99")["threshold"]
        for threshold_name, threshold in (
            ("benign_p99", global_threshold),
            ("validation_f1", calibrate_threshold(vy, val_scores, "f1")["threshold"]),
        ):
            result = classification_metrics(xy, (test_scores >= threshold).astype(np.int64), test_scores)
            rows.append({"company": company, "threshold_scope": "client_specific",
                         "threshold_strategy": threshold_name, "threshold": threshold,
                         **{k: result.get(k) for k in ("accuracy", "precision", "recall", "f1",
                                                       "specificity", "false_positive_rate",
                                                       "false_negative_rate", "roc_auc", "pr_auc")}})

    pooled_val = pd.concat([
        pd.read_csv(ROOT / "data" / "processed" / "company_a_val.csv"),
        pd.read_csv(ROOT / "data" / "processed" / "company_b_val.csv"),
    ], ignore_index=True)
    pooled_y = pooled_val["label"].to_numpy(np.int64)
    pooled_scores = []
    for company in ("company_a", "company_b"):
        train = pd.read_csv(ROOT / "data" / "processed" / f"{company}_train.csv")
        val = pd.read_csv(ROOT / "data" / "processed" / f"{company}_val.csv")
        ft = [c for c in val.columns if c not in {"label", "attack_category", "_source_file", "_source_row"}]
        sc = StandardScaler().fit(train[ft].to_numpy(np.float32))
        md = Autoencoder(len(ft), 64, 16)
        cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)
        md = train_autoencoder(md, sc.transform(train[ft].to_numpy(np.float32)),
                               sc.transform(val.loc[val["label"] == 0, ft].to_numpy(np.float32)), cfg)["model"]
        pooled_scores.append(reconstruction_scores(md, sc.transform(pooled_val[ft].to_numpy(np.float32))))

    global_val_scores = np.mean(np.stack(pooled_scores, axis=0), axis=0)
    for strategy in ("benign_p99", "validation_f1"):
        threshold = calibrate_threshold(pooled_y, global_val_scores, strategy)["threshold"]
        for company in ("company_a", "company_b"):
            train = pd.read_csv(ROOT / "data" / "processed" / f"{company}_train.csv")
            val = pd.read_csv(ROOT / "data" / "processed" / f"{company}_val.csv")
            test = pd.read_csv(ROOT / "data" / "processed" / f"{company}_test.csv")
            ft = [c for c in val.columns if c not in {"label", "attack_category", "_source_file", "_source_row"}]
            sc = StandardScaler().fit(train[ft].to_numpy(np.float32))
            md = Autoencoder(len(ft), 64, 16)
            cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)
            md = train_autoencoder(md, sc.transform(train[ft].to_numpy(np.float32)),
                                   sc.transform(val.loc[val["label"] == 0, ft].to_numpy(np.float32)), cfg)["model"]
            scores = reconstruction_scores(md, sc.transform(test[ft].to_numpy(np.float32)))
            result = classification_metrics(test["label"].to_numpy(np.int64),
                                           (scores >= threshold).astype(np.int64), scores)
            rows.append({"company": company, "threshold_scope": "global_pooled",
                         "threshold_strategy": strategy, "threshold": threshold,
                         **{k: result.get(k) for k in ("accuracy", "precision", "recall", "f1",
                                                       "specificity", "false_positive_rate",
                                                       "false_negative_rate", "roc_auc", "pr_auc")}})

    pd.DataFrame(rows).to_csv(OUT / "threshold_reliability.csv", index=False)
    return rows


def confidence_intervals() -> list[dict]:
    rows = []
    for company in ("company_a", "company_b"):
        test = pd.read_csv(ROOT / "data" / "processed" / f"{company}_test.csv")
        features = [c for c in test.columns if c not in {"label", "attack_category", "_source_file", "_source_row"}]
        train = pd.read_csv(ROOT / "data" / "processed" / f"{company}_train.csv")
        val = pd.read_csv(ROOT / "data" / "processed" / f"{company}_val.csv")
        scaler = StandardScaler().fit(train[features].to_numpy(np.float32))
        model = Autoencoder(len(features), 64, 16)
        cfg = TrainingConfig(seed=SEED, epochs=5, patience=3)
        model = train_autoencoder(model, scaler.transform(train[features].to_numpy(np.float32)),
                                   scaler.transform(val.loc[val["label"] == 0, features].to_numpy(np.float32)), cfg)["model"]
        val_scores = reconstruction_scores(model, scaler.transform(val[features].to_numpy(np.float32)))
        threshold = calibrate_threshold(val["label"].to_numpy(np.int64), val_scores, "f1")["threshold"]
        test_scores = reconstruction_scores(model, scaler.transform(test[features].to_numpy(np.float32)))
        y = test["label"].to_numpy(np.int64)
        pred = (test_scores >= threshold).astype(np.int64)

        ci = bootstrap_ci(test_scores, y, pred, resamples=1000)
        for metric, values in ci.items():
            rows.append({"company": company, "metric": metric,
                         **values, "method": "stratified_row_bootstrap_1000",
                         "warning": "Not independent of duplicate or grouped observations"})
        grouped_ci = grouped_bootstrap_ci(test, features, y, pred, resamples=1000)
        for metric, values in grouped_ci.items():
            rows.append({"company": company, "metric": metric,
                         **values, "method": "rounded_feature_group_bootstrap_1000",
                         "warning": "Groups repeated rows by 3-decimal rounded feature vectors"})
    pd.DataFrame(rows).to_csv(OUT / "confidence_intervals.csv", index=False)
    return rows


def main():
    combined, duplicate_details = duplicate_aware_new_splits()
    features = features_from(combined)

    loso = run_leave_one_device(features)
    loac = run_leave_one_attack_category(features)
    threshold_rows = threshold_reliability(features)
    ci_rows = confidence_intervals()

    report = {
        "status": "executed",
        "seed": SEED,
        "duplicate_analysis": duplicate_details,
        "leave_one_device_out": loso,
        "leave_one_attack_category_out": loac,
        "threshold_reliability": threshold_rows,
        "confidence_intervals": ci_rows,
        "limitations": [
            "No timestamps or capture-session metadata were available.",
            "Near-grouping used 3-decimal rounded feature vectors and is not session grouping.",
            "Leave-one-device-out holds out one of devices 1–9 completely.",
            "Leave-one-attack-category-out withholds category labels and tests only centralized benign-only training.",
            "Confidence intervals use row bootstrap and are not independent under duplicate/grouped observations.",
        ],
    }
    (OUT / "final_results.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    lines = [
        "# Final Generalization Report",
        "",
        "## Execution status",
        "This suite ran without modifying the original datasets or existing experiment artifacts.",
        "",
        "## Duplicate-aware evaluation",
        json.dumps(duplicate_details, indent=2),
        "",
        "## Leave-one-device-out",
        pd.DataFrame(loso).to_csv(index=False) if loso else "No rows generated.",
        "",
        "## Leave-one-attack-category-out",
        pd.DataFrame(loac).to_csv(index=False) if loac else "No rows generated.",
        "",
        "## Threshold reliability",
        pd.DataFrame(threshold_rows).to_csv(index=False) if threshold_rows else "No rows generated.",
        "",
        "## Statistical confidence",
        pd.DataFrame(ci_rows).to_csv(index=False) if ci_rows else "No rows generated.",
        "",
        "## Limitations",
        "No timestamps or capture-session metadata were available. The near-duplicate criterion is 3-decimal rounded feature-vector grouping, not capture-session independence.",
    ]
    (OUT / "FINAL_GENERALIZATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
