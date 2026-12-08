"""Independent robustness audit and rerun of local, centralized and FedAvg models."""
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
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, load_split, reconstruction_scores,
                     set_seed, train_autoencoder)

OUT = ROOT / "experiments" / "independent_validation"
OUT.mkdir(parents=True, exist_ok=True)


def nearest_distances(a: np.ndarray, b: np.ndarray, batch: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Nearest standardized Euclidean distances and row indices for a vs b."""
    mean = np.concatenate([a, b], axis=0).mean(axis=0)
    std = np.concatenate([a, b], axis=0).std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    az = (a - mean) / std
    bz = (b - mean) / std
    nearest = np.full(len(az), np.inf)
    indices = np.full(len(az), -1, dtype=np.int64)
    for start in range(0, len(az), batch):
        chunk = az[start:start + batch]
        d = cdist(chunk, bz, metric="euclidean")
        local = d.argmin(axis=1)
        nearest[start:start + len(chunk)] = d[np.arange(len(chunk)), local]
        indices[start:start + len(chunk)] = local
    return nearest, indices


def audit_partitions() -> dict:
    report = {"splits": {}, "cross_pair_nearest": {}, "label_correlations": {},
              "client_overlap": {}, "client_distribution_heterogeneity": {}, "issues": []}
    data = {}
    features = None
    for company in ("company_a", "company_b"):
        for split in ("train", "val", "test"):
            df = pd.read_csv(ROOT / "data" / "processed" / f"{company}_{split}.csv")
            if features is None:
                features = [c for c in df.columns if c not in {"label", "attack_category", "_source_file", "_source_row"}]
            x = df[features].to_numpy(dtype=np.float64)
            data[f"{company}_{split}"] = (df, x)
            report["splits"][f"{company}_{split}"] = {
                "shape": list(df.shape),
                "nan": int(np.isnan(x).sum()), "infinite": int((~np.isfinite(x)).sum()),
                "exact_duplicate_feature_rows": int(df.duplicated(features).sum()),
                "label_counts": df["label"].value_counts().sort_index().to_dict(),
            }

    for company in ("company_a", "company_b"):
        train_df, train_x = data[f"{company}_train"]
        for split in ("val", "test"):
            df, x = data[f"{company}_{split}"]
            exact = len(set(pd.util.hash_pandas_object(df[features], index=False).astype("uint64"))
                        & set(pd.util.hash_pandas_object(train_df[features], index=False).astype("uint64")))
            nearest, index = nearest_distances(train_x, x, batch=250)
            report["cross_pair_nearest"][f"{company}_{split}_vs_train"] = {
                "exact_feature_vector_overlap": exact,
                "min_standardized_l2": float(nearest.min()),
                "count_with_l2_lt_1e-6": int((nearest < 1e-6).sum()),
                "count_with_l2_lt_1e-3": int((nearest < 1e-3).sum()),
            }

    a_df, a_x = data["company_a_test"]
    b_df, b_x = data["company_b_test"]
    for split in ("train", "val", "test"):
        ax_df, ax = data[f"company_a_{split}"]
        bx_df, bx = data[f"company_b_{split}"]
        ah = set(pd.util.hash_pandas_object(ax_df[features], index=False).astype("uint64"))
        bh = set(pd.util.hash_pandas_object(bx_df[features], index=False).astype("uint64"))
        report["client_overlap"][split] = {"exact_feature_vectors": len(ah & bh)}

    train_a = data["company_a_train"][1]
    train_b = data["company_b_train"][1]
    ks_stats = [ks_2samp(train_a[:, i], train_b[:, i]).statistic for i in range(len(features))]
    report["client_distribution_heterogeneity"] = {
        "mean_ks": float(np.mean(ks_stats)),
        "median_ks": float(np.median(ks_stats)),
        "features_ks_gt_0_2": int(np.sum(np.asarray(ks_stats) > 0.2)),
        "features_ks_gt_0_5": int(np.sum(np.asarray(ks_stats) > 0.5)),
    }

    val = pd.concat([data["company_a_val"][0], data["company_b_val"][0]], ignore_index=True)
    correlations = val[features].corrwith(val["label"]).abs().sort_values(ascending=False)
    report["label_correlations"] = {
        "top_features": {str(k): float(v) for k, v in correlations.head(20).items()},
        "features_abs_corr_gt_0_3": [str(k) for k, v in correlations.items() if v > 0.3],
        "features_abs_corr_gt_0_5": [str(k) for k, v in correlations.items() if v > 0.5],
    }

    if report["label_correlations"]["features_abs_corr_gt_0_5"]:
        report["issues"].append("Some features have absolute validation-set correlation above 0.5 with the binary label; inspect feature-generation provenance.")

    report_path = OUT / "independent_leakage_audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_data():
    manifest = json.loads((ROOT / "data" / "processed" / "dataset_manifest.json").read_text())
    features = manifest["companies"]["company_a"]["feature_names"]
    clients = {}
    for company in ("company_a", "company_b"):
        tx, ty, _ = load_split(str(ROOT / "data" / "processed" / f"{company}_train.csv"), features)
        vx, vy, _ = load_split(str(ROOT / "data" / "processed" / f"{company}_val.csv"), features)
        xx, xy, _ = load_split(str(ROOT / "data" / "processed" / f"{company}_test.csv"), features)
        if not np.all(ty == 0):
            raise RuntimeError(f"Attack samples found in {company} training data")
        clients[company] = {"train_x": tx, "train_y": ty, "val_x": vx, "val_y": vy,
                            "test_x": xx, "test_y": xy}
    return features, clients


def train_local(features, clients, seed):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16, learning_rate=1e-3,
                         weight_decay=1e-5, batch_size=256, epochs=5, patience=3)
    models, scalers = {}, {}
    for company, data in clients.items():
        scaler = StandardScaler().fit(data["train_x"])
        train = scaler.transform(data["train_x"])
        val = scaler.transform(data["val_x"])
        model = Autoencoder(len(features), 64, 16)
        model = train_autoencoder(model, train, val[data["val_y"] == 0], cfg)["model"]
        models[company], scalers[company] = model, scaler
    return models, scalers


def train_central(features, clients, seed):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16, learning_rate=1e-3,
                         weight_decay=1e-5, batch_size=256, epochs=5, patience=3)
    train_raw = np.concatenate([clients[c]["train_x"] for c in clients], axis=0)
    scaler = StandardScaler().fit(train_raw)
    train = scaler.transform(train_raw)
    val_benign = np.concatenate([scaler.transform(clients[c]["val_x"])[clients[c]["val_y"] == 0]
                                 for c in clients], axis=0)
    model = Autoencoder(len(features), 64, 16)
    model = train_autoencoder(model, train, val_benign, cfg)["model"]
    return model, scaler


def train_fedavg(features, clients, seed, rounds=3, local_epochs=2):
    cfg = TrainingConfig(seed=seed, hidden_dim=64, latent_dim=16, learning_rate=1e-3,
                         weight_decay=1e-5, batch_size=256, epochs=local_epochs, patience=3)
    set_seed(seed)
    scaler = StandardScaler().fit(np.concatenate([clients[c]["train_x"] for c in clients], axis=0))
    scaled = {c: (scaler.transform(clients[c]["train_x"]),
                  scaler.transform(clients[c]["val_x"]), clients[c]["val_y"])
              for c in clients}
    global_model = Autoencoder(len(features), 64, 16)
    round_losses = []

    for _ in range(rounds):
        updates, sizes = [], []
        for company in clients:
            train_x, val_x, val_y = scaled[company]
            local = copy.deepcopy(global_model)
            trained = train_autoencoder(local, train_x, val_x[val_y == 0], cfg)["model"]
            updates.append({k: v.detach().cpu().numpy().copy()
                            for k, v in trained.state_dict().items()})
            sizes.append(len(train_x))

        total = sum(sizes)
        aggregated = {key: sum(update[key] * size for update, size in zip(updates, sizes)) / total
                      for key in updates[0]}
        state = {key: torch.from_numpy(value) for key, value in aggregated.items()}
        global_model.load_state_dict(state, strict=True)
        losses = []
        for company in clients:
            train_x, val_x, val_y = scaled[company]
            reconstruction = reconstruction_scores(global_model, train_x)
            losses.append(float(np.mean(reconstruction)))
        round_losses.append(float(np.mean(losses)))
    return global_model, {c: scaler for c in clients}, round_losses


def metrics(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_positive_rate": float(fp / (fp + tn)),
            "false_negative_rate": float(fn / (fn + tp)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "pr_auc": float(average_precision_score(y, scores)),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def frozen_evaluation(method_models, method_scalers, clients, threshold_method="f1"):
    result = {}
    for company, data in clients.items():
        result[company] = {}
        for method in method_models:
            model = method_models[method] if method != "local_only" else method_models[method][company]
            if method == "local_only":
                scaler = method_scalers[method][company]
            elif method == "centralized":
                scaler = method_scalers[method]
            else:
                scaler = method_scalers[method][company]
            val_scores = reconstruction_scores(model, scaler.transform(data["val_x"]))
            threshold = calibrate_threshold(data["val_y"], val_scores, threshold_method)["threshold"]
            test_scores = reconstruction_scores(model, scaler.transform(data["test_x"]))
            pred = (test_scores >= threshold).astype(np.int64)
            result[company][method] = metrics(data["test_y"], pred, test_scores)
            result[company][method]["threshold"] = threshold
            result[company][method]["threshold_source"] = threshold_method
    return result


def perturb_scores(model, scaler, x, y, noise_std, missing_fraction, threshold):
    xp = x.copy()
    if missing_fraction:
        mask = np.random.default_rng(1234).random(xp.shape) < missing_fraction
        xp[mask] = 0.0
    if noise_std:
        xp = xp + np.random.default_rng(5678).normal(0, noise_std, xp.shape).astype(np.float32)
    scores = reconstruction_scores(model, scaler.transform(xp))
    pred = (scores >= threshold).astype(np.int64)
    return metrics(y, pred, scores)


def save_curves(report: dict, name: str):
    for company, methods in report.items():
        for method, result in methods.items():
            # Curve points cannot be retained unless independently recomputed here; the frozen run is reported by rerun.
            pass


def save_independent_plots(models, scalers, clients):
    for company, data in clients.items():
        for method in ("local_only", "centralized", "fedavg"):
            model = models[method] if method != "local_only" else models[method][company]
            if method == "local_only":
                scaler = scalers[method][company]
            elif method == "centralized":
                scaler = scalers[method]
            else:
                scaler = scalers[method][company]

            val_scores = reconstruction_scores(model, scaler.transform(data["val_x"]))
            threshold = calibrate_threshold(data["val_y"], val_scores, "f1")["threshold"]
            test_scores = reconstruction_scores(model, scaler.transform(data["test_x"]))
            pred = (test_scores >= threshold).astype(np.int64)
            cm = confusion_matrix(data["test_y"], pred, labels=[0, 1])

            fig, ax = plt.subplots(figsize=(5, 4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks([0, 1], ["Benign", "Attack"])
            ax.set_yticks([0, 1], ["Benign", "Attack"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center")
            ax.set_title(f"{company} / {method} / frozen test")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(OUT / f"{company}_{method}_confusion.png", dpi=150)
            plt.close(fig)

            fpr, tpr, _ = roc_curve(data["test_y"], test_scores)
            precision, recall, _ = precision_recall_curve(data["test_y"], test_scores)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(data['test_y'], test_scores):.4f}")
            ax.plot([0, 1], [0, 1], "k--", alpha=.4)
            ax.set_xlabel("False-positive rate")
            ax.set_ylabel("True-positive rate")
            ax.set_title(f"{company} / {method} / ROC")
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT / f"{company}_{method}_roc.png", dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 4))
            ap = average_precision_score(data["test_y"], test_scores)
            ax.plot(recall, precision, label=f"AP={ap:.4f}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"{company} / {method} / Precision-Recall")
            ax.legend()
            fig.tight_layout()
            fig.savefig(OUT / f"{company}_{method}_pr.png", dpi=150)
            plt.close(fig)


def main():
    leakage = audit_partitions()
    features, clients = load_data()
    seeds = (42, 43, 44)
    seed_summary = []
    final_plots = {}

    for seed in seeds:
        local_models, local_scalers = train_local(features, clients, seed)
        central_model, central_scaler = train_central(features, clients, seed)
        fed_model, fed_scalers, round_losses = train_fedavg(features, clients, seed)

        method_models = {"local_only": local_models, "centralized": central_model,
                         "fedavg": fed_model}
        method_scalers = {"local_only": local_scalers, "centralized": central_scaler,
                          "fedavg": fed_scalers}
        evaluation = frozen_evaluation(method_models, method_scalers, clients, "f1")

        seed_summary.append({"seed": seed, "round_losses": round_losses, "evaluation": evaluation})

    methods = ("local_only", "centralized", "fedavg")
    summary = {}
    for company in ("company_a", "company_b"):
        summary[company] = {}
        for method in methods:
            rows = [seed["evaluation"][company][method] for seed in seed_summary]
            summary[company][method] = {
                metric: {"mean": float(np.mean([r[metric] for r in rows])),
                         "std": float(np.std([r[metric] for r in rows], ddof=1))}
                for metric in ("accuracy", "precision", "recall", "f1",
                               "false_positive_rate", "false_negative_rate", "roc_auc", "pr_auc")
            }

    # Robustness of the last seed on clean, noisy and missing-value test copies.
    last_seed = seed_summary[-1]
    _, _, round_losses = train_fedavg(features, clients, 44)
    # Recreate models for perturbation consistently.
    local_models, local_scalers = train_local(features, clients, 44)
    central_model, central_scaler = train_central(features, clients, 44)
    fed_model, fed_scalers, _ = train_fedavg(features, clients, 44)

    robust = {}
    for company, data in clients.items():
        robust[company] = {}
        for method, model, scaler in (
            ("local_only", local_models[company], local_scalers[company]),
            ("centralized", central_model, central_scaler),
            ("fedavg", fed_model, fed_scalers[company]),
        ):
            val_scores = reconstruction_scores(model, scaler.transform(data["val_x"]))
            threshold = calibrate_threshold(data["val_y"], val_scores, "f1")["threshold"]
            robust[company][method] = {
                "clean": perturb_scores(model, scaler, data["test_x"], data["test_y"], 0.0, 0.0, threshold),
                "noise_1pct_std": perturb_scores(model, scaler, data["test_x"], data["test_y"], 0.01, 0.0, threshold),
                "noise_5pct_std": perturb_scores(model, scaler, data["test_x"], data["test_y"], 0.05, 0.0, threshold),
                "missing_1pct": perturb_scores(model, scaler, data["test_x"], data["test_y"], 0.0, 0.01, threshold),
                "missing_5pct": perturb_scores(model, scaler, data["test_x"], data["test_y"], 0.0, 0.05, threshold),
            }

    # Threshold sensitivity using the final seed validation scores only.
    threshold_sensitivity = {}
    models = {"local_only": local_models, "centralized": central_model, "fedavg": fed_model}
    scalers = {"local_only": local_scalers, "centralized": central_scaler, "fedavg": fed_scalers}
    for company, data in clients.items():
        threshold_sensitivity[company] = {}
        for method in models:
            model = models[method] if method != "local_only" else models[method][company]
            if method == "local_only":
                scaler = scalers[method][company]
            elif method == "centralized":
                scaler = scalers[method]
            else:
                scaler = scalers[method][company]
            val_scores = reconstruction_scores(model, scaler.transform(data["val_x"]))
            test_scores = reconstruction_scores(model, scaler.transform(data["test_x"]))
            strategies = {}
            for strategy in ("f1", "benign_p95", "benign_p99", "fpr_target_1pct"):
                threshold = calibrate_threshold(data["val_y"], val_scores, strategy)["threshold"]
                pred = (test_scores >= threshold).astype(np.int64)
                strategies[strategy] = metrics(data["test_y"], pred, test_scores)
            threshold_sensitivity[company][method] = strategies

    save_independent_plots(models, scalers, clients)

    report = {"leakage_audit": leakage, "seeds": seed_summary,
              "multi_seed_summary": summary, "robustness": robust,
              "threshold_sensitivity": threshold_sensitivity,
              "aggregation": {"weighted_formula": "sum(client_parameters_i * num_train_samples_i) / sum(num_train_samples)",
                              "raw_training_records_transferred": False,
                              "federated_round_participation": [2, 2, 2]}}
    (OUT / "independent_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = []
    for company in summary:
        for method in summary[company]:
            r = summary[company][method]
            rows.append({"company": company, "method": method,
                         **{f"{metric}_mean": r[metric]["mean"] for metric in r},
                         **{f"{metric}_std": r[metric]["std"] for metric in r}})
    pd.DataFrame(rows).to_csv(OUT / "multi_seed_summary.csv", index=False)

    print(json.dumps({"leakage_audit": leakage, "multi_seed_summary": summary,
                      "threshold_sensitivity": threshold_sensitivity,
                      "robustness": robust}, indent=2))


if __name__ == "__main__":
    main()
