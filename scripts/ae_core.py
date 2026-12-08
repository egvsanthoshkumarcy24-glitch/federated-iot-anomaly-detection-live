"""Core PyTorch autoencoder, preprocessing, threshold and metric utilities."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)


@dataclass
class TrainingConfig:
    seed: int = 42
    hidden_dim: int = 64
    latent_dim: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    epochs: int = 30
    patience: int = 5


class Autoencoder(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, latent_dim), torch.nn.ReLU(),
        )
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray):
        self.mean = x.mean(axis=0).astype(np.float64)
        self.std = x.std(axis=0).astype(np.float64)
        self.std = np.where(self.std > 1e-8, self.std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler not fitted")
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_split(path: str, feature_names: list[str]) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(path)
    if feature_names:
        missing = set(feature_names) - set(df.columns)
        if missing:
            raise ValueError(f"Missing features in {path}: {sorted(missing)}")
    x = df[feature_names].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)
    if not np.isfinite(x).all():
        raise ValueError(f"NaN or infinite features in {path}")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError(f"Invalid labels in {path}")
    return x, y, df


def train_autoencoder(model: Autoencoder, train_x: np.ndarray, val_x: np.ndarray,
                      config: TrainingConfig) -> dict:
    set_seed(config.seed)
    model = copy.deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    dataset = torch.from_numpy(train_x.astype(np.float32))
    val_tensor = torch.from_numpy(val_x.astype(np.float32))
    generator = torch.Generator().manual_seed(config.seed)

    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    bad_epochs = 0
    history = {"train_loss": [], "val_loss": []}
    start = time.perf_counter()

    for epoch in range(config.epochs):
        model.train()
        indices = torch.randperm(len(dataset), generator=generator)
        losses = []
        for start_i in range(0, len(indices), config.batch_size):
            batch = dataset[indices[start_i:start_i + config.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            recon = model(batch)
            loss = torch.mean((batch - recon) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError("Training stopped because loss became non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        model.eval()
        with torch.no_grad():
            val_recon = model(val_tensor)
            val_loss = float(torch.mean((val_tensor - val_recon) ** 2))
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                break

    model.load_state_dict(best_state)
    duration = time.perf_counter() - start
    if not np.isfinite(history["val_loss"][-1]):
        raise RuntimeError("Final validation loss is non-finite")
    history["epochs_ran"] = len(history["train_loss"])
    history["best_val_loss"] = best_val
    history["training_seconds"] = duration
    return {"model": model, "history": history}


def reconstruction_scores(model: Autoencoder, x: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        recon = model(torch.from_numpy(x.astype(np.float32)).cpu())
        err = torch.mean((torch.from_numpy(x.astype(np.float32)) - recon) ** 2, dim=1)
    return err.numpy().astype(np.float64)


def calibrate_threshold(y: np.ndarray, scores: np.ndarray, method: str = "f1") -> dict:
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if method == "benign_p95":
        threshold = float(np.percentile(scores[y == 0], 95))
        source = "benign_95_percentile"
    elif method == "benign_p99":
        threshold = float(np.percentile(scores[y == 0], 99))
        source = "benign_99_percentile"
    elif method == "fpr_target_1pct":
        benign_scores = np.sort(scores[y == 0])
        threshold = float(np.quantile(benign_scores, 0.99, method="higher"))
        source = "benign_target_fpr_1pct"
    else:
        if len(thresholds) == 0:
            threshold = float(scores.max())
        else:
            f1s = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
            threshold = float(thresholds[int(np.argmax(f1s))])
        source = "validation_f1"
    pred = (scores >= threshold).astype(np.int64)
    return {"threshold": threshold, "source": source,
            "validation_metrics": classification_metrics(y, pred, scores)}


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if len(np.unique(y_true)) > 1:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["pr_auc"] = float(average_precision_score(y_true, scores))
        fpr, tpr, _ = roc_curve(y_true, scores)
        precision, recall, _ = precision_recall_curve(y_true, scores)
        result["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        result["pr_curve"] = {"precision": precision.tolist(), "recall": recall.tolist()}
    return result
