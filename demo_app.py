from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, classification_metrics,
                     reconstruction_scores, set_seed, train_autoencoder)

app = FastAPI(title="Federated IoT Live Demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DEMO_DIR = ROOT / "experiments" / "live_demo"
DEMO_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_CAP_DEFAULT = 3000
SAMPLE_CAP_MIN = 100
SAMPLE_CAP_MAX = 10000

STATE: dict = {"companies": {}, "runs": [], "active_run": None,
               "sample_cap": SAMPLE_CAP_DEFAULT}

for run_file in sorted(DEMO_DIR.glob("*.json")):
    try:
        run = json.loads(run_file.read_text(encoding="utf-8"))
        STATE["runs"].append(run)
    except Exception:
        pass


class TrainRequest(BaseModel):
    seed: int = Field(42, ge=0, le=2**31 - 1)
    rounds: int = Field(2, ge=1, le=5)
    local_epochs: int = Field(1, ge=1, le=3)
    # Deprecated and ignored: total local epochs per client are rounds * local_epochs.
    epochs: Optional[int] = None
    # Deprecated and ignored: the sample cap is applied at upload time (see /api/sample-cap).
    sample_cap: Optional[int] = None
    hidden_dim: int = Field(64, ge=16, le=256)
    latent_dim: int = Field(16, ge=2, le=64)
    learning_rate: float = Field(1e-3, gt=0, le=0.1)


class SampleCapRequest(BaseModel):
    sample_cap: int = Field(..., ge=SAMPLE_CAP_MIN, le=SAMPLE_CAP_MAX)


def apply_sample_cap(item: dict, cap: int) -> None:
    """Draw the working sample for one company from its full validated upload."""
    full = item["full_df"]
    if len(full) > cap:
        rng = np.random.default_rng(item["sampling_seed"])
        idx = rng.choice(len(full), size=cap, replace=False)
        item["df"] = full.iloc[idx].reset_index(drop=True)
    else:
        item["df"] = full.copy()
    item["sample_cap"] = cap


if (ROOT / "demo_ui").exists():
    app.mount("/demo-ui", StaticFiles(directory=ROOT / "demo_ui", html=True), name="demo-ui")


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "demo_ui" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    companies = {}
    for company, item in STATE["companies"].items():
        companies[company] = {
            "rows": item["df"].shape[0],
            "features": item["features"],
            "benign": int((item["df"]["label"] == 0).sum()),
            "attack": int((item["df"]["label"] == 1).sum()),
            "categories": item["df"].get("attack_category", pd.Series(["unknown"])).value_counts().to_dict(),
            "filename": item["filename"],
            "source_sha256": item["source_sha256"],
            "source_rows": item["source_rows"],
            "sampled_rows": item["df"].shape[0],
            "sample_cap": item["sample_cap"],
        }
    ordered_runs = sorted(STATE["runs"], key=lambda run: run.get("timestamp", ""))
    return {"companies": companies, "runs": ordered_runs[-50:],
            "active_run": STATE["active_run"], "sample_cap": STATE["sample_cap"],
            "sample_cap_limits": {"min": SAMPLE_CAP_MIN, "max": SAMPLE_CAP_MAX}}


@app.post("/api/sample-cap")
def set_sample_cap(req: SampleCapRequest):
    """Set the server-wide sample cap and resample every uploaded company from its full upload."""
    STATE["sample_cap"] = req.sample_cap
    changed = False
    for item in STATE["companies"].values():
        before = item["df"].shape[0]
        apply_sample_cap(item, req.sample_cap)
        changed = changed or item["df"].shape[0] != before
    if changed:
        STATE["active_run"] = None
    return {**status(), "resampled": changed}


@app.post("/api/upload/{company}")
async def upload_company(company: str, file: UploadFile = File(...), sample_cap: Optional[int] = None):
    company = company.upper()
    if company not in {"A", "B", "C"}:
        raise HTTPException(400, "Company must be A, B, or C")
    if sample_cap is None:
        sample_cap = STATE["sample_cap"]
    if not SAMPLE_CAP_MIN <= sample_cap <= SAMPLE_CAP_MAX:
        raise HTTPException(400, f"sample_cap must be between {SAMPLE_CAP_MIN} and {SAMPLE_CAP_MAX}")

    raw = await file.read()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    from io import BytesIO
    try:
        df = pd.read_csv(BytesIO(raw))
    except Exception as exc:
        raise HTTPException(400, f"Could not parse CSV: {exc}")

    lower = {c.lower(): c for c in df.columns}
    label_column = lower.get("label")
    if label_column is None:
        raise HTTPException(400, "CSV must contain a 'label' column with 0=benign and 1=attack")

    source_file_ids = (df["_source_file"].astype(str).to_numpy()
                    if "_source_file" in df.columns
                    else np.full(len(df), file.filename or f"company_{company}.csv", dtype=object))
    source_row_ids = (pd.to_numeric(df["_source_row"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
                   if "_source_row" in df.columns
                   else np.arange(len(df), dtype=np.int64))
    source_metadata_present = "_source_file" in df.columns and "_source_row" in df.columns

    # Coerce labels before deriving categories so text labels such as "1" are handled correctly.
    df[label_column] = pd.to_numeric(df[label_column], errors="coerce")
    if df[label_column].isna().any() or not set(df[label_column].unique()).issubset({0, 1}):
        raise HTTPException(400, "Label values must be numeric 0 or 1")

    if "attack_category" not in df.columns:
        df["attack_category"] = np.where(df[label_column] == 1, "unknown_attack", "benign")

    meta = {label_column, "attack_category", "_source_file", "_source_row", "company", "device"}
    features = [c for c in df.columns if c not in meta]
    if len(features) != 115:
        raise HTTPException(400, f"Expected 115 numeric features, found {len(features)}")

    df = df[[*features, label_column, "attack_category"]].rename(columns={label_column: "label"}).copy()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    if df["label"].isna().any() or not set(df["label"].dropna().unique()).issubset({0, 1}):
        raise HTTPException(400, "Label values must be numeric 0 or 1")

    x = df[features].apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any() or not np.isfinite(x.to_numpy(dtype=np.float64)).all():
        raise HTTPException(400, "Numeric features contain missing or infinite values")

    df["_source_file"] = source_file_ids
    df["_source_row"] = source_row_ids

    # Keep the full validated upload so the sample cap can be changed later without re-uploading.
    item = {"full_df": df, "features": features,
            "filename": file.filename or f"company_{company}.csv",
            "source_sha256": source_sha256,
            "source_rows": len(df),
            "sampling_seed": 42,
            "source_metadata_present": source_metadata_present}
    apply_sample_cap(item, sample_cap)
    STATE["companies"][company] = item
    STATE["active_run"] = None
    return status()["companies"][company]


def split_company(df: pd.DataFrame, features: list[str], seed: int):
    benign = df[df["label"] == 0].copy()
    attack = df[df["label"] == 1].copy()
    rng = np.random.default_rng(seed)

    if len(benign) < 10:
        raise HTTPException(400, "Each company needs at least 10 benign rows")

    benign = benign.iloc[rng.permutation(len(benign))].reset_index(drop=True)
    n_train = max(1, int(0.70 * len(benign)))
    n_val = max(1, int(0.15 * len(benign)))
    train_b = benign.iloc[:n_train]
    val_b = benign.iloc[n_train:n_train + n_val]
    test_b = benign.iloc[n_train + n_val:]

    val_a = pd.DataFrame(columns=df.columns)
    test_a = pd.DataFrame(columns=df.columns)
    if len(attack):
        attack = attack.iloc[rng.permutation(len(attack))].reset_index(drop=True)
        n_attack_val = len(attack) // 2
        val_a = attack.iloc[:n_attack_val]
        test_a = attack.iloc[n_attack_val:]

    val = pd.concat([val_b, val_a], ignore_index=True)
    test = pd.concat([test_b, test_a], ignore_index=True)

    train_x = train_b[features].to_numpy(np.float32)
    val_x = val[features].to_numpy(np.float32)
    val_y = val["label"].to_numpy(np.int64)
    test_x = test[features].to_numpy(np.float32)
    test_y = test["label"].to_numpy(np.int64)
    return train_x, val_x, val_y, test_x, test_y, val, test


def fedavg_train(features: list[str], splits: dict, seed: int, rounds: int,
                 local_epochs: int, hidden_dim: int, latent_dim: int,
                 learning_rate: float):
    set_seed(seed)
    pooled_benign = np.concatenate([splits[c][0] for c in splits], axis=0)
    scaler = StandardScaler().fit(pooled_benign)
    model = Autoencoder(len(features), hidden_dim, latent_dim)
    round_logs = []

    for round_id in range(1, rounds + 1):
        base_parameters = {k: v.detach().cpu().numpy().astype(np.float32)
                            for k, v in model.state_dict().items()}
        updates = []
        sizes = []
        losses = []
        client_logs = {}
        for company, split in splits.items():
            train_x, val_x, val_y, *_ = split
            local = copy.deepcopy(model)
            cfg = TrainingConfig(seed=seed + round_id, hidden_dim=hidden_dim,
                                 latent_dim=latent_dim, learning_rate=learning_rate,
                                 batch_size=128, epochs=local_epochs, patience=3)
            trained = train_autoencoder(local, scaler.transform(train_x),
                                        scaler.transform(val_x[val_y == 0]), cfg)["model"]
            update = {k: v.detach().cpu().numpy().astype(np.float32)
                      for k, v in trained.state_dict().items()}
            updates.append(update)
            sizes.append(len(train_x))
            losses.append(float(np.mean(reconstruction_scores(trained, scaler.transform(train_x)))))

            layer_change = {
                key: float(np.linalg.norm(update[key] - base_parameters[key]))
                for key in update
            }
            local_change_norm = sum(
                float(np.linalg.norm(update[key] - base_parameters[key]))
                for key in update
            )
            mean_abs_change = float(np.mean([
                np.mean(np.abs(update[key] - base_parameters[key])) for key in update
            ]))
            max_abs_change = float(np.max([
                np.max(np.abs(update[key] - base_parameters[key])) for key in update
            ]))
            client_logs[company] = {
                "training_rows": len(train_x),
                "local_train_reconstruction_error": losses[-1],
                "local_parameter_change_norm": local_change_norm,
                "mean_absolute_parameter_change": mean_abs_change,
                "maximum_absolute_parameter_change": max_abs_change,
                "largest_changed_layers": sorted(
                    ({"parameter": key, "change_norm": value}
                     for key, value in layer_change.items()),
                    key=lambda item: item["change_norm"], reverse=True,
                )[:5],
                "explanation": (
                    f"Company {company} trained on {len(train_x)} benign rows for "
                    f"{local_epochs} local epoch(s). The observed update is the difference "
                    "between this company's locally trained state and the server-broadcast base model. "
                    "It indicates parameter movement; it does not prove a specific traffic feature caused every change."
                ),
            }

        total = sum(sizes)
        aggregate = {key: sum(update[key] * size for update, size in zip(updates, sizes)) / total
                     for key in updates[0]}
        aggregate_change = {
            key: float(np.linalg.norm(aggregate[key] - base_parameters[key]))
            for key in aggregate
        }
        model.load_state_dict({key: torch.from_numpy(value) for key, value in aggregate.items()}, strict=True)

        round_logs.append({
            "round": round_id,
            "stage": "broadcast -> local_training -> upload -> weighted_average -> redistribution",
            "broadcast_parameters": {
                "parameter_norm": float(sum(np.linalg.norm(v) for v in base_parameters.values())),
                "parameter_count": len(base_parameters),
            },
            "participating_clients": len(splits),
            "mean_train_reconstruction_error": float(np.mean(losses)),
            "client_sizes": {company: size for company, size in zip(splits.keys(), sizes)},
            "clients": client_logs,
            "server_aggregate": {
                "weighted_by": "number of benign training rows",
                "global_parameter_change_norm": float(sum(aggregate_change.values())),
                "largest_changed_layers": sorted(
                    ({"parameter": key, "change_norm": value}
                     for key, value in aggregate_change.items()),
                    key=lambda item: item["change_norm"], reverse=True,
                )[:5],
            },
            "redistribution": {
                "global_model_sent_to": sorted(list(splits.keys())),
            },
        })

    return model, scaler, round_logs


def plot_summary(rows: list[dict], title: str):
    return rows


@app.post("/api/train")
def train(req: TrainRequest):
    if len(STATE["companies"]) < 2:
        raise HTTPException(400, "Upload at least two companies before training")

    feature_sets = [item["features"] for item in STATE["companies"].values()]
    if len({tuple(features) for features in feature_sets}) != 1:
        raise HTTPException(400, "All uploaded companies must have identical feature columns")

    features = feature_sets[0]
    splits = {}
    for company, item in STATE["companies"].items():
        splits[company] = split_company(item["df"], features, req.seed)

    model, scaler, rounds = fedavg_train(features, splits, req.seed,
                                         req.rounds, req.local_epochs,
                                         req.hidden_dim, req.latent_dim,
                                         req.learning_rate)

    method_results = []
    for company, split in splits.items():
        train_x, val_x, val_y, test_x, test_y, val_df, test_df = split
        val_scores = reconstruction_scores(model, scaler.transform(val_x))
        threshold = calibrate_threshold(val_y, val_scores, "benign_p99")
        test_scores = reconstruction_scores(model, scaler.transform(test_x))
        pred = (test_scores >= threshold["threshold"]).astype(np.int64)
        metrics = classification_metrics(test_y, pred, test_scores)

        categories = {}
        for category in sorted(test_df["attack_category"].dropna().unique()):
            if category == "benign":
                continue
            mask = test_df["attack_category"].eq(category).to_numpy()
            if mask.sum():
                categories[str(category)] = classification_metrics(test_y[mask], pred[mask], test_scores[mask])

        method_results.append({
            "company": company,
            "threshold": threshold["threshold"],
            "threshold_source": threshold["source"],
            "metrics": metrics,
            "per_attack_category": categories,
            "test_rows": len(test_y),
            "benign_test_rows": int((test_y == 0).sum()),
            "attack_test_rows": int((test_y == 1).sum()),
            "score_summary": {
                "benign_mean": float(test_scores[test_y == 0].mean()) if (test_y == 0).any() else None,
                "benign_p95": float(np.percentile(test_scores[test_y == 0], 95)) if (test_y == 0).any() else None,
                "attack_mean": float(test_scores[test_y == 1].mean()) if (test_y == 1).any() else None,
            },
        })

    run_id = str(uuid.uuid4())[:8]
    checkpoint = DEMO_DIR / f"fedavg_{run_id}.pt"
    torch.save(model.state_dict(), checkpoint)

    run = {
        "schema_version": 2,
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": req.seed,
        "rounds": req.rounds,
        "local_epochs": req.local_epochs,
        "training_epochs": req.rounds * req.local_epochs,
        "training_epochs_definition": "total local epochs per client (rounds x local_epochs)",
        "hidden_dim": req.hidden_dim,
        "latent_dim": req.latent_dim,
        "learning_rate": req.learning_rate,
        "companies": sorted(splits),
        "data_provenance": {
            company: {
                "filename": STATE["companies"][company]["filename"],
                "sha256": STATE["companies"][company]["source_sha256"],
                "source_rows": STATE["companies"][company]["source_rows"],
                "uploaded_rows_used": int(STATE["companies"][company]["df"].shape[0]),
                "source_metadata_present": STATE["companies"][company]["source_metadata_present"],
                "sampling_seed": STATE["companies"][company]["sampling_seed"],
                "source_rows_by_file": {
                    str(source_file): rows["_source_row"].astype(int).tolist()
                    for source_file, rows in STATE["companies"][company]["df"].groupby("_source_file")
                },
                "feature_names": features,
            }
            for company in splits
        },
        "checkpoint": str(checkpoint),
        "round_logs": rounds,
        "company_results": method_results,
        "caveat": "Live-demo model only. This is not a temporal holdout or proof of production/generalization performance.",
    }
    STATE["runs"].append(run)
    STATE["active_run"] = run
    (DEMO_DIR / f"{run_id}.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
    return run


@app.post("/api/reset")
def reset():
    STATE["companies"] = {}
    STATE["active_run"] = None
    return {"ok": True}


@app.get("/company/{company}", response_class=HTMLResponse)
def company_page(company: str):
    company = company.upper()
    if company not in {"A", "B", "C"}:
        raise HTTPException(404, "Unknown company")
    return (ROOT / "demo_ui" / "company.html").read_text(encoding="utf-8")


@app.get("/api/company/{company}/status")
def company_status(company: str):
    company = company.upper()
    if company not in {"A", "B", "C"}:
        raise HTTPException(404, "Unknown company")

    item = STATE["companies"].get(company)
    company_data = None
    if item:
        company_data = {
            "uploaded": True,
            "rows": item["df"].shape[0],
            "filename": item["filename"],
            "source_sha256": item["source_sha256"],
            "source_rows": item["source_rows"],
            "sampled_rows": item["df"].shape[0],
            "features": len(item["features"]),
            "benign": int((item["df"]["label"] == 0).sum()),
            "attack": int((item["df"]["label"] == 1).sum()),
            "categories": item["df"].get("attack_category", pd.Series(["unknown"])).value_counts().to_dict(),
            "sample_cap": item["sample_cap"],
        }
    else:
        company_data = {"uploaded": False}

    ordered_runs = sorted(STATE["runs"], key=lambda run: run.get("timestamp", ""))
    latest_run = ordered_runs[-1] if ordered_runs else None
    round_data = []
    result = None
    run_history = []
    for run in ordered_runs:
        result_for_run = next((x for x in run["company_results"] if x["company"] == company), None)
        rounds_for_run = [
            {
                "run_id": run["run_id"],
                "round": r["round"],
                "stage": r.get("stage", "base_model -> local_training -> FedAvg -> redistribution"),
                "local": r.get("clients", {}).get(company),
                "server_global_change": r.get("server_aggregate", {}).get("global_parameter_change_norm"),
                "redistributed": company in r.get("redistribution", {}).get("global_model_sent_to", []),
            }
            for r in run["round_logs"]
        ]
        run_history.append({"run_id": run["run_id"], "timestamp": run["timestamp"],
                            "seed": run["seed"], "rounds": rounds_for_run,
                            "result": result_for_run})
        round_data.extend(rounds_for_run)
    # Prefer the active run so this page agrees with the server dashboard; otherwise fall
    # back to the newest archived run and label it as such.
    active_run = STATE["active_run"]
    result_source = None
    result_run_id = None
    if active_run:
        result = next((x for x in active_run["company_results"] if x["company"] == company), None)
        if result:
            result_source, result_run_id = "active", active_run["run_id"]
    if result is None:
        for run in reversed(ordered_runs):
            result = next((x for x in run["company_results"] if x["company"] == company), None)
            if result:
                result_source, result_run_id = "archived", run["run_id"]
                break

    return {"company": company, "data": company_data, "run": latest_run,
            "rounds": round_data, "result": result, "result_source": result_source,
            "result_run_id": result_run_id,
            "active_run_id": active_run["run_id"] if active_run else None,
            "sample_cap": STATE["sample_cap"], "run_history": run_history}


@app.get("/api/history")
def history():
    return {"runs": sorted(STATE["runs"], key=lambda run: run.get("timestamp", ""))}
