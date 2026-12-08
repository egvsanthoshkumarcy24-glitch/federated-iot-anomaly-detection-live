"""Verify live API training against actual N-BaIoT-derived Company A/B/C CSVs."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo_app

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "experiments" / "live_demo_samples"
REPORT_PATH = ROOT / "experiments" / "live_demo_e2e_verification.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    with tempfile.TemporaryDirectory(prefix="fed_iot_e2e_") as temp_dir:
        demo_app.DEMO_DIR = ROOT / "experiments" / "live_demo"
        demo_app.DEMO_DIR.mkdir(parents=True, exist_ok=True)
        demo_app.STATE["companies"] = {}
        demo_app.STATE["runs"] = []
        demo_app.STATE["active_run"] = None
        client = TestClient(demo_app.app)

        manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
        raw_hash_checks = {}
        for company, info in manifest.items():
            device = info["device"]
            for source_name, expected_hash in info["raw_source_hashes"].items():
                source_path = ROOT / "data" / "extracted" / source_name
                actual_hash = sha256_file(source_path)
                if actual_hash != expected_hash:
                    raise AssertionError(f"Raw source hash mismatch: {source_name}")
                raw_hash_checks[source_name] = {"device": device, "sha256": actual_hash, "matches_manifest": True}
        upload_details = {}
        uploaded_bytes = {}
        for company in ("A", "B", "C"):
            path = SAMPLES / f"company_{company.lower()}_demo.csv"
            raw_bytes = path.read_bytes()
            uploaded_bytes[company] = raw_bytes
            response = client.post(
                f"/api/upload/{company}?sample_cap=3000",
                files={"file": (path.name, raw_bytes, "text/csv")},
            )
            response.raise_for_status()
            upload_details[company] = response.json()
            expected_hash = sha256(raw_bytes)
            if upload_details[company]["source_sha256"] != expected_hash:
                raise AssertionError(f"Upload hash mismatch for company {company}")

        req = {
            "seed": 42,
            "rounds": 2,
            "local_epochs": 1,
            "epochs": 2,
            "sample_cap": 3000,
            "hidden_dim": 64,
            "latent_dim": 16,
            "learning_rate": 0.001,
        }
        response = client.post("/api/train", json=req)
        response.raise_for_status()
        run = response.json()

        if len(run["round_logs"]) != req["rounds"]:
            raise AssertionError("Unexpected round count")
        if any(r["participating_clients"] != 3 for r in run["round_logs"]):
            raise AssertionError("Not all three companies participated in every round")
        for round_log in run["round_logs"]:
            if round_log["server_aggregate"]["global_parameter_change_norm"] <= 0:
                raise AssertionError(f"Global parameters did not change in round {round_log['round']}")
            for company, client_log in round_log["clients"].items():
                if client_log["training_rows"] <= 0 or client_log["local_parameter_change_norm"] <= 0:
                    raise AssertionError(f"Company {company} did not return a trained update")

        feature_names = run["data_provenance"]["A"]["feature_names"]
        source_checks = {}
        for company in ("A", "B", "C"):
            data = demo_app.STATE["companies"][company]["df"]
            sources = run["data_provenance"][company]["source_rows_by_file"]
            checked = 0
            for source_name, source_ids in sources.items():
                raw_path = ROOT / "data" / "extracted" / source_name
                if not raw_path.exists():
                    raise AssertionError(f"Raw source not found for provenance check: {raw_path}")
                max_row = max(source_ids)
                raw = pd.read_csv(raw_path, nrows=max_row + 1)
                uploaded_source = data.loc[data["_source_file"] == source_name]
                source_index = uploaded_source["_source_row"].astype(int).to_numpy()
                expected = raw.loc[source_index, feature_names].to_numpy(dtype=np.float64)
                actual = uploaded_source[feature_names].to_numpy(dtype=np.float64)
                if not np.allclose(expected, actual, rtol=0, atol=1e-10):
                    raise AssertionError(f"Source row values mismatch for {company}/{source_name}")
                checked += len(source_index)
            source_checks[company] = {
                "source_rows_verified_against_raw_csv": checked,
                "source_files": list(sources),
                "uploaded_sha256": run["data_provenance"][company]["sha256"],
                "matches_uploaded_bytes": run["data_provenance"][company]["sha256"] == sha256(uploaded_bytes[company]),
                "raw_metadata_present": run["data_provenance"][company]["source_metadata_present"],
                "raw_source_hashes_verified": {
                    source: raw_hash_checks[source]
                    for source in sources
                },
            }

        result_rows = []
        for result in run["company_results"]:
            metrics = result["metrics"]
            result_rows.append({
                "company": result["company"],
                "threshold_source": result["threshold_source"],
                "threshold": result["threshold"],
                "test_rows": result["test_rows"],
                "benign_test_rows": result["benign_test_rows"],
                "attack_test_rows": result["attack_test_rows"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "confusion_matrix": metrics["confusion_matrix"],
            })

        report = {
            "verification": "passed",
            "run_id": run["run_id"],
            "seed": run["seed"],
            "rounds": run["rounds"],
            "companies": run["companies"],
            "architecture": {"input_features": len(feature_names),
                             "hidden_dim": run["hidden_dim"],
                             "latent_dim": run["latent_dim"]},
            "training": {"local_epochs": run["local_epochs"],
                         "round_logs": run["round_logs"]},
            "source_validation": source_checks,
            "metrics": result_rows,
            "model_checkpoint_exists": Path(run["checkpoint"]).exists(),
            "caveat": "Actual PyTorch training on uploaded dataset rows, simulated as three clients in one process. Not a multi-host deployment.",
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
