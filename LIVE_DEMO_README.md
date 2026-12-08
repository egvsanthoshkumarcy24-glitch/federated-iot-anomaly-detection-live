# Live Federated IoT Demo

## Start

```powershell
cd C:\Users\Giri Vardhan\federated-iot-anomaly-detection
& .\.venv311\Scripts\python.exe -m uvicorn demo_app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Presentation flow

1. Upload Company A CSV.
2. Upload Company B CSV.
3. Optionally upload Company C CSV.
4. Set sample cap (100–10000; recommended 500–3000 rows for a laptop). Changing it
   resamples already-uploaded companies from their full upload, so no re-upload is needed.
5. Set seed, rounds (1–5), and local epochs (1–3). The server rejects values outside these ranges.
6. Click **Start FedAvg training**.
7. Explain each company card, the round log, threshold, anomalies, FPR, FNR, and ROC/PR-AUC.

## CSV format

- Exactly 115 numeric feature columns.
- A `label` column: `0` benign, `1` attack.
- Optional `attack_category` column is displayed when present.
- Feature columns must match across Company A, B, and C.

## Live-run limits

- Random train/validation/test split within uploaded samples.
- Benign-only training.
- Validation-only F1 threshold calibration.
- Shared scaler fitted on pooled benign training data.
- Raw records remain on the demo server process.
- No privacy mechanism or temporal/capture-session guarantee is claimed.
- A small sample can produce unstable metrics.

## Tests

```powershell
& .\.venv311\Scripts\python.exe -m pytest tests/test_live_demo.py tests/test_federated_experiment.py -q
```

## Verify the complete real-data path

Regenerate the small Company A/B/C CSVs from the available N-BaIoT raw CSV files,
including raw source-file hashes and row IDs:

```powershell
& .\.venv311\Scripts\python.exe .\scripts\prepare_live_demo_samples.py
& .\.venv311\Scripts\python.exe .\scripts\verify_live_demo_e2e.py
```

The verifier uploads those exact files, checks the uploaded SHA-256 values,
compares sampled feature rows back to their raw source rows, runs two FedAvg
rounds, asserts all three clients return nonzero parameter updates, and verifies
that the aggregated checkpoint is saved. Its report is written to
`experiments/live_demo_e2e_verification.json`.

The web app is an in-process federated simulation: all client objects run in one
server process. It performs actual PyTorch local training and weighted parameter
aggregation, but is not a multi-host deployment and does not provide a network
privacy boundary.
