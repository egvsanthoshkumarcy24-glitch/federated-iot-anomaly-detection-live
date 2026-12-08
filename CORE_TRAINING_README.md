# Rigorous Local FedAvg Training

## Purpose

This runner trains an unsupervised 115-feature PyTorch autoencoder for Company A, B, and C using source-provenance-preserving N-BaIoT splits.

## Data mapping

- Company A: device 1
- Company B: device 8
- Company C: device 2

The runner samples 3000 benign training rows, 500 benign validation rows, and 500 benign test rows per company. Each available attack category contributes 150 validation rows and 150 test rows.

## Run

```powershell
& .\.venv311\Scripts\python.exe .\scripts\research_fedavg.py --seed 42 --rounds 3 --local-epochs 1 --epochs 5
```

Additional seeds:

```powershell
& .\.venv311\Scripts\python.exe .\scripts\research_fedavg.py --seed 43 --rounds 3 --local-epochs 1 --epochs 5
& .\.venv311\Scripts\python.exe .\scripts\research_fedavg.py --seed 44 --rounds 3 --local-epochs 1 --epochs 5
```

## Outputs

`experiments/research_fedavg/seed-<seed>/` contains:

- `experiment_report.json`
- `comparative_metrics.csv`
- Reconstruction-error plots
- Per-client and per-method test metrics

Generated split CSVs are written under `data/research/` and are not published.

## Reproducibility and safety

- Training uses benign samples only.
- Scalers fit on benign training data only.
- Thresholds are calibrated with validation labels only.
- Test labels are used only for final evaluation.
- Source-file and source-row provenance prevent train/validation/test source overlap.
- No capture-session or temporal claim is made when timestamps are unavailable.

## Current environment

The current research runner is an in-process CPU FedAvg implementation using the Flower package and named PyTorch state dictionaries. It is suitable for local demonstration and reproducible experiments, not as an external multi-host Flower deployment.
