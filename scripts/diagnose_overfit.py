"""Diagnostic for overfitting versus easy separation in completed FedAvg artifacts."""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ae_core import (Autoencoder, StandardScaler, TrainingConfig,
                     calibrate_threshold, classification_metrics,
                     load_split, reconstruction_scores)

ROOT = Path('.')
OUT = ROOT / 'experiments' / 'overfit_diagnosis'
OUT.mkdir(parents=True, exist_ok=True)

runs = sorted(glob.glob(str(ROOT / 'experiments' / 'run-*')), key=lambda p: p)
exp = Path(runs[-1])
report = json.loads((exp / 'experiment_report.json').read_text())
features = report['dataset_manifest']['companies']['company_a']['feature_names']

# Shared pooled-benign scaler and the selected FedAvg checkpoint.
train_parts = []
for company in ('company_a', 'company_b'):
    x, y, _ = load_split(str(ROOT / 'data' / 'processed' / f'{company}_train.csv'), features)
    train_parts.append(x)
scaler = StandardScaler().fit(np.concatenate(train_parts, axis=0))
model = Autoencoder(len(features), 64, 16)
model.load_state_dict(torch.load(exp / 'federated_candidate_0' / 'federated.pt', map_location='cpu', weights_only=True))

rows = []
feature_auc = {}
for company in ('company_a', 'company_b'):
    train_x, train_y, _ = load_split(str(ROOT / 'data' / 'processed' / f'{company}_train.csv'), features)
    val_x, val_y, _ = load_split(str(ROOT / 'data' / 'processed' / f'{company}_val.csv'), features)
    test_x, test_y, test_df = load_split(str(ROOT / 'data' / 'processed' / f'{company}_test.csv'), features)

    train_scores = reconstruction_scores(model, scaler.transform(train_x))
    val_scores = reconstruction_scores(model, scaler.transform(val_x))
    test_scores = reconstruction_scores(model, scaler.transform(test_x))

    for split_name, y, scores in (
        ('train', train_y, train_scores),
        ('val', val_y, val_scores),
        ('test', test_y, test_scores),
    ):
        benign = scores[y == 0]
        attack = scores[y == 1]
        rows.append({
            'company': company, 'split': split_name,
            'benign_mean': float(benign.mean()), 'benign_median': float(np.median(benign)),
            'benign_p95': float(np.percentile(benign, 95)),
            'attack_mean': float(attack.mean()) if len(attack) else None,
            'attack_median': float(np.median(attack)) if len(attack) else None,
        })

    threshold = calibrate_threshold(val_y, val_scores, 'f1')['threshold']
    pred = (test_scores >= threshold).astype(np.int64)
    metrics = classification_metrics(test_y, pred, test_scores)

    # Univariate validation label AUC for ranking feature leakage/strong class separation.
    univariate = []
    for i, feature in enumerate(features):
        values = val_x[:, i]
        auc = metrics if False else None
        if len(np.unique(values)) > 1:
            order = np.argsort(values)
            ranked_y = val_y[order]
            positives = np.sum(ranked_y == 1)
            negatives = np.sum(ranked_y == 0)
            auc_forward = 0.0
            # Mann-Whitney univariate AUC: positive rank above positive values.
            from sklearn.metrics import roc_auc_score
            auc_forward = roc_auc_score(val_y, values)
            univariate.append((feature, max(auc_forward, 1.0 - auc_forward)))
    univariate.sort(key=lambda x: x[1], reverse=True)
    feature_auc[company] = univariate[:20]

    rows.append({
        'company': company, 'split': 'frozen_test_operating_point',
        'threshold': threshold,
        'accuracy': metrics['accuracy'], 'precision': metrics['precision'],
        'recall': metrics['recall'], 'f1': metrics['f1'],
        'false_positive_rate': metrics['false_positive_rate'],
        'roc_auc': metrics['roc_auc'], 'pr_auc': metrics['pr_auc'],
        'confusion_matrix': metrics['confusion_matrix'],
    })

pd.DataFrame(rows).to_csv(OUT / 'reconstruction_distribution_diagnosis.csv', index=False)
(OUT / 'top_validation_feature_separation.json').write_text(json.dumps(feature_auc, indent=2))

print('Latest experiment:', exp)
print(pd.DataFrame(rows).to_string(index=False))
print('Top validation feature separations:', json.dumps(feature_auc, indent=2))
