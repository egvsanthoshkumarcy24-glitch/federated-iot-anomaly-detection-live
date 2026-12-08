import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(ROOT / "experiments" / "research_fedavg" / "seed-*" / "comparative_metrics.csv")))
if not files:
    raise SystemExit("No research FedAvg CSVs found")

data = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
metrics = ["accuracy", "precision", "recall", "f1", "specificity",
           "false_positive_rate", "false_negative_rate", "balanced_accuracy",
           "roc_auc", "pr_auc"]
summary = data.groupby(["company", "method"])[metrics].agg(["mean", "std"]).reset_index()
summary.columns = ["_".join([str(x) for x in col if x]) for col in summary.columns]
out = ROOT / "experiments" / "research_fedavg" / "multiseed_summary.csv"
out.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(out, index=False)
print(summary.to_string(index=False))
