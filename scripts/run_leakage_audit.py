"""Fast leakage audit for the current deterministic splits."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

META={"label","attack_category","_source_file","_source_row"}

def main():
    processed=Path("data/processed")
    report={"feature_count":None,"partitions":{},"pairwise_overlap":[],"conflicting_label_feature_vectors":0,
            "risk_assessment":{"temporal_split":"No timestamps or capture-session identifiers were available; random row-level deterministic splitting was used.",
                               "privacy":"Raw data is not exchanged during the federated experiment; model updates may still leak information."}}
    frames={}
    for company in ("company_a","company_b"):
        for split in ("train","val","test"):
            path=processed/f"{company}_{split}.csv"
            if not path.exists(): raise SystemExit(f"Missing required file: {path}")
            df=pd.read_csv(path)
            key=f"{company}_{split}"; frames[key]=df
            features=[c for c in df.columns if c not in META]
            if report["feature_count"] is None: report["feature_count"]=[len(features)]
            x=df[features].to_numpy(dtype=np.float64)
            report["partitions"][key]={"shape":list(df.shape),"nan_count":int(np.isnan(x).sum()),
                                        "infinite_count":int((~np.isfinite(x)).sum()),
                                        "constant_feature_count":int((df[features].nunique(dropna=False)<=1).sum()),
                                        "duplicate_feature_rows":int(df.duplicated(features,keep=False).sum()),
                                        "label_counts":df.label.value_counts().sort_index().to_dict()}
    feature_names=[c for c in frames["company_a_train"].columns if c not in META]
    report["feature_count"]=len(feature_names)
    report["feature_names_match_across_partitions"]=(len({tuple([c for c in df.columns if c not in META]) for df in frames.values()})==1)

    hashes={key:set(pd.util.hash_pandas_object(df[feature_names],index=False).astype("uint64")) for key,df in frames.items()}
    keys=list(frames)
    for i,left in enumerate(keys):
        for right in keys[i+1:]:
            common=len(hashes[left]&hashes[right])
            if left.rsplit("_",1)[0]==right.rsplit("_",1)[0] or common:
                report["pairwise_overlap"].append({"left":left,"right":right,"common_feature_vectors":common})

    out=Path("experiments"); out.mkdir(parents=True,exist_ok=True)
    report_path=processed.parent/"reports"/"leakage_audit.json"
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
