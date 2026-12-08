"""Create bounded A/B/C classroom upload samples without modifying original raw or processed data."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "extracted"
OUT = ROOT / "experiments" / "live_demo_samples"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def sample(path: Path, n: int, category: str, seed: int) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=10000)
    rng = np.random.default_rng(seed)
    if len(df) > n:
        selected = rng.choice(len(df), size=n, replace=False)
        df = df.iloc[selected].copy()
    else:
        selected = np.arange(len(df))
    df = df.reset_index(drop=True)
    df["_source_file"] = path.name
    df["_source_row"] = selected.astype(np.int64)
    df["label"] = 0 if category == "benign" else 1
    df["attack_category"] = category
    return df


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(company: str, device: int) -> dict:
    benign = sample(RAW / f"{device}.benign.csv", 3000, "benign", SEED + device)
    attacks = []
    for offset, category in enumerate(("gafgyt_combo", "mirai_udp")):
        filename_category = category.replace("_", ".")
        attacks.append(sample(RAW / f"{device}.{filename_category}.csv", 500,
                             category, SEED + device + offset))
    attack = pd.concat(attacks, ignore_index=True)
    combined = pd.concat([benign, attack], ignore_index=True)
    combined = combined.iloc[np.random.default_rng(SEED).permutation(len(combined))].reset_index(drop=True)
    path = OUT / f"company_{company.lower()}_demo.csv"
    combined.to_csv(path, index=False)
    raw_files = [RAW / f"{device}.benign.csv",
             RAW / f"{device}.gafgyt.combo.csv",
             RAW / f"{device}.mirai.udp.csv"]
    return {"company": company, "device": device, "path": str(path), "rows": len(combined),
            "benign": int((combined["label"] == 0).sum()),
            "attack": int((combined["label"] == 1).sum()),
            "sampling_seed": SEED,
            "raw_source_hashes": {p.name: sha256(p) for p in raw_files}}


def main():
    manifest = {company: prepare(company, device) for company, device in (("A", 1), ("B", 8), ("C", 2))}
    (OUT / "manifest.json").write_text(__import__("json").dumps(manifest, indent=2), encoding="utf-8")
    print(__import__("json").dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
