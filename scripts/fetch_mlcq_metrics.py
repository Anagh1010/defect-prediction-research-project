"""
Fetch precomputed MLCQ code-metrics CSVs from open GitHub replication repositories:
  1. aisepucrio/ImprovMLCQ (covers all 4 MLCQ smells: blob, data class, feature envy, long method)
  2. milica-skipina/ML-code-smell-detection (Feature Envy & Data Class CK/RepositoryMiner metrics)

Downloads files into datasets/mlcq/metrics/ and logs schema + join overlap with
datasets/mlcq/MLCQCodeSmellSamples.csv.
"""
import argparse
import os
from pathlib import Path
from typing import List, Dict
import requests

GITHUB_API_HEADERS = {"Accept": "application/vnd.github.v3+json"}


def list_github_files(owner: str, repo: str, path: str = "") -> List[Dict]:
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}".rstrip("/")
    resp = requests.get(url, headers=GITHUB_API_HEADERS, timeout=30)
    if resp.status_code != 200:
        print(f"[WARN] GitHub API {url} returned {resp.status_code}")
        return []
    items = resp.json()
    if not isinstance(items, list):
        return []
    files = []
    for item in items:
        if item.get("type") == "file":
            files.append(item)
        elif item.get("type") == "dir":
            files.extend(list_github_files(owner, repo, item["path"]))
    return files


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] Exists: {dest}")
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"[OK] Downloaded {dest} ({dest.stat().st_size / 1024:.1f} KB)")


def inspect_and_log(samples_csv: Path, metrics_dir: Path) -> None:
    import pandas as pd

    samples = pd.read_csv(samples_csv, sep=";")
    unique_samples = samples[["sample_id", "smell", "code_name", "path"]].drop_duplicates()
    print(f"\nMLCQCodeSmellSamples.csv: {len(samples)} reviews, {unique_samples['sample_id'].nunique()} unique sample_ids")

    for csv_path in sorted(metrics_dir.rglob("*.csv")):
        try:
            df = pd.read_csv(csv_path, sep=None, engine="python")
        except Exception as e:
            print(f"[WARN] Could not parse {csv_path.name}: {e}")
            continue
        cols = list(df.columns)
        num_cols = list(df.select_dtypes(include="number").columns)
        overlap_id = 0
        for cand in ["sample_id", "id", "ID", "SampleID"]:
            if cand in df.columns:
                overlap_id = len(set(df[cand].dropna().astype(str)) & set(unique_samples["sample_id"].astype(str)))
                break
        print(f"  - {csv_path.relative_to(metrics_dir)}: shape={df.shape}, numeric_cols={len(num_cols)}, sample_id_overlap={overlap_id}")
        print(f"    cols[:12]={cols[:12]}")


def main():
    parser = argparse.ArgumentParser(description="Fetch precomputed MLCQ code-metrics CSVs.")
    parser.add_argument("--samples-csv", type=str, default="datasets/mlcq/MLCQCodeSmellSamples.csv")
    parser.add_argument("--out-dir", type=str, default="datasets/mlcq/metrics")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    repos = [
        ("aisepucrio", "ImprovMLCQ"),
        ("milica-skipina", "ML-code-smell-detection"),
    ]

    for owner, repo in repos:
        print(f"\nScanning {owner}/{repo}...")
        files = list_github_files(owner, repo)
        targets = [
            f for f in files
            if f["name"].lower().endswith((".csv", ".zip"))
            and any(k in f["path"].lower() for k in ("data", "metric", "feature", "mlcq", "smell", "out", "blob", "envy", "long", "class"))
        ]
        if not targets:
            targets = [f for f in files if f["name"].lower().endswith((".csv", ".zip"))]
        for f in targets:
            rel = Path(f["path"])
            dest = out_dir / repo / rel
            if f.get("download_url"):
                try:
                    download_url(f["download_url"], dest)
                except Exception as e:
                    print(f"[WARN] Failed {f['path']}: {e}")

    inspect_and_log(Path(args.samples_csv), out_dir)


if __name__ == "__main__":
    main()
