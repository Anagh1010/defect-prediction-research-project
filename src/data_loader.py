"""
Dataset loaders enforcing strict, domain-appropriate partitioning:
  - ApacheJIT: Per-project chronological unbalanced splits rebuilt from apachejit_total.csv
  - Yatish JIRA: Semantic-version-sorted chronological release-to-release splits per project
  - MLCQ: Majority-vote aggregation (none vs. minor/major/critical) joined with precomputed
    CK/code metrics + project-grouped stratified CV
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split


@dataclass
class DataBlock:
    dataset: str
    block_id: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_names: List[str]
    metadata: Dict = field(default_factory=dict)


# Columns that encode (or proxy) the target and must NEVER be used as features.
#   - MLCQ metrics CSVs ship their own smell `label` and a dataset-origin `from_project` id.
#   - Yatish JIRA ships RealBug/HeuBug labels and their counts (HeuBug = SZZ heuristic label).
LEAKY_COLUMNS = {
    "label", "labels", "target", "class", "y",
    "from_project",
    "is_smelly", "is_smelly_m", "smell", "severity", "severity_m",
    "buggy", "is_buggy", "bug", "bugs",
    "realbug", "realbugcount", "heubug", "heubugcount",
}


def is_leaky_column(col: str) -> bool:
    """True for target/label-proxy columns (exact denylist or any column containing 'bug')."""
    c = str(col).strip().lower()
    return c in LEAKY_COLUMNS or "bug" in c


def _numeric_features(df: pd.DataFrame, drop_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    to_drop = [c for c in df.columns if c in drop_cols or is_leaky_column(c)]
    work = df.drop(columns=to_drop, errors="ignore").copy()
    for col in work.columns:
        if work[col].dtype == bool:
            work[col] = work[col].astype(int)
    feat_df = work.select_dtypes(include=[np.number]).copy()
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feat_df, list(feat_df.columns)


def _carve_stratified_val(
    X_df: pd.DataFrame, y: np.ndarray, val_ratio: float, seed: int
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    if val_ratio <= 0 or len(y) < 30 or int(y.sum()) < 4:
        return X_df.reset_index(drop=True), y, X_df.iloc[:0].copy(), y[:0]
    try:
        idx = np.arange(len(y))
        tr_idx, val_idx = train_test_split(idx, test_size=val_ratio, stratify=y, random_state=seed)
        return (
            X_df.iloc[tr_idx].reset_index(drop=True),
            y[tr_idx],
            X_df.iloc[val_idx].reset_index(drop=True),
            y[val_idx],
        )
    except ValueError:
        return X_df.reset_index(drop=True), y, X_df.iloc[:0].copy(), y[:0]


def load_apachejit_blocks(
    csv_path: str, train_ratio: float = 0.70, val_ratio: float = 0.15
) -> Iterator[DataBlock]:
    """
    Rebuild unbalanced per-project chronological splits directly from apachejit_total.csv.
    Explicitly avoids the pre-balanced apachejit_train.csv file.
    Carves the chronological tail of the training split as X_val, y_val before resampling.
    """
    path = Path(csv_path)
    if "train" in path.name.lower():
        raise ValueError(
            "Do NOT load pre-balanced apachejit_train.csv. Use apachejit_total.csv to preserve natural imbalance."
        )
    df = pd.read_csv(path)
    col_map = {c.lower(): c for c in df.columns}
    proj_col = col_map.get("project", "project")
    time_col = col_map.get("author_date", col_map.get("commit_date", "author_date"))
    label_col = col_map.get("buggy", col_map.get("label", "buggy"))
    drop_cols = [proj_col, time_col, label_col, "commit_id", "hash", "year"]

    for project, group in sorted(df.groupby(proj_col), key=lambda x: x[0]):
        group = group.sort_values(by=time_col, ascending=True).reset_index(drop=True)
        split_idx = int(len(group) * train_ratio)
        tr_full = group.iloc[:split_idx]
        test_df = group.iloc[split_idx:]

        y_tr_full = tr_full[label_col].astype(int).to_numpy()
        y_test = test_df[label_col].astype(int).to_numpy()
        if y_tr_full.sum() < 10 or y_test.sum() < 5:
            continue

        val_start = int(len(tr_full) * (1.0 - val_ratio))
        train_df = tr_full.iloc[:val_start]
        val_df = tr_full.iloc[val_start:]

        y_train = train_df[label_col].astype(int).to_numpy()
        y_val = val_df[label_col].astype(int).to_numpy()
        if y_train.sum() < 5 or (len(y_val) > 0 and y_val.sum() < 1):
            train_df = tr_full
            val_df = tr_full.iloc[:0]
            y_train = y_tr_full
            y_val = y_tr_full[:0]

        X_train, feat_names = _numeric_features(train_df, drop_cols)
        X_val = val_df[feat_names].copy() if len(val_df) else X_train.iloc[:0].copy()
        for col in feat_names:
            if X_val[col].dtype == bool:
                X_val[col] = X_val[col].astype(int)
        X_val = X_val.replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True)

        X_test = test_df[feat_names].copy()
        for col in feat_names:
            if X_test[col].dtype == bool:
                X_test[col] = X_test[col].astype(int)
        X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True)

        yield DataBlock(
            dataset="apachejit",
            block_id=f"apachejit_{project}",
            X_train=X_train.reset_index(drop=True),
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            y_test=y_test,
            feature_names=feat_names,
            metadata={"project": project, "n_total": len(group)},
        )


def _jira_version_sort_key(path: Path) -> Tuple:
    """
    Semantic/natural version sort key for JIRA release filenames like:
      camel-2.9.0.csv < camel-2.10.0.csv < camel-2.11.0.csv
      hive-0.9.0.csv < hive-0.10.0.csv < hive-0.12.0.csv
      wicket-1.3.0-incubating-beta-1.csv < wicket-1.3.0-beta2.csv < wicket-1.5.3.csv
    """
    m = re.match(r"^([a-zA-Z]+)-(.+)$", path.stem)
    ver_str = m.group(2) if m else path.stem
    nums = [int(x) for x in re.findall(r"\d+", ver_str)]
    # Pre-releases (beta/incubating/preview/rc) sort before final release of same major.minor.patch
    lower = ver_str.lower()
    is_final = 1 if not any(tag in lower for tag in ("beta", "alpha", "rc", "preview", "incubating")) else 0
    # Incubating beta-1 sorts before beta2
    is_non_incubating = 0 if "incubating" in lower else 1
    return (nums[:3], is_final, is_non_incubating, nums[3:], lower)


def load_jira_blocks(jira_dir: str, val_ratio: float = 0.15, seed: int = 42) -> Iterator[DataBlock]:
    """
    Load Yatish JIRA chronological release-to-release pairs (train on release r, test on release r+1).
    Reads strictly *.csv directly inside jira_dir (not parent benchmark directories).
    """
    base = Path(jira_dir)
    csvs = sorted(base.glob("*.csv"))
    by_project: Dict[str, List[Path]] = {}
    for p in csvs:
        m = re.match(r"^([a-zA-Z]+)-(.+)$", p.stem)
        if not m:
            continue
        proj = m.group(1).lower()
        by_project.setdefault(proj, []).append(p)

    for proj, files in sorted(by_project.items()):
        files = sorted(files, key=_jira_version_sort_key)
        for idx in range(len(files) - 1):
            tr_df = pd.read_csv(files[idx])
            te_df = pd.read_csv(files[idx + 1])

            label_col = next(
                (c for c in ["RealBug", "HeuBug", "bug", "Bug", "is_buggy"] if c in tr_df.columns),
                None,
            )
            if label_col is None:
                continue

            # HeuBug/RealBug/*Count are additionally removed by is_leaky_column()
            drop_cols = [label_col, "File", "file", "RealBugCount", "HeuBugCount", "HeuBug", "RealBug"]
            y_tr_full = (tr_df[label_col].astype(float) > 0).astype(int).to_numpy()
            y_test = (te_df[label_col].astype(float) > 0).astype(int).to_numpy()
            if y_tr_full.sum() < 5 or y_test.sum() < 5:
                continue

            X_tr_full, feat_names = _numeric_features(tr_df, drop_cols)
            X_test = te_df[feat_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True)
            X_train, y_train, X_val, y_val = _carve_stratified_val(X_tr_full, y_tr_full, val_ratio, seed)

            yield DataBlock(
                dataset="jira",
                block_id=f"jira_{files[idx].stem}_to_{files[idx + 1].stem}",
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                feature_names=feat_names,
                metadata={"project": proj, "train_release": files[idx].stem, "test_release": files[idx + 1].stem},
            )


def aggregate_mlcq_reviews(df: pd.DataFrame, tie_break_rule: str = "conservative_none") -> pd.DataFrame:
    """
    Aggregate MLCQ developer reviews per (sample_id, smell) into a binary label:
      - severity == 'none' -> 0
      - severity in {'minor', 'major', 'critical'} -> 1
    Majority vote across reviewers; deterministic tie-breaking.
    """
    work = df.copy()
    work["is_smelly"] = (work["severity"].astype(str).str.lower().str.strip() != "none").astype(int)

    def _vote(series: pd.Series) -> int:
        ones = int((series == 1).sum())
        zeros = int((series == 0).sum())
        if ones > zeros:
            return 1
        if zeros > ones:
            return 0
        return 0 if tie_break_rule == "conservative_none" else 1

    group_cols = ["sample_id", "smell"]
    meta_cols = [c for c in ["repository", "project", "type"] if c in work.columns]
    agg_dict: Dict[str, object] = {"is_smelly": _vote}
    for c in meta_cols:
        agg_dict[c] = "first"

    return work.groupby(group_cols, as_index=False).agg(agg_dict)


def _find_mlcq_metrics_file(metrics_dir: Path, smell: str) -> Optional[Path]:
    slug = smell.lower().replace(" ", "_")
    candidates = [
        p for p in sorted(metrics_dir.rglob("*.csv"))
        if slug in str(p).lower() and ("metrics_dataset" in p.name.lower() or "metric" in p.name.lower())
    ]
    return candidates[0] if candidates else None


def load_mlcq_blocks(
    samples_csv: str,
    metrics_dir: str,
    smells: Optional[List[str]] = None,
    n_splits: int = 5,
    val_ratio: float = 0.15,
    tie_break_rule: str = "conservative_none",
    random_state: int = 42,
) -> Iterator[DataBlock]:
    """
    Load MLCQ static snapshot joined with precomputed CK/code metrics from metrics_dir.
    Uses StratifiedGroupKFold grouped by repository per smell.
    """
    m_dir = Path(metrics_dir)
    if not m_dir.exists():
        raise FileNotFoundError(
            f"MLCQ metrics directory not found: {m_dir}. Run scripts/fetch_mlcq_metrics.py first."
        )

    df = pd.read_csv(samples_csv, sep=";")
    agg = aggregate_mlcq_reviews(df, tie_break_rule=tie_break_rule)
    smells = smells or ["blob", "data class", "feature envy", "long method"]
    yielded = 0

    missing_smells = []
    for smell in smells:
        metrics_file = _find_mlcq_metrics_file(m_dir, smell)
        if metrics_file is None:
            missing_smells.append(smell)
            continue

        m_df = pd.read_csv(metrics_file)
        if "sample_id" not in m_df.columns:
            continue

        sub = agg[agg["smell"].str.lower() == smell.lower()].copy()
        merged = sub.merge(m_df, on="sample_id", how="inner", suffixes=("", "_m"))
        if len(merged) < 50 or int(merged["is_smelly"].sum()) < n_splits * 2:
            continue

        drop_cols = [
            "sample_id", "smell", "is_smelly", "severity", "severity_m",
            "repository", "project", "type", "constructor", "line", "is_smelly_m",
            "label", "from_project",
        ]
        X_all, feat_names = _numeric_features(merged, drop_cols)
        if len(feat_names) < 5:
            raise ValueError(f"Too few numeric code metrics ({len(feat_names)}) in {metrics_file}")

        y_all = merged["is_smelly"].astype(int).to_numpy()
        group_col = "repository" if "repository" in merged.columns else None

        if group_col and merged[group_col].nunique() >= n_splits:
            splitter = StratifiedGroupKFold(n_splits=n_splits)
            splits = splitter.split(X_all, y_all, groups=merged[group_col])
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            splits = splitter.split(X_all, y_all)

        for fold_idx, (tr_idx, te_idx) in enumerate(splits):
            if int(y_all[te_idx].sum()) < 3:
                continue
            X_tr_full = X_all.iloc[tr_idx].reset_index(drop=True)
            y_tr_full = y_all[tr_idx]
            X_test = X_all.iloc[te_idx].reset_index(drop=True)
            y_test = y_all[te_idx]

            X_train, y_train, X_val, y_val = _carve_stratified_val(X_tr_full, y_tr_full, val_ratio, random_state)
            yielded += 1
            yield DataBlock(
                dataset="mlcq",
                block_id=f"mlcq_{smell.replace(' ', '_')}_fold{fold_idx}",
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                feature_names=feat_names,
                metadata={"smell": smell, "fold": fold_idx, "metrics_file": str(metrics_file)},
            )

    if missing_smells:
        print(f"[INFO] MLCQ smells skipped (no precomputed metrics CSV in {m_dir}): {', '.join(missing_smells)}")
    if yielded == 0:
        raise ValueError(f"No MLCQ blocks could be loaded from {samples_csv} + {metrics_dir}.")


def filter_blocks_by_pos_rate(
    blocks: List[DataBlock], max_train_pos_rate: Optional[float]
) -> Tuple[List[DataBlock], List[Dict]]:
    """
    Drop blocks where the 'minority' (buggy/smelly) class is actually the training MAJORITY.
    In those blocks SMOTE would oversample the CLEAN class and class weighting would DOWN-weight
    bugs (scale_pos_weight < 1), so they do not test the imbalance hypothesis.
    Returns (kept_blocks, excluded_info).
    """
    if max_train_pos_rate is None:
        return list(blocks), []
    kept, excluded = [], []
    for b in blocks:
        # RULE USED FOR results/final: positive rate over train + validation rows combined.
        # (Keep this unchanged so the code reproduces the reported 41-block set; note that
        # apache/hbase has y_train rate 0.506 but train+val rate 0.496, hence it is included.)
        rate = float(np.mean(np.concatenate([b.y_train, b.y_val]))) if len(b.y_val) else float(np.mean(b.y_train))
        if rate > max_train_pos_rate:
            excluded.append({"block_id": b.block_id, "train_pos_rate": round(rate, 4)})
        else:
            kept.append(b)
    return kept, excluded


def generate_synthetic_blocks(n_blocks: int = 4, random_state: int = 42) -> List[DataBlock]:
    """Synthetic heterogeneous-scale imbalanced software-metric blocks for tests."""
    rng = np.random.default_rng(random_state)
    blocks = []
    feature_names = [f"metric_{i}" for i in range(12)]
    scales = np.array([500.0, 200.0, 50.0, 10.0, 1.0, 0.5, 100.0, 25.0, 5.0, 1.0, 0.1, 10.0])

    for b in range(n_blocks):
        n_train, n_val, n_test = 340, 80, 160
        X_tr = rng.normal(0, 1, size=(n_train, 12))
        X_va = rng.normal(0, 1, size=(n_val, 12))
        X_te = rng.normal(0, 1, size=(n_test, 12))

        def _labels(X):
            logits = 1.6 * X[:, 0] - 1.3 * X[:, 1] + 0.9 * X[:, 2] - 2.0
            p = 1.0 / (1.0 + np.exp(-logits))
            return (rng.uniform(0, 1, len(X)) < p).astype(int)

        blocks.append(
            DataBlock(
                dataset="synthetic",
                block_id=f"synthetic_proj_{b}",
                X_train=pd.DataFrame(X_tr * scales, columns=feature_names),
                y_train=_labels(X_tr),
                X_val=pd.DataFrame(X_va * scales, columns=feature_names),
                y_val=_labels(X_va),
                X_test=pd.DataFrame(X_te * scales, columns=feature_names),
                y_test=_labels(X_te),
                feature_names=feature_names,
            )
        )
    return blocks
