"""
Interactive Faithfulness Visualization Dashboard (Phase 4 Deliverable).
Run with:
  streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.stats_analysis import compare_explainers_vs_random, run_blocked_stats_per_model


st.set_page_config(page_title="Resampling-XAI Faithfulness Audit", layout="wide")
st.title("Resampling-Induced Explainability Distortion Audit")
st.caption("Leakage-Controlled, Scale-Normalized Faithfulness & Stability Evaluation Across Software Quality Models")

res_dir = Path("results")
csvs = sorted(p for p in res_dir.rglob("*.csv") if "tables" not in p.parts)
if not csvs:
    st.warning("No result CSVs found in results/. Run `run_pilot.py` or `run_experiment.py` first.")
    st.stop()

rel_names = [str(p.relative_to(res_dir)) for p in csvs]

# Default-select a single coherent run folder (never mix pilot_audit.csv with final/audit_*.csv)
default_files = [n for n in rel_names if n.startswith("final/audit_")]
if not default_files:
    default_files = [n for n in rel_names if n.startswith("one_hour/audit_")]
if not default_files:
    default_files = [n for n in rel_names if n.startswith("dev/audit_")]
if not default_files:
    default_files = [n for n in rel_names if "pilot" not in n] or rel_names

selected_files = st.sidebar.multiselect("Result CSVs", rel_names, default=default_files)
if not selected_files:
    st.info("Select at least one result CSV in the sidebar.")
    st.stop()

df = pd.concat([pd.read_csv(res_dir / name) for name in selected_files], ignore_index=True)
if "faithfulness_gap_mean" not in df.columns and {"ins_auc_mean", "del_auc_mean"}.issubset(df.columns):
    df["faithfulness_gap_mean"] = df["ins_auc_mean"] - df["del_auc_mean"]
if "faithfulness_gap_empirical" not in df.columns and {"ins_auc_empirical", "del_auc_empirical"}.issubset(df.columns):
    df["faithfulness_gap_empirical"] = df["ins_auc_empirical"] - df["del_auc_empirical"]

dataset_opt = st.sidebar.selectbox("Dataset", ["All"] + sorted(df["dataset"].dropna().unique().tolist()))
model_opt = st.sidebar.selectbox("Model", sorted(df["model"].dropna().unique().tolist()))
if model_opt is None:
    st.stop()

sub_m: pd.DataFrame = df.loc[df["model"] == model_opt].copy()
if dataset_opt != "All":
    sub_m = sub_m.loc[sub_m["dataset"] == dataset_opt].copy()

exp_opt = st.sidebar.selectbox("Explainer", sorted(sub_m["explainer"].dropna().unique().tolist()))
if exp_opt is None:
    st.stop()
candidate_metrics = [
    "norm_gap_empirical",
    "norm_gap_mean",
    "norm_del_auc_empirical",
    "norm_ins_auc_empirical",
    "norm_del_auc_mean",
    "norm_ins_auc_mean",
    "faithfulness_gap_empirical",
    "faithfulness_gap_mean",
    "del_auc_empirical",
    "del_auc_mean",
    "ins_auc_empirical",
    "ins_auc_mean",
    "mean_minority_prob",
    "pr_auc",
    "mcc_tuned",
    "mcc",
    "stability_rho",
    "sanity_rand_rho",
]
available_metrics = [m for m in candidate_metrics if m in df.columns]
metric_opt = st.sidebar.selectbox("Audit Metric", available_metrics)
if metric_opt is None:
    st.stop()

sub: pd.DataFrame = sub_m.loc[sub_m["explainer"] == exp_opt].copy()
n_blocks = int(pd.Series(sub["block_id"]).nunique())
mean_pr_auc = float(pd.Series(sub["pr_auc"]).mean())
mean_metric = float(pd.Series(sub[metric_opt]).mean())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Blocks", n_blocks)
col2.metric("Rows", len(sub))
col3.metric("Mean PR-AUC", f"{mean_pr_auc:.4f}")
col4.metric(f"Mean {metric_opt}", f"{mean_metric:.4f}")

c_left, c_right = st.columns(2)
with c_left:
    st.subheader(f"{metric_opt} by Imbalance Regime")
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=sub, x="regime", y=metric_opt, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with c_right:
    st.subheader(f"PR-AUC vs. {metric_opt} Trade-Off")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(data=sub, x="pr_auc", y=metric_opt, hue="regime", s=70, ax=ax2)
    st.pyplot(fig2)
    plt.close(fig2)

st.subheader(f"Blocked Friedman + Holm-Wilcoxon + Paired Rank-Biserial ({model_opt} / {exp_opt})")
stats_res = run_blocked_stats_per_model(df if dataset_opt == "All" else sub_m, metric_opt, model_opt, exp_opt)
if "error" in stats_res:
    st.info(stats_res["error"])
else:
    st.write(
        f"**Blocks (N):** {stats_res['n_blocks']} | **Friedman chi2:** {stats_res['friedman_stat']:.4f} | **p-value:** {stats_res['friedman_p']:.4e}"
    )
    st.dataframe(stats_res["pairwise"], use_container_width=True)

if "random" in sub_m["explainer"].dropna().unique().tolist():
    st.subheader("Explainers vs. Random Attribution Control")
    vs_rand = compare_explainers_vs_random(sub_m, metrics=[metric_opt])
    if not vs_rand.empty:
        st.dataframe(vs_rand, use_container_width=True)
