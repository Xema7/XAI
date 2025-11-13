import json
import os
import pandas as pd
import streamlit as st
import plotly.express as px
import networkx as nx

CHAIN_PATH = "artifacts/chain.jsonl"
METRICS_PATH = "artifacts/metrics.json"
GRAPH_PATH = "artifacts/trust_graph.gml"

st.set_page_config(page_title="DTG Transparency Dashboard", layout="wide")

st.title("🧩 Decentralized Trust Graph (DTG) Dashboard")
st.caption("Transparent AI-Driven Marketing Personalization — Demo Visualization")

# -------------------------------------------------------------------
# Load Data
# -------------------------------------------------------------------
if not os.path.exists(CHAIN_PATH):
    st.error("Please run dtg_demo.py first to generate artifacts.")
    st.stop()

# Blockchain
with open(CHAIN_PATH, "r", encoding="utf-8") as f:
    chain_data = [json.loads(line) for line in f]

# Metrics
with open(METRICS_PATH, "r", encoding="utf-8") as f:
    metrics = json.load(f)

# Graph
G = nx.read_gml(GRAPH_PATH)

# -------------------------------------------------------------------
# Summary Section
# -------------------------------------------------------------------
st.header("📈 System Summary")

col1, col2, col3 = st.columns(3)
col1.metric("AUC-ROC", f"{metrics['auc_roc']:.3f}")
col2.metric("Explanation Coverage", f"{metrics['explanation_coverage']*100:.1f}%")
col3.metric("Fairness (Δ Demographic Parity)", f"{metrics['fairness']['value']:.4f}")

col4, col5, col6 = st.columns(3)
col4.metric("Blockchain Write Latency", f"{metrics['blockchain_latency_ms_avg']:.2f} ms")
col5.metric("Traceability Score", f"{metrics['traceability_score']*100:.1f}%")
col6.metric("Decisions Recorded", f"{metrics['decisions_recorded']}")

st.divider()

# -------------------------------------------------------------------
# Blockchain Records Table
# -------------------------------------------------------------------
st.header("🔗 Blockchain Decision Log")

records = []
for b in chain_data:
    if b["data"].get("type") == "genesis":
        continue
    d = b["data"]
    rec = {
        "Decision ID": d.get("decision_id"),
        "User ID": d.get("user_id"),
        "Model Version": d.get("model_version"),
        "Show Ad": d.get("show_ad"),
        "Pred Proba": round(d.get("pred_proba", 0), 4),
        "Fairness Metric": d["fairness"]["metric"],
        "Fairness Value": d["fairness"]["value"],
        "Explanation Available": bool(d.get("xai_top3")),
        "Block Hash": b["hash"][:12] + "…",
    }
    records.append(rec)

df_chain = pd.DataFrame(records)
st.dataframe(df_chain, use_container_width=True, height=400)

# -------------------------------------------------------------------
# Explanation Browser
# -------------------------------------------------------------------
st.header("🧠 Explanation Browser (Top-3 SHAP Features)")
decision_ids = [d["data"]["decision_id"] for d in chain_data if "decision_id" in d["data"]]
selected = st.selectbox("Select Decision ID", decision_ids)

sel_record = next((b for b in chain_data if b["data"].get("decision_id") == selected), None)
if sel_record:
    d = sel_record["data"]
    xai = d.get("xai_top3", {})
    if xai:
        shap_df = pd.DataFrame({"Feature": list(xai.keys()), "SHAP Value": list(xai.values())})
        fig = px.bar(shap_df, x="Feature", y="SHAP Value", title=f"Decision {selected} — Top-3 Feature Impact",
                     text_auto=".3f", color="SHAP Value", color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No explanation available for this decision.")
else:
    st.warning("Decision not found.")

st.divider()

# -------------------------------------------------------------------
# Trust Graph Summary
# -------------------------------------------------------------------
st.header("🕸️ Trust Graph Overview")

st.write(f"**Nodes:** {G.number_of_nodes()}  **Edges:** {G.number_of_edges()}")
degree_stats = pd.DataFrame({"Degree": [d for _, d in G.degree()]})
fig2 = px.histogram(degree_stats, x="Degree", nbins=20, title="Node Degree Distribution in Trust Graph")
st.plotly_chart(fig2, use_container_width=True)

# -------------------------------------------------------------------
# Optional Transparency Explorer
# -------------------------------------------------------------------
with st.expander("🔍 Explore Raw Blockchain Data"):
    st.json(chain_data[-3:])  # show last few records
