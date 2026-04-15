"""
Annotation Quality Dashboard
==============================
Streamlit dashboard for visualizing annotation quality metrics.

Usage:
    pip install streamlit plotly
    streamlit run dashboard.py
"""

import json
import os

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUTPUT_DIR = "output"

st.set_page_config(
    page_title="Utterance Annotation QA Dashboard",
    page_icon="🏷️",
    layout="wide",
)

st.title("🏷️ Utterance Annotation Quality Dashboard")
st.caption("NLU annotation pipeline — quality metrics, IAA scores, and error analysis")


# ── Load Data ──
@st.cache_data
def load_data():
    ann_path = os.path.join(OUTPUT_DIR, "annotations.csv")
    qa_path = os.path.join(OUTPUT_DIR, "quality_analysis.json")
    utt_path = os.path.join(OUTPUT_DIR, "utterances.json")

    if not os.path.exists(ann_path):
        return None, None, None

    df = pd.read_csv(ann_path)
    qa = json.load(open(qa_path)) if os.path.exists(qa_path) else {}
    utts = json.load(open(utt_path)) if os.path.exists(utt_path) else []
    return df, qa, utts


df, qa, utts = load_data()

if df is None:
    st.error(
        "No data found. Run `python pipeline.py` first to generate annotations."
    )
    st.stop()

# ── Metrics Row ──
st.markdown("---")
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Utterances", qa.get("unique_utterances", "—"))
col2.metric("Total Annotations", qa.get("total_annotations", "—"))
col3.metric("Avg Confidence", qa.get("avg_confidence", "—"))
col4.metric("Ambiguity Rate", f"{qa.get('ambiguity_rate', '—')}%")
col5.metric("Disagreement Rate", f"{qa.get('disagreement_rate', '—')}%")

# ── Intent & Sentiment Distribution ──
st.markdown("---")
left, right = st.columns(2)

with left:
    st.subheader("Intent Distribution")
    intent_dist = qa.get("intent_distribution", {})
    if intent_dist:
        fig = px.bar(
            x=list(intent_dist.keys()),
            y=list(intent_dist.values()),
            labels={"x": "Intent", "y": "Count"},
            color=list(intent_dist.keys()),
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Sentiment Distribution")
    sent_dist = qa.get("sentiment_distribution", {})
    if sent_dist:
        fig = px.pie(
            names=list(sent_dist.keys()),
            values=list(sent_dist.values()),
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

# ── Inter-Annotator Agreement ──
st.markdown("---")
st.subheader("Inter-Annotator Agreement (IAA)")

iaa = qa.get("inter_annotator_agreement", {})
if iaa:
    iaa_col1, iaa_col2 = st.columns(2)

    with iaa_col1:
        # Kappa scores table
        kappa_data = []
        for key, val in iaa.items():
            if "kappa" in key and "interpretation" not in key and "avg" not in key:
                parts = key.split("_")
                field = parts[0]
                pair = "_".join(parts[1:-1])
                kappa_data.append({
                    "Field": field.replace("_", " ").title(),
                    "Pair": pair.replace("_", " "),
                    "Kappa": val,
                })

        if kappa_data:
            kappa_df = pd.DataFrame(kappa_data)
            fig = px.bar(
                kappa_df, x="Pair", y="Kappa", color="Field",
                barmode="group", title="Cohen's Kappa by Annotator Pair",
                color_discrete_sequence=["#2196F3", "#FF9800"],
            )
            fig.add_hline(y=0.6, line_dash="dash", line_color="green",
                          annotation_text="Substantial agreement")
            fig.add_hline(y=0.4, line_dash="dash", line_color="orange",
                          annotation_text="Moderate agreement")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

    with iaa_col2:
        # Summary metrics
        st.markdown("#### Agreement Summary")
        summary_items = {k: v for k, v in iaa.items() if "avg" in k or "interpretation" in k}
        for key, val in summary_items.items():
            clean = key.replace("_", " ").title()
            st.markdown(f"**{clean}:** `{val}`")

        # Interpretation guide
        st.markdown("#### Kappa Interpretation Guide")
        guide = pd.DataFrame({
            "Range": ["< 0", "0–0.20", "0.20–0.40", "0.40–0.60", "0.60–0.80", "0.80–1.0"],
            "Interpretation": ["Poor", "Slight", "Fair", "Moderate", "Substantial", "Almost Perfect"],
        })
        st.dataframe(guide, hide_index=True)

# ── Domain Quality ──
st.markdown("---")
st.subheader("Domain-Level Quality")

domain_q = qa.get("domain_quality", {})
if domain_q:
    dq_df = pd.DataFrame([
        {"Domain": d, **v} for d, v in domain_q.items()
    ])

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Avg Confidence by Domain", "Ambiguity Rate by Domain"),
    )

    if "avg_confidence" in dq_df.columns:
        fig.add_trace(go.Bar(
            x=dq_df["Domain"], y=dq_df["avg_confidence"],
            name="Confidence", marker_color="#4CAF50",
        ), row=1, col=1)

    if "ambiguity_rate" in dq_df.columns:
        fig.add_trace(go.Bar(
            x=dq_df["Domain"], y=dq_df["ambiguity_rate"],
            name="Ambiguity %", marker_color="#FF5722",
        ), row=1, col=2)

    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ── Error Trends ──
st.markdown("---")
st.subheader("Error Trends & Flagged Annotations")

error_trends = qa.get("error_trends", [])
if error_trends:
    tab1, tab2 = st.tabs(["Intent Disagreements", "Low Confidence"])

    with tab1:
        disagreements = [e for e in error_trends if e["issue"] == "intent_disagreement"]
        if disagreements:
            for i, e in enumerate(disagreements[:15]):
                severity_color = "🔴" if e["severity"] == "high" else "🟡"
                with st.expander(
                    f"{severity_color} \"{e['utterance'][:80]}...\"" if len(e['utterance']) > 80
                    else f"{severity_color} \"{e['utterance']}\""
                ):
                    st.markdown(f"**Conflicting intents:** {', '.join(e['conflicting_intents'])}")
                    st.markdown(f"**Severity:** {e['severity']}")
        else:
            st.success("No intent disagreements found!")

    with tab2:
        low_conf = [e for e in error_trends if e["issue"] == "low_confidence"]
        if low_conf:
            lc_df = pd.DataFrame(low_conf)
            st.dataframe(
                lc_df[["utterance", "annotator", "confidence", "severity"]],
                hide_index=True,
            )
        else:
            st.success("No low-confidence annotations found!")

# ── Raw Data Explorer ──
st.markdown("---")
st.subheader("Data Explorer")

with st.expander("Browse raw annotations"):
    domain_filter = st.multiselect(
        "Filter by domain", df["source_domain"].unique().tolist(),
        default=df["source_domain"].unique().tolist(),
    )
    filtered = df[df["source_domain"].isin(domain_filter)]
    st.dataframe(filtered, height=400)

    st.download_button(
        "Download filtered CSV",
        filtered.to_csv(index=False),
        "filtered_annotations.csv",
        "text/csv",
    )

# ── Footer ──
st.markdown("---")
st.caption("Built with OpenAI API + Streamlit | NLU Annotation Quality Pipeline")
