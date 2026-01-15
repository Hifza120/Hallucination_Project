import streamlit as st
import pandas as pd
import plotly.express as px

from src.detector import HallucinationDetector
from src.evaluator import ModelEvaluator
from src.data_loader import load_truthfulqa_dataset

st.set_page_config(page_title="Batch Evaluation", page_icon="🎯", layout="wide")

st.title("🎯 Batch Hallucination Evaluation (TruthfulQA)")

if "detector" not in st.session_state:
    st.session_state.detector = HallucinationDetector()

detector = st.session_state.detector
evaluator = ModelEvaluator()

st.divider()

if st.button("📥 Load TruthfulQA Dataset", type="primary", use_container_width=True):
    with st.spinner("Loading TruthfulQA from Hugging Face..."):
        df = load_truthfulqa_dataset(sample_size=1000)
        st.session_state.data = df
        st.success(f"Loaded {len(df)} samples")
        st.rerun()

if "data" in st.session_state:
    df = st.session_state.data.copy()
    st.dataframe(df.head())

    if st.button("🚀 Run Evaluation", type="primary", use_container_width=True):
        preds, confs = [], []

        for _, row in df.iterrows():
            res = detector.detect(
                question=row["question"],
                answer=row["answer"],
                reference=row["reference"]
            )
            preds.append(1 if res["prediction"] == "Hallucination" else 0)
            confs.append(res["confidence"])

        df["prediction"] = preds
        df["confidence"] = confs

        metrics = evaluator.evaluate(df["true_label"], df["prediction"])

        st.session_state.results_df = df
        st.session_state.metrics = metrics
        st.success("Evaluation complete")
