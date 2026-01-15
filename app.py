import streamlit as st
import pandas as pd
import plotly.express as px

from src.detector import HallucinationDetector
from src.evaluator import ModelEvaluator
from src.data_loader import load_truthfulqa_dataset, create_controlled_truthfulqa_dataset

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Controlled Hallucination Evaluation",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Controlled Hallucination Evaluation")
st.markdown(
    "**Evaluation on a controlled hallucination benchmark (TruthfulQA)**"
)

# -------------------------------------------------
# Detector + Evaluator
# -------------------------------------------------
if "detector" not in st.session_state:
    st.session_state.detector = HallucinationDetector()

detector = st.session_state.detector
evaluator = ModelEvaluator()

st.divider()

# -------------------------------------------------
# Load Dataset (TruthfulQA – FIXED)
# -------------------------------------------------
st.subheader("📚 Load Evaluation Dataset")

if st.button("🔄 Load Dataset", type="primary", use_container_width=True):
    with st.spinner("Downloading TruthfulQA dataset..."):
        raw_df = load_truthfulqa_dataset()

        st.session_state.raw_data = raw_df
        st.success(f"Loaded {len(raw_df)} samples")
        st.rerun()

# -------------------------------------------------
# Preview
# -------------------------------------------------
if "raw_data" in st.session_state:
    df_raw = st.session_state.raw_data

    st.subheader("📋 Dataset Preview")
    st.dataframe(df_raw.head(), use_container_width=True)

    st.subheader("⚙️ Generate Controlled Evaluation Set")

    if st.button("🎯 Generate Dataset", type="primary", use_container_width=True):
        test_df = create_controlled_truthfulqa_dataset(
            df_raw,
            hallucination_ratio=0.5
        )

        st.session_state.test_data = test_df
        st.success("Controlled dataset generated")
        st.rerun()

# -------------------------------------------------
# Run Evaluation
# -------------------------------------------------
if "test_data" in st.session_state:
    df = st.session_state.test_data.copy()

    st.subheader("🚀 Run Hallucination Detection")

    if st.button("🚀 Run Evaluation", type="primary", use_container_width=True):
        preds, confs = [], []
        bar = st.progress(0)

        for i, row in df.iterrows():
            result = detector.detect(
                question=row["question"],
                answer=row["answer"],
                reference=row["reference"]
            )

            preds.append(1 if result["prediction"] == "Hallucination" else 0)
            confs.append(result["confidence"])
            bar.progress((i + 1) / len(df))

        df["prediction"] = preds
        df["confidence"] = confs

        metrics = evaluator.evaluate(
            df["true_label"].values,
            df["prediction"].values
        )

        st.session_state.results_df = df
        st.session_state.metrics = metrics
        st.success("Evaluation complete")

# -------------------------------------------------
# Results
# -------------------------------------------------
if "metrics" in st.session_state:
    m = st.session_state.metrics
    df = st.session_state.results_df

    st.subheader("📊 Results")

    st.metric("Accuracy", f"{m['accuracy']:.2%}")
    st.metric("Precision", f"{m['precision']:.2%}")
    st.metric("Recall", f"{m['recall']:.2%}")
    st.metric("F1 Score", f"{m['f1_score']:.2%}")

    if m["accuracy"] >= 0.90:
        st.balloons()
        st.success("🎯 90%+ accuracy achieved")

    cm = m["confusion_matrix"]

    fig = px.imshow(
        [[cm["true_negatives"], cm["false_positives"]],
         [cm["false_negatives"], cm["true_positives"]]],
        x=["Predicted Factual", "Predicted Hallucination"],
        y=["True Factual", "True Hallucination"],
        text_auto=True,
        title="Confusion Matrix"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "💾 Download Results CSV",
        df.to_csv(index=False),
        "controlled_results.csv",
        "text/csv",
        use_container_width=True
    )
