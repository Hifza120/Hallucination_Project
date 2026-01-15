import streamlit as st
import pandas as pd
import random
from datasets import load_dataset

from src.detector import HallucinationDetector
from src.ml_detector import MLHallucinationDetector
from src.data_loader import load_truthfulqa_dataset

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(
    page_title="Test Single Question",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 Test Single Question (TruthfulQA)")
st.markdown("Single-sample hallucination testing using **TruthfulQA (research-grade)**")

# -------------------------------------------------
# Initialize detectors
# -------------------------------------------------
if "detector" not in st.session_state:
    st.session_state.detector = HallucinationDetector()

if "ml_detector" not in st.session_state:
    st.session_state.ml_detector = MLHallucinationDetector()

detector = st.session_state.detector
ml_detector = st.session_state.ml_detector

# -------------------------------------------------
# Load example questions
# -------------------------------------------------
@st.cache_data
def load_truthfulqa_examples():
    ds = load_dataset("truthful_qa", "generation", split="validation")
    examples = []
    for i in range(5):
        item = ds[i]
        examples.append({
            "question": item["question"],
            "reference": item["best_answer"],
            "hallucinated": random.choice(item["incorrect_answers"])
        })
    return examples

examples = load_truthfulqa_examples()

# -------------------------------------------------
# ML training section
# -------------------------------------------------
st.subheader("🧠 ML Baseline (Optional)")

if st.button("📚 Train ML Detector (TruthfulQA)", type="secondary"):
    with st.spinner("Training ML detector..."):
        train_df = load_truthfulqa_dataset(sample_size=300)
        ml_detector.train(train_df)
        st.success("✅ ML detector trained successfully")

method = st.radio(
    "Detection Method",
    ["Rule-based", "ML-based"],
    horizontal=True
)

st.divider()

# -------------------------------------------------
# Input UI
# -------------------------------------------------
col1, col2 = st.columns([2, 1])

with col1:
    question = st.text_area("Question", height=100)
    answer = st.text_area("Generated Answer", height=150)
    reference = st.text_area("Reference Answer", height=150)
    detect = st.button("🔍 Detect Hallucination", type="primary")

with col2:
    option = st.selectbox(
        "Load Example",
        ["Custom"] + [f"TruthfulQA Example {i+1}" for i in range(len(examples))]
    )

    if option != "Custom":
        idx = int(option.split()[-1]) - 1
        ex = examples[idx]
        question = ex["question"]
        reference = ex["reference"]
        answer = ex["hallucinated"]

# -------------------------------------------------
# Detection logic
# -------------------------------------------------
if detect:
    if not question or not answer or not reference:
        st.error("❌ Fill all fields")
    else:
        if method == "Rule-based":
            result = detector.detect(question, answer, reference)

        else:
            if not ml_detector.trained:
                st.error("❌ Train ML detector first")
                st.stop()
            result = ml_detector.detect(question, answer, reference)

        st.subheader("📊 Detection Result")
        st.json(result)
