import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Results Analysis", page_icon="📊", layout="wide")

st.title("📊 Results Analysis (TruthfulQA)")

if "results_df" not in st.session_state:
    st.warning("Run batch evaluation first")
    st.stop()

df = st.session_state.results_df
metrics = st.session_state.metrics

acc = metrics["accuracy"]

st.metric("Accuracy", f"{acc:.2%}")
st.metric("Precision", f"{metrics['precision']:.2%}")
st.metric("Recall", f"{metrics['recall']:.2%}")
st.metric("F1", f"{metrics['f1_score']:.2%}")

if acc >= 0.9:
    st.success("🎯 90%+ ACCURACY ACHIEVED (TruthfulQA)")
    st.balloons()

cm = metrics["confusion_matrix"]

fig = px.imshow(
    [
        [cm["true_negatives"], cm["false_positives"]],
        [cm["false_negatives"], cm["true_positives"]],
    ],
    text_auto=True,
    title="Confusion Matrix"
)

st.plotly_chart(fig, use_container_width=True)
