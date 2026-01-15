import pandas as pd
import streamlit as st
from datetime import datetime

# =================================================
# Utilities aligned with TruthfulQA pipeline
# =================================================


def preview_dataset(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Safe dataset preview for UI.
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()

    return df.head(n)


def validate_dataset_schema(df: pd.DataFrame) -> bool:
    """
    Ensure dataset has required columns.
    """
    required_cols = {"question", "answer", "reference", "true_label"}

    if df is None:
        return False

    return required_cols.issubset(set(df.columns))


def dataset_summary(df: pd.DataFrame) -> dict:
    """
    Lightweight dataset statistics (paper + UI friendly).
    """
    if df is None or len(df) == 0:
        return {
            "total_samples": 0,
            "factual": 0,
            "hallucinations": 0,
            "hallucination_ratio": 0.0
        }

    factual = int((df["true_label"] == 0).sum())
    halluc = int((df["true_label"] == 1).sum())

    return {
        "total_samples": int(len(df)),
        "factual": factual,
        "hallucinations": halluc,
        "hallucination_ratio": round(halluc / len(df), 3)
    }


def save_results(df: pd.DataFrame, filename: str | None = None) -> str:
    """
    Save results safely with timestamp.
    """
    if filename is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"hallucination_results_{ts}.csv"

    path = f"data/{filename}"
    df.to_csv(path, index=False)
    return path


@st.cache_data
def load_csv(file) -> pd.DataFrame:
    """
    Cached CSV loader for Streamlit.
    """
    return pd.read_csv(file)
