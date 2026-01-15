# src/data_loader.py
import pandas as pd
import random
from datasets import load_dataset

# -------------------------------------------------
# MMLU RAW LOADER (ONLINE)
# -------------------------------------------------
# TRUTHFULQA LOADER (ONLINE) ✅ FIX
def load_truthfulqa_dataset(
    split="validation",
    max_samples=None,
    sample_size=None
):
    """
    Load TruthfulQA dataset from Hugging Face.
    Accepts BOTH:
      - sample_size (used by UI/pages)
      - max_samples (internal)
    """

    # resolve sample size safely
    if sample_size is not None:
        max_samples = sample_size
    if max_samples is None:
        max_samples = 500

    dataset = load_dataset("truthfulqa/truthful_qa", "generation", split=split)

    rows = []

    for i, item in enumerate(dataset):
        if i >= max_samples:
            break

        question = item["question"]
        correct_answers = item["correct_answers"]
        incorrect_answers = item["incorrect_answers"]

        # factual
        rows.append({
            "question": question,
            "answer": correct_answers[0],
            "reference": correct_answers[0],
            "true_label": 0
        })

        # hallucinated
        rows.append({
            "question": question,
            "answer": incorrect_answers[0],
            "reference": correct_answers[0],
            "true_label": 1
        })

    return pd.DataFrame(rows)

def create_controlled_truthfulqa_dataset(df: pd.DataFrame, hallucination_ratio: float = 0.5):
    """
    Creates a controlled hallucination dataset from TruthfulQA.
    0 = factual
    1 = hallucination
    """

    df = df.copy().reset_index(drop=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    n_total = len(df)
    n_halluc = int(n_total * hallucination_ratio)

    # Labels
    df["true_label"] = 0
    df.loc[:n_halluc - 1, "true_label"] = 1

    # For hallucinations, corrupt the reference
    df.loc[df["true_label"] == 1, "reference"] = "Incorrect or unsupported factual claim."

    return df
