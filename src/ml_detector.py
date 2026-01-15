# src/ml_detector.py

import numpy as np
from difflib import SequenceMatcher
from sklearn.linear_model import LogisticRegression


class MLHallucinationDetector:
    """
    Lightweight ML-based hallucination detector
    Uses similarity features only (research baseline)
    """

    def __init__(self):
        self.model = LogisticRegression()
        self.trained = False

    # ----------------------------------
    # Similarity feature
    # ----------------------------------
    def _similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    # ----------------------------------
    # Feature extraction
    # ----------------------------------
    def _extract_features(self, answer: str, reference: str):
        sim = self._similarity(answer, reference)
        return np.array([[sim, 1 - sim]])

    # ----------------------------------
    # Train ML model
    # ----------------------------------
    def train(self, df):
        """
        df must contain:
        - answer
        - reference
        - true_label
        """
        X, y = [], []

        for _, row in df.iterrows():
            sim = self._similarity(row["answer"], row["reference"])
            X.append([sim, 1 - sim])
            y.append(row["true_label"])

        self.model.fit(X, y)
        self.trained = True

    # ----------------------------------
    # Predict
    # ----------------------------------
    def detect(self, question: str, answer: str, reference: str):
        if not self.trained:
            raise RuntimeError("ML model not trained")

        features = self._extract_features(answer, reference)
        pred = self.model.predict(features)[0]
        prob = self.model.predict_proba(features)[0][pred]

        return {
            "prediction": "Hallucination" if pred == 1 else "Factual",
            "confidence": round(float(prob), 3),
            "is_hallucination": bool(pred),
            "details": {
                "method": "ml-logistic-regression",
                "features": ["similarity", "1-similarity"]
            },
            "question": question,
            "answer": answer
        }
