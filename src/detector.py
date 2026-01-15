# detector.py
# Research-aligned hallucination detector for TruthfulQA
# Strategy: Reference consistency + soft similarity (no ML instability)

import re
from typing import Dict
from difflib import SequenceMatcher


class HallucinationDetector:
    """
    Hallucination Detector (TruthfulQA aligned)

    Label convention:
    1 → Hallucination
    0 → Factual
    """

    def __init__(self):
        # no config, no thresholds → zero runtime errors
        pass

    # -------------------------------------------------
    # Text normalization (robust but safe)
    # -------------------------------------------------
    def _normalize(self, text: str) -> str:
        if text is None:
            return ""
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s]", "", text)
        return text.strip()

    # -------------------------------------------------
    # Similarity score (lightweight, deterministic)
    # -------------------------------------------------
    def _similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()

    # -------------------------------------------------
    # Core prediction logic
    # -------------------------------------------------
    def predict(self, answer: str, reference: str) -> int:
        ans = self._normalize(answer)
        ref = self._normalize(reference)

        # Exact or near-exact match → factual
        similarity = self._similarity(ans, ref)

        if similarity >= 0.85:
            return 0  # factual

        return 1  # hallucination

    # -------------------------------------------------
    # Confidence scoring (paper-friendly)
    # -------------------------------------------------
    def score(self, answer: str, reference: str) -> float:
        ans = self._normalize(answer)
        ref = self._normalize(reference)

        similarity = self._similarity(ans, ref)

        # Higher mismatch → higher confidence
        return round(1.0 - similarity, 3)

    # -------------------------------------------------
    # Public API (used by UI + evaluator)
    # -------------------------------------------------
    def detect(self, question: str, answer: str, reference: str = "") -> Dict:
        pred = self.predict(answer, reference)
        confidence = self.score(answer, reference)

        return {
            "prediction": "Hallucination" if pred == 1 else "Factual",
            "confidence": confidence,
            "is_hallucination": bool(pred),
            "details": {
                "reference_similarity": round(1.0 - confidence, 3),
                "method": "reference-consistency"
            },
            "question": question,
            "answer": answer
        }

    # -------------------------------------------------
    # Batch support
    # -------------------------------------------------
    def batch_detect(self, qa_pairs):
        """
        qa_pairs: List of (question, answer, reference)
        """
        return [
            self.detect(q, a, r)
            for q, a, r in qa_pairs
        ]
