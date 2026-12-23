def get_risk_tier(fake_prob: float, threshold: float = 0.50) -> dict:
    """Single source of truth for deepfake risk classification."""
    if fake_prob >= max(threshold, 0.75):
        return {
            "label": "High Risk (Manipulated)",
            "level": "high",
            "color": "#ef4444",
            "verdict": "FAKE",
        }
    elif fake_prob >= min(threshold, 0.45):
        return {
            "label": "Suspicious / Borderline",
            "level": "medium",
            "color": "#f59e0b",
            "verdict": "FAKE" if fake_prob >= threshold else "REAL (Uncertain)",
        }
    return {
        "label": "Low Risk (Authentic)",
        "level": "low",
        "color": "#22c55e",
        "verdict": "REAL",
    }