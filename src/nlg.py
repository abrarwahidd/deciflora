"""
Natural Language Generation (NLG) module for crop recommendation explanations.

Translates the model's SHAP-based reasoning into human-readable,
farmer-friendly text, mirroring the NLG logic from the research notebook.
"""

import numpy as np


def generate_nlg(
    feature_dict,
    label,
    probability,
    shap_vals,
    feature_order=None,
):
    """
    Build a natural-language explanation of the recommendation.

    Args:
        feature_dict (dict): Original (unscaled) input feature values.
        label (str): Predicted crop label.
        probability (float): Confidence of the predicted class (0..1).
        shap_vals (np.ndarray): SHAP values for the predicted class (per feature).
        feature_order (list, optional): Ordered feature names. Defaults to the
            standard N, P, K, temperature, humidity, ph, rainfall order.

    Returns:
        dict: {
            "recommendation_title": str,
            "supporting": list[str],
            "warnings": list[str],
            "text": str  # combined paragraph
        }
    """
    if feature_order is None:
        feature_order = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

    # Pair each feature name with its original value and SHAP value
    rows = [
        {"feature": name, "original": float(feature_dict[name]), "shap": float(value)}
        for name, value in zip(feature_order, shap_vals)
    ]
    rows.sort(key=lambda r: r["shap"], reverse=True)

    # Confidence-based recommendation headline
    prob_pct = probability * 100.0
    if prob_pct >= 80:
        recommendation_title = (
            f"The system **highly recommends** planting '{label.capitalize()}' on this "
            f"land, with a high confidence level of **{prob_pct:.2f}%**."
        )
    else:
        recommendation_title = (
            f"The system recommends '{label}' with a medium confidence level of "
            f"**{prob_pct:.2f}%**."
        )

    # Top supporting factors (positive SHAP values)
    supporting = []
    for r in rows:
        if r["shap"] > 0:
            supporting.append(
                f"Factor '{r['feature']}' with an actual value of {r['original']:.2f} is "
                f"very ideal and strongly drives the probability of this plant's success."
            )
        if len(supporting) == 2:
            break

    # Warning factors (negative SHAP values, strongest first)
    warnings = []
    for r in rows:
        if r["shap"] < 0:
            warnings.append(
                f"Factor '{r['feature']}' is currently at {r['original']:.2f}. Keep an "
                f"eye on this metric because its value could potentially hinder optimal growth."
            )
        if len(warnings) == 2:
            break

    # Assemble a single readable paragraph
    parts = [recommendation_title]
    if supporting:
        parts.append("**Supporting factors:**\n- " + "\n- ".join(supporting))
    if warnings:
        parts.append("**Agronomic warnings (less-than-ideal factors):**\n- " + "\n- ".join(warnings))

    return {
        "recommendation_title": recommendation_title,
        "supporting": supporting,
        "warnings": warnings,
        "text": "\n\n".join(parts),
    }