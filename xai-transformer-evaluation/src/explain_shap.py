# src/explain_shap.py
# ─────────────────────────────────────────────────────────────────────────────
# SHAP (KernelSHAP) explanation for DistilBERT predictions.
#
# Uses the model-agnostic KernelSHAP estimator from the `shap` library.
# KernelSHAP samples token coalitions and estimates each token's average
# marginal contribution (Shapley value) to the prediction.
#
# Note: This is the slowest method (~8.5s per sample on T4 GPU) due to
# the 100 background samples required for stable Shapley estimates.
#
# Usage:
#   python src/explain_shap.py
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import torch
import shap
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, N_BACKGROUND_SHAP, LABEL_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
model.eval()

# ── Prediction function (text → probability array) ────────────────────────────
# KernelSHAP needs a function that maps masked token strings to predictions.
def predict_proba(texts):
    """
    texts: list of strings (some tokens replaced with [MASK] by SHAP)
    Returns: np.ndarray of shape (n_samples, n_classes)
    """
    results = []
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
        )
        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"].to(DEVICE),
                attention_mask=enc["attention_mask"].to(DEVICE),
            ).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        results.append(probs)
    return np.array(results)


def get_shap_attributions(text: str):
    """
    Compute KernelSHAP token attributions for a given text.

    Returns:
        words (list[str])           — space-tokenised words
        shap_values (np.ndarray)    — per-word importance for predicted class
        prediction (str)            — predicted label
        confidence (float)          — prediction confidence
    """
    words = text.split()

    # Background: sentences with all tokens masked
    background = [" ".join(["[MASK]"] * len(words))] * N_BACKGROUND_SHAP

    explainer = shap.KernelExplainer(predict_proba, background)
    sv = explainer.shap_values([text], nsamples=N_BACKGROUND_SHAP)

    # sv is list of arrays, one per class; shape per array: (1, n_words)
    base_probs  = predict_proba([text])[0]
    pred_class  = int(np.argmax(base_probs))
    confidence  = float(base_probs[pred_class])
    shap_vals   = sv[pred_class][0]  # (n_words,)

    # Normalise to [0, 1]
    shap_norm = np.abs(shap_vals)
    shap_norm = (shap_norm - shap_norm.min()) / (shap_norm.max() - shap_norm.min() + 1e-9)

    return words, shap_norm, LABEL_NAMES[pred_class], confidence


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This film was an absolute masterpiece. The acting left me breathless."
    words, scores, label, conf = get_shap_attributions(sample)

    print(f"\nPrediction : {label} ({conf:.1%} confidence)")
    print(f"Method     : SHAP / KernelSHAP ({N_BACKGROUND_SHAP} background samples)\n")
    print(f"{'Word':<20} {'SHAP value':>12}")
    print("-" * 34)
    for word, score in sorted(zip(words, scores), key=lambda x: -x[1]):
        bar = "█" * int(score * 20)
        print(f"{word:<20} {score:>8.4f}  {bar}")
