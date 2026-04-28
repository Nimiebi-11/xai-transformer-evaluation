# src/explain_lime.py
# ─────────────────────────────────────────────────────────────────────────────
# LIME explanation for DistilBERT predictions.
#
# LIME fits a local linear surrogate model around a specific input by:
#   1. Generating N_SAMPLES_LIME perturbed versions (random token masking)
#   2. Getting model predictions on all perturbed inputs
#   3. Fitting a weighted linear regression to approximate local behaviour
#
# The linear regression coefficients become the token importance scores.
#
# Known limitation: LIME operates at word level while DistilBERT uses
# WordPiece subword tokens. We handle this with a word-to-subword
# aggregation layer (words are masked as whole units).
#
# Usage:
#   python src/explain_lime.py
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, N_SAMPLES_LIME, LABEL_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
model.eval()

# LIME class names must match our label mapping
CLASS_NAMES = ["Negative", "Positive"]

# ── Prediction function ───────────────────────────────────────────────────────
def predict_proba(texts):
    """
    texts: list of strings (some words zeroed by LIME's perturbation)
    Returns: np.ndarray of shape (n_samples, 2)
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


def get_lime_attributions(text: str):
    """
    Compute LIME token attributions for a given text.

    Returns:
        words (list[str])           — space-tokenised words
        scores (np.ndarray)         — per-word importance for predicted class
        prediction (str)            — predicted label
        confidence (float)          — prediction confidence
    """
    explainer = LimeTextExplainer(class_names=CLASS_NAMES)

    explanation = explainer.explain_instance(
        text,
        predict_proba,
        num_features=len(text.split()),
        num_samples=N_SAMPLES_LIME,
    )

    # Get base prediction
    base_probs = predict_proba([text])[0]
    pred_class = int(np.argmax(base_probs))
    confidence = float(base_probs[pred_class])

    # Map LIME output to word order
    word_score_map = dict(explanation.as_list(label=pred_class))
    words          = text.split()
    scores         = np.array([abs(word_score_map.get(w, 0.0)) for w in words])

    # Normalise
    if scores.max() > 0:
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    return words, scores, LABEL_NAMES[pred_class], confidence


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This film was an absolute masterpiece. The acting left me breathless."
    words, scores, label, conf = get_lime_attributions(sample)

    print(f"\nPrediction : {label} ({conf:.1%} confidence)")
    print(f"Method     : LIME ({N_SAMPLES_LIME} perturbation samples)\n")
    print(f"{'Word':<20} {'Importance':>12}")
    print("-" * 34)
    for word, score in sorted(zip(words, scores), key=lambda x: -x[1]):
        bar = "█" * int(score * 20)
        print(f"{word:<20} {score:>8.4f}  {bar}")
