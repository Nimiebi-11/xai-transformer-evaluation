# src/explain_ig.py
# ─────────────────────────────────────────────────────────────────────────────
# Integrated Gradients explanation using Captum.
#
# For each input, computes per-token attribution scores by accumulating
# gradients along a straight-line path from a zero-embedding baseline
# to the actual input embeddings (50 interpolation steps).
#
# Usage:
#   python src/explain_ig.py
# ─────────────────────────────────────────────────────────────────────────────

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import IntegratedGradients
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, N_STEPS_IG, LABEL_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Load fine-tuned model ─────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
model.eval()

# ── Forward function for Captum ───────────────────────────────────────────────
# Captum requires a function that takes embeddings directly (not input_ids),
# because it needs to interpolate in the continuous embedding space.
def forward_func(input_embeddings, attention_mask):
    outputs = model(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
    )
    # Return logits for the predicted class
    return outputs.logits

def get_ig_attributions(text: str):
    """
    Compute Integrated Gradients token attributions for a given text.

    Returns:
        tokens (list[str])          — WordPiece tokens
        attributions (np.ndarray)   — per-token importance scores (summed over embedding dim)
        prediction (str)            — predicted label
        confidence (float)          — prediction confidence (0–1)
    """
    # Tokenize
    encoding = tokenizer(
        text,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
    )
    input_ids      = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    # Get embeddings
    embedding_layer = model.distilbert.embeddings
    input_embeddings = embedding_layer(input_ids).detach().requires_grad_(True)

    # Baseline: zero embeddings
    baseline_embeddings = torch.zeros_like(input_embeddings)

    # Predict
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    probs      = torch.softmax(logits, dim=-1)
    pred_class = int(torch.argmax(probs, dim=-1))
    confidence = float(probs[0, pred_class])

    # Integrated Gradients
    ig = IntegratedGradients(lambda emb: forward_func(emb, attention_mask))
    attributions, delta = ig.attribute(
        inputs=input_embeddings,
        baselines=baseline_embeddings,
        target=pred_class,
        n_steps=N_STEPS_IG,
        return_convergence_delta=True,
    )

    # Aggregate: L2 norm over embedding dimension, then normalise to [0, 1]
    attr_scores = attributions.squeeze(0).detach().cpu().numpy()
    attr_scores = np.linalg.norm(attr_scores, axis=-1)  # shape: (seq_len,)

    # Only consider non-padding tokens
    seq_len    = int(attention_mask.sum())
    attr_scores = attr_scores[:seq_len]
    attr_scores = (attr_scores - attr_scores.min()) / (attr_scores.max() - attr_scores.min() + 1e-9)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0][:seq_len].tolist())

    return tokens, attr_scores, LABEL_NAMES[pred_class], confidence


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This film was an absolute masterpiece. The acting left me breathless."
    tokens, scores, label, conf = get_ig_attributions(sample)

    print(f"\nPrediction : {label} ({conf:.1%} confidence)")
    print(f"Method     : Integrated Gradients ({N_STEPS_IG} steps)\n")
    print(f"{'Token':<20} {'Attribution':>12}")
    print("-" * 34)
    for tok, score in sorted(zip(tokens, scores), key=lambda x: -x[1]):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        bar = "█" * int(score * 20)
        print(f"{tok:<20} {score:>8.4f}  {bar}")
