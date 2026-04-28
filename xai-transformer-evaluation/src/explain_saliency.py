# src/explain_saliency.py
# ─────────────────────────────────────────────────────────────────────────────
# Gradient Saliency explanation for DistilBERT.
#
# Computes the L2 norm of the gradient of the predicted class logit
# with respect to the input token embeddings. This is the simplest
# gradient-based method — it requires only a single backward pass.
#
# Speed: ~0.05s per sample (fastest method in our evaluation).
# Limitation: Can be noisy for saturated activations (vanishing gradients).
#
# Usage:
#   python src/explain_saliency.py
# ─────────────────────────────────────────────────────────────────────────────

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, LABEL_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
model.eval()


def get_saliency_attributions(text: str):
    """
    Compute gradient saliency token attributions.

    Returns:
        tokens (list[str])          — WordPiece tokens
        attributions (np.ndarray)   — per-token L2 gradient norms
        prediction (str)            — predicted label
        confidence (float)          — prediction confidence
    """
    enc = tokenizer(
        text,
        return_tensors="pt",
        max_length=MAX_LENGTH,
        truncation=True,
        padding="max_length",
    )
    input_ids      = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    # Get embeddings with gradient tracking
    embedding_layer  = model.distilbert.embeddings
    input_embeddings = embedding_layer(input_ids)
    input_embeddings.retain_grad()

    # Forward pass
    outputs    = model(inputs_embeds=input_embeddings, attention_mask=attention_mask)
    logits     = outputs.logits
    probs      = torch.softmax(logits, dim=-1)
    pred_class = int(torch.argmax(probs, dim=-1))
    confidence = float(probs[0, pred_class])

    # Backward pass w.r.t. predicted class
    model.zero_grad()
    logits[0, pred_class].backward()

    # L2 norm of gradient over embedding dimension
    grad = input_embeddings.grad.squeeze(0).detach().cpu().numpy()  # (seq_len, hidden)
    saliency = np.linalg.norm(grad, axis=-1)  # (seq_len,)

    seq_len  = int(attention_mask.sum())
    saliency = saliency[:seq_len]
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-9)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0][:seq_len].tolist())
    return tokens, saliency, LABEL_NAMES[pred_class], confidence


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This film was an absolute masterpiece. The acting left me breathless."
    tokens, scores, label, conf = get_saliency_attributions(sample)

    print(f"\nPrediction : {label} ({conf:.1%} confidence)")
    print(f"Method     : Gradient Saliency (single backward pass)\n")
    print(f"{'Token':<20} {'Saliency':>12}")
    print("-" * 34)
    for tok, score in sorted(zip(tokens, scores), key=lambda x: -x[1]):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        bar = "█" * int(score * 20)
        print(f"{tok:<20} {score:>8.4f}  {bar}")
