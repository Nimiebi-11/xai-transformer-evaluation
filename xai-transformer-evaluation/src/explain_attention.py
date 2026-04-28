# src/explain_attention.py
# ─────────────────────────────────────────────────────────────────────────────
# Attention-based explanation for DistilBERT.
#
# Extracts attention weights from all 6 transformer layers and 12 heads,
# then aggregates by taking the mean attention from the [CLS] token
# to all other tokens across all heads and layers.
#
# Important: Jain & Wallace (2019) demonstrated that attention weights
# are not faithful explanations of model decisions. We include this method
# for comparison purposes to empirically confirm this finding.
#
# Usage:
#   python src/explain_attention.py
# ─────────────────────────────────────────────────────────────────────────────

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import MODEL_NAME, OUTPUT_DIR, MAX_LENGTH, LABEL_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(OUTPUT_DIR)
model     = AutoModelForSequenceClassification.from_pretrained(OUTPUT_DIR).to(DEVICE)
model.eval()


def get_attention_attributions(text: str):
    """
    Compute attention-based token attributions.

    Aggregation: mean CLS-row attention across all layers and heads.

    Returns:
        tokens (list[str])          — WordPiece tokens
        attributions (np.ndarray)   — per-token importance scores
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

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )

    logits     = outputs.logits
    probs      = torch.softmax(logits, dim=-1)
    pred_class = int(torch.argmax(probs, dim=-1))
    confidence = float(probs[0, pred_class])

    # attentions: tuple of (1, n_heads, seq_len, seq_len) per layer
    # Stack → (n_layers, n_heads, seq_len, seq_len), then average
    all_attentions = torch.stack(outputs.attentions, dim=0)  # (6, 1, 12, 256, 256)
    all_attentions = all_attentions.squeeze(1)               # (6, 12, 256, 256)
    # Mean over layers and heads, take CLS row (index 0)
    avg_attention = all_attentions.mean(dim=(0, 1))          # (256, 256)
    cls_attention = avg_attention[0].cpu().numpy()           # (256,)

    seq_len    = int(attention_mask.sum())
    cls_attention = cls_attention[:seq_len]
    cls_attention = (cls_attention - cls_attention.min()) / (
        cls_attention.max() - cls_attention.min() + 1e-9
    )

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0][:seq_len].tolist())
    return tokens, cls_attention, LABEL_NAMES[pred_class], confidence


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = "This film was an absolute masterpiece. The acting left me breathless."
    tokens, scores, label, conf = get_attention_attributions(sample)

    print(f"\nPrediction : {label} ({conf:.1%} confidence)")
    print(f"Method     : Attention Visualization (mean CLS across 6 layers × 12 heads)\n")
    print(f"{'Token':<20} {'Attention':>12}")
    print("-" * 34)
    for tok, score in sorted(zip(tokens, scores), key=lambda x: -x[1]):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        bar = "█" * int(score * 20)
        print(f"{tok:<20} {score:>8.4f}  {bar}")
