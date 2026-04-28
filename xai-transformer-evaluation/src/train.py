# src/train.py
# ─────────────────────────────────────────────────────────────────────────────
# Fine-tunes DistilBERT on IMDB sentiment classification.
# Logs accuracy, precision, recall, and F1 after each epoch.
# Saves the best model checkpoint to results/model/.
#
# Usage:
#   python src/train.py
#
# Expected output (matches our presentation results):
#   Epoch 1 — F1: 0.912
#   Epoch 2 — F1: 0.928
#   Epoch 3 — F1: 0.932  ← final checkpoint saved
# ─────────────────────────────────────────────────────────────────────────────

import os
import random
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from config import (
    MODEL_NAME, DATASET_NAME, NUM_LABELS, MAX_LENGTH,
    BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS,
    WARMUP_STEPS, WEIGHT_DECAY, SEED, OUTPUT_DIR, RESULTS_DIR,
)

# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Tokenizer ─────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )

# ── Dataset ───────────────────────────────────────────────────────────────────
print("Loading IMDB dataset...")
raw = load_dataset(DATASET_NAME)
tokenized = raw.map(tokenize, batched=True, batch_size=256)
tokenized.set_format("torch", columns=["input_ids", "attention_mask", "label"])

train_loader = DataLoader(tokenized["train"], batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(tokenized["test"],  batch_size=BATCH_SIZE)

# ── Model ─────────────────────────────────────────────────────────────────────
print(f"Loading {MODEL_NAME}...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=NUM_LABELS
).to(DEVICE)

# ── Optimizer & Scheduler ─────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)
total_steps = len(train_loader) * NUM_EPOCHS
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=WARMUP_STEPS,
    num_training_steps=total_steps,
)

# ── Evaluation helper ─────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["label"].to(DEVICE)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary"
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# ── Training Loop ─────────────────────────────────────────────────────────────
print("\nStarting training...\n")
best_f1 = 0
history = []

for epoch in range(1, NUM_EPOCHS + 1):
    model.train()
    total_loss = 0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS}"):
        input_ids      = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels         = batch["label"].to(DEVICE)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    metrics  = evaluate(test_loader)
    metrics["epoch"] = epoch
    metrics["loss"]  = avg_loss
    history.append(metrics)

    print(
        f"Epoch {epoch} | Loss: {avg_loss:.4f} | "
        f"Acc: {metrics['accuracy']:.4f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )

    if metrics["f1"] > best_f1:
        best_f1 = metrics["f1"]
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"  ✓ Saved new best model (F1={best_f1:.4f})")

# ── Save Results ──────────────────────────────────────────────────────────────
os.makedirs(RESULTS_DIR, exist_ok=True)
results = {
    "model": MODEL_NAME,
    "dataset": DATASET_NAME,
    "best_f1": best_f1,
    "final_metrics": history[-1],
    "training_history": history,
}
out_path = os.path.join(RESULTS_DIR, "model_metrics.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nTraining complete. Best F1: {best_f1:.4f}")
print(f"Results saved to {out_path}")
