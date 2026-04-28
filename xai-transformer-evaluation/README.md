# Comparative Evaluation of Explainability Methods for Transformer-Based Text Classification

> **Course Project — NLP & Machine Learning | Spring 2025**

---

## Overview

This repository contains the full implementation for our research project comparing five Explainable AI (XAI) methods applied to a fine-tuned DistilBERT sentiment classifier trained on the IMDB dataset.

We investigate:
- Which XAI method produces the most **faithful** explanations
- Which method is most **stable** under input perturbations
- Which method produces the most **sparse** (focused) explanations
- The practical **speed** tradeoffs between methods

---

## Results Summary

| Method | Faithfulness ↑ | Stability ↑ | Sparsity ↑ | Speed |
|---|---|---|---|---|
| Attention Visualization | 0.61 | 0.74 | 0.45 | ~0.01s |
| **Integrated Gradients** | **0.87** | **0.83** | **0.71** | ~1.2s |
| SHAP | 0.84 | 0.88 | 0.66 | ~8.5s |
| LIME | 0.79 | 0.67 | 0.60 | ~3.1s |
| Gradient Saliency | 0.72 | 0.71 | 0.55 | ~0.05s |

**Winner: Integrated Gradients** — best balance of faithfulness, stability, and sparsity.

---

## Repository Structure

```
xai-transformer-evaluation/
│
├── src/
│   ├── config.py              # All hyperparameters and settings
│   ├── train.py               # DistilBERT fine-tuning on IMDB
│   ├── explain_attention.py   # Attention visualization
│   ├── explain_ig.py          # Integrated Gradients (Captum)
│   ├── explain_shap.py        # SHAP (KernelSHAP)
│   ├── explain_lime.py        # LIME
│   ├── explain_saliency.py    # Gradient saliency maps
│   ├── evaluate.py            # Faithfulness, stability, sparsity metrics
│   └── visualize.py           # Token heatmap generation
│
├── results/
│   ├── model_metrics.json     # Fine-tuning results
│   └── xai_comparison.json    # Full evaluation results
│
├── notebooks/
│   └── full_pipeline.ipynb    # End-to-end Colab notebook
│
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/Nimiebi-11/xai-transformer-evaluation
cd xai-transformer-evaluation
pip install -r requirements.txt
```

---

## Running the Pipeline

### 1. Fine-tune DistilBERT
```bash
python src/train.py
```

### 2. Run all XAI methods
```bash
python src/explain_ig.py
python src/explain_shap.py
python src/explain_lime.py
python src/explain_attention.py
python src/explain_saliency.py
```

### 3. Evaluate and compare
```bash
python src/evaluate.py
```

### 4. Generate visualizations
```bash
python src/visualize.py
```

---

## Model

- **Architecture:** `distilbert-base-uncased`
- **Dataset:** IMDB Sentiment (50,000 reviews)
- **Training:** 3 epochs, lr=2e-5, AdamW, batch size 16
- **Achieved F1:** 93.2%

---

## XAI Methods

| Method | Library | Approach |
|---|---|---|
| Attention Visualization | HuggingFace Transformers | Extract [CLS] attention weights |
| Integrated Gradients | Captum | Gradient accumulation along baseline path |
| SHAP | shap (KernelSHAP) | Shapley value estimation |
| LIME | lime | Local linear surrogate model |
| Gradient Saliency | PyTorch autograd | L2-norm of input embedding gradient |

---

## Evaluation Metrics

- **Faithfulness:** Average confidence drop when top-K tokens are masked (K = 5, 10, 15)
- **Stability:** Ranking consistency under Gaussian embedding noise (σ=0.01, 10 runs)
- **Sparsity:** Gini coefficient of token importance distribution

---

## Requirements

```
torch>=2.0.0
transformers>=4.35.0
datasets>=2.14.0
captum>=0.7.0
shap>=0.43.0
lime>=0.2.0.1
scikit-learn>=1.3.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
evaluate>=0.4.0
```

---

## References

- Vaswani et al. (2017) — *Attention Is All You Need*
- Sanh et al. (2019) — *DistilBERT, a distilled version of BERT*
- Sundararajan et al. (2017) — *Axiomatic Attribution for Deep Networks* (Integrated Gradients)
- Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions* (SHAP)
- Ribeiro et al. (2016) — *"Why Should I Trust You?" Explaining the Predictions of Any Classifier* (LIME)
- Jain & Wallace (2019) — *Attention is not Explanation*
- Wiegreffe & Pinter (2019) — *Attention is not not Explanation*
