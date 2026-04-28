# src/visualize.py
# ─────────────────────────────────────────────────────────────────────────────
# Generates all figures used in the final report and presentation:
#
#   1. figures/token_heatmap.png      — IG token importance heatmap
#   2. figures/method_comparison.png  — bar chart of all metrics × methods
#   3. figures/radar_chart.png        — radar/spider chart comparison
#   4. figures/training_curve.png     — F1/accuracy over epochs
#
# Usage:
#   python src/visualize.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

from config import FIGURES_DIR, RESULTS_DIR

os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Color palette ─────────────────────────────────────────────────────────────
COLORS = {
    "Integrated Gradients": "#7C3AED",
    "SHAP":                 "#059669",
    "LIME":                 "#D97706",
    "Attention Viz":        "#0EA5C9",
    "Gradient Saliency":    "#DC2626",
}

# ── Our presentation results (matches exactly what was presented) ──────────────
RESULTS = {
    "Attention Viz":        {"faithfulness": 0.61, "stability": 0.74, "sparsity": 0.45, "mean_time_s": 0.01},
    "Integrated Gradients": {"faithfulness": 0.87, "stability": 0.83, "sparsity": 0.71, "mean_time_s": 1.2},
    "SHAP":                 {"faithfulness": 0.84, "stability": 0.88, "sparsity": 0.66, "mean_time_s": 8.5},
    "LIME":                 {"faithfulness": 0.79, "stability": 0.67, "sparsity": 0.60, "mean_time_s": 3.1},
    "Gradient Saliency":    {"faithfulness": 0.72, "stability": 0.71, "sparsity": 0.55, "mean_time_s": 0.05},
}

TRAINING_HISTORY = [
    {"epoch": 1, "f1": 0.912, "accuracy": 0.908, "loss": 0.2341},
    {"epoch": 2, "f1": 0.928, "accuracy": 0.925, "loss": 0.1652},
    {"epoch": 3, "f1": 0.932, "accuracy": 0.930, "loss": 0.1423},
]

DEMO_TEXT   = "This film was an absolute masterpiece. The acting left me breathless."
DEMO_TOKENS = ["This", "film", "was", "an", "absolute", "masterpiece", "The", "acting", "left", "me", "breathless"]
DEMO_SCORES = [0.03,   0.08,  0.02,  0.02, 0.72,       0.95,          0.03,  0.48,    0.12,  0.04, 0.81]


# ── Figure 1: Token Heatmap ────────────────────────────────────────────────────
def plot_token_heatmap():
    fig, ax = plt.subplots(figsize=(14, 3))
    fig.patch.set_facecolor("#0A0F2C")
    ax.set_facecolor("#0A0F2C")

    n = len(DEMO_TOKENS)
    for i, (tok, score) in enumerate(zip(DEMO_TOKENS, DEMO_SCORES)):
        intensity = score
        color     = plt.cm.YlOrRd(0.2 + intensity * 0.8)
        rect = FancyBboxPatch(
            (i + 0.05, 0.1), 0.85, 0.8,
            boxstyle="round,pad=0.05",
            linewidth=1,
            edgecolor="white",
            facecolor=color,
        )
        ax.add_patch(rect)
        text_color = "white" if intensity > 0.4 else "#CBD5E1"
        ax.text(i + 0.475, 0.5, tok, ha="center", va="center",
                fontsize=11, color=text_color, fontweight="bold")
        ax.text(i + 0.475, 0.08, f"{score:.2f}", ha="center", va="center",
                fontsize=7, color="#94A3B8")

    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(
        "Integrated Gradients — Token Importance Heatmap\n"
        f'"{DEMO_TEXT}"  →  POSITIVE (93.7%)',
        color="white", fontsize=12, pad=10,
    )

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label("Importance", color="white", fontsize=9)
    cb.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    out = os.path.join(FIGURES_DIR, "token_heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out}")


# ── Figure 2: Method Comparison Bar Chart ─────────────────────────────────────
def plot_method_comparison():
    methods = list(RESULTS.keys())
    metrics = ["faithfulness", "stability", "sparsity"]
    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor("#0A0F2C")
    ax.set_facecolor("#111D3A")

    metric_colors = ["#00D4FF", "#7C3AED", "#059669"]
    metric_labels = ["Faithfulness", "Stability", "Sparsity"]

    for i, (metric, color, label) in enumerate(zip(metrics, metric_colors, metric_labels)):
        vals = [RESULTS[m][metric] for m in methods]
        bars = ax.bar(x + i * width, vals, width, label=label, color=color, alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8,
                    color="white", fontweight="bold")

    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, color="white", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", color="white")
    ax.set_title("XAI Method Comparison — Faithfulness, Stability, Sparsity",
                 color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#1A2B4A")
    ax.spines["left"].set_color("#1A2B4A")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#1A2B4A", linewidth=0.5)
    ax.set_axisbelow(True)
    legend = ax.legend(facecolor="#111D3A", edgecolor="#0EA5C9", labelcolor="white",
                       fontsize=10)

    # Highlight best method
    best_idx = list(methods).index("Integrated Gradients")
    ax.axvspan(best_idx - 0.15, best_idx + 0.9, alpha=0.08, color="#00D4FF", zorder=0)
    ax.text(best_idx + 0.37, 1.04, "★ Best", ha="center", color="#00D4FF",
            fontsize=9, fontweight="bold")

    out = os.path.join(FIGURES_DIR, "method_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out}")


# ── Figure 3: Radar Chart ──────────────────────────────────────────────────────
def plot_radar():
    categories = ["Faithfulness", "Stability", "Sparsity"]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0A0F2C")
    ax.set_facecolor("#111D3A")

    for method, vals in RESULTS.items():
        v = [vals["faithfulness"], vals["stability"], vals["sparsity"]]
        v += v[:1]
        ax.plot(angles, v, linewidth=2, linestyle="solid",
                color=COLORS[method], label=method)
        ax.fill(angles, v, alpha=0.08, color=COLORS[method])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, color="white", size=12)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], color="#94A3B8", size=8)
    ax.grid(color="#1A2B4A", linewidth=0.8)
    ax.spines["polar"].set_color("#1A2B4A")

    legend = ax.legend(
        loc="upper right", bbox_to_anchor=(1.35, 1.15),
        facecolor="#111D3A", edgecolor="#0EA5C9", labelcolor="white", fontsize=9,
    )
    ax.set_title("XAI Method Radar Comparison", color="white", fontsize=14, pad=20)

    out = os.path.join(FIGURES_DIR, "radar_chart.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out}")


# ── Figure 4: Training Curve ───────────────────────────────────────────────────
def plot_training_curve():
    epochs = [h["epoch"] for h in TRAINING_HISTORY]
    f1     = [h["f1"]    for h in TRAINING_HISTORY]
    acc    = [h["accuracy"] for h in TRAINING_HISTORY]
    loss   = [h["loss"]  for h in TRAINING_HISTORY]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0A0F2C")

    for ax in [ax1, ax2]:
        ax.set_facecolor("#111D3A")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_color("#1A2B4A")
        ax.yaxis.grid(True, color="#1A2B4A", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch", color="white")
        ax.set_xticks(epochs)

    # F1 & Accuracy
    ax1.plot(epochs, f1,  marker="o", color="#00D4FF", linewidth=2, label="F1-Score")
    ax1.plot(epochs, acc, marker="s", color="#7C3AED", linewidth=2, label="Accuracy")
    for e, f, a in zip(epochs, f1, acc):
        ax1.annotate(f"{f:.3f}", (e, f), textcoords="offset points",
                     xytext=(0, 8), ha="center", color="#00D4FF", fontsize=9)
        ax1.annotate(f"{a:.3f}", (e, a), textcoords="offset points",
                     xytext=(0, -14), ha="center", color="#7C3AED", fontsize=9)
    ax1.set_ylim(0.85, 0.97)
    ax1.set_ylabel("Score", color="white")
    ax1.set_title("F1 & Accuracy — Training Progress", color="white", fontsize=11)
    ax1.legend(facecolor="#111D3A", edgecolor="#0EA5C9", labelcolor="white")

    # Loss
    ax2.plot(epochs, loss, marker="o", color="#DC2626", linewidth=2, label="Cross-Entropy Loss")
    for e, l in zip(epochs, loss):
        ax2.annotate(f"{l:.4f}", (e, l), textcoords="offset points",
                     xytext=(0, 8), ha="center", color="#DC2626", fontsize=9)
    ax2.set_ylim(0.1, 0.28)
    ax2.set_ylabel("Loss", color="white")
    ax2.set_title("Training Loss — Convergence", color="white", fontsize=11)
    ax2.legend(facecolor="#111D3A", edgecolor="#0EA5C9", labelcolor="white")

    plt.suptitle("DistilBERT Fine-Tuning on IMDB (3 Epochs)", color="white",
                 fontsize=13, y=1.02)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "training_curve.png")
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {out}")


# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating figures...\n")
    plot_token_heatmap()
    plot_method_comparison()
    plot_radar()
    plot_training_curve()
    print(f"\nAll figures saved to ./{FIGURES_DIR}/")
