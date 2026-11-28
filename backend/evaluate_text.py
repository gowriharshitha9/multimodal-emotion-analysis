"""
Text Emotion Model Evaluation Script (Fast PyTorch Tensor Batching)

Evaluates SamLowe/roberta-base-go_emotions on the official GoEmotions held-out test set
(google-research-datasets/go_emotions, simplified config, test split: 5,427 samples).

Maps 28 GoEmotions fine-grained categories to the 7 canonical emotions using the project's
exact GO_EMOTIONS_MAPPING in fusion.py.

Generates and saves:
1. text_training/results/classification_report.txt
2. text_training/results/final_metrics.json
3. text_training/results/confusion_matrix.png
4. text_training/results/confusion_matrix_normalized.png
"""

import os
import json
import torch
torch.set_num_threads(os.cpu_count() or 4)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from fusion import (
    normalize_emotion_label,
    CANONICAL_EMOTIONS,
    GO_EMOTIONS_MAPPING
)

MODEL_ID = "SamLowe/roberta-base-go_emotions"
OUTPUT_DIRS = [
    "text_training/results"
]

GO_EMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

def ensure_output_dirs():
    for d in OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)

def evaluate_text_model():
    ensure_output_dirs()

    print("=" * 60, flush=True)
    print("EVALUATING TEXT EMOTION MODEL (roberta-base-go_emotions)", flush=True)
    print("=" * 60, flush=True)

    # 1. Load Model & Tokenizer
    print(f"Loading model & tokenizer: {MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()

    # 2. Load Dataset
    print("Loading GoEmotions test dataset (google-research-datasets/go_emotions)...", flush=True)
    ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")
    print(f"Test samples count: {len(ds)}", flush=True)

    texts = []
    y_true = []

    print("\nPreparing test samples and ground truth labels...", flush=True)
    for sample in ds:
        text = sample["text"]
        label_indices = sample["labels"]

        if not label_indices:
            continue

        primary_go_label = GO_EMOTIONS_LABELS[label_indices[0]]
        gt_label = GO_EMOTIONS_MAPPING.get(primary_go_label, "neutral")

        texts.append(text)
        y_true.append(gt_label)

    print(f"Prepared {len(texts)} samples for fast tensor batching.", flush=True)

    # Fast PyTorch Tensor Batching
    y_pred = []
    batch_size = 128
    print("Running fast batched inference...", flush=True)

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits
            preds = torch.argmax(logits, dim=-1).numpy()

        for p_idx in preds:
            raw_emotion = model.config.id2label[p_idx]
            pred_label = normalize_emotion_label(raw_emotion, modality="text")
            y_pred.append(pred_label)

        if (i + batch_size) % 1280 == 0 or (i + batch_size) >= len(texts):
            print(f"  Processed {min(i + batch_size, len(texts))}/{len(texts)} samples...", flush=True)

    # 3. Compute Metrics
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    report_str = classification_report(
        y_true, y_pred, labels=CANONICAL_EMOTIONS, target_names=CANONICAL_EMOTIONS
    )
    report_dict = classification_report(
        y_true, y_pred, labels=CANONICAL_EMOTIONS, target_names=CANONICAL_EMOTIONS, output_dict=True
    )

    cm = confusion_matrix(y_true, y_pred, labels=CANONICAL_EMOTIONS)
    cm_norm = confusion_matrix(y_true, y_pred, labels=CANONICAL_EMOTIONS, normalize="true")

    print("\n============================================================", flush=True)
    print(f"EXACT MEASURED TEXT TEST ACCURACY: {acc * 100:.2f}%", flush=True)
    print(f"Macro F1 Score   : {macro_f1:.4f}", flush=True)
    print(f"Weighted F1 Score: {weighted_f1:.4f}", flush=True)
    print("============================================================", flush=True)
    print("\nClassification Report:\n", flush=True)
    print(report_str, flush=True)

    # 4. Save Artifacts
    for base_dir in OUTPUT_DIRS:
        os.makedirs(base_dir, exist_ok=True)

        # A. Raw Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CANONICAL_EMOTIONS,
            yticklabels=CANONICAL_EMOTIONS,
            cbar=True
        )
        plt.title("Text Model Confusion Matrix (Counts)\nRows: Actual Labels | Columns: Predicted Labels")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        plt.savefig(os.path.join(base_dir, "confusion_matrix.png"), dpi=300)
        plt.close()

        # B. Normalized Confusion Matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CANONICAL_EMOTIONS,
            yticklabels=CANONICAL_EMOTIONS,
            cbar=True
        )
        plt.title("Text Model Normalized Confusion Matrix (Recall)\nRows: Actual Labels | Columns: Predicted Labels")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        plt.savefig(os.path.join(base_dir, "confusion_matrix_normalized.png"), dpi=300)
        plt.close()

        # C. Save Classification Report Text
        with open(os.path.join(base_dir, "classification_report.txt"), "w") as f:
            f.write("TEXT EMOTION MODEL EVALUATION REPORT\n")
            f.write(f"Model ID: {MODEL_ID}\n")
            f.write(f"Dataset: GoEmotions (google-research-datasets/go_emotions, simplified test set)\n")
            f.write(f"Test Samples Evaluated: {len(texts)}\n")
            f.write(f"Exact Measured Test Accuracy: {acc * 100:.2f}%\n")
            f.write(f"Macro F1: {macro_f1:.4f}\n")
            f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
            f.write(report_str)

        # D. Save Final Metrics JSON
        metrics_payload = {
            "model_id": MODEL_ID,
            "dataset": "GoEmotions (simplified test set)",
            "test_samples_count": len(texts),
            "overall_accuracy": float(acc),
            "overall_accuracy_percentage": round(acc * 100, 2),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "canonical_emotions": CANONICAL_EMOTIONS,
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": cm_norm.tolist()
        }
        with open(os.path.join(base_dir, "final_metrics.json"), "w") as f:
            json.dump(metrics_payload, f, indent=2)

    print("\nText evaluation completed successfully!", flush=True)
    return metrics_payload

if __name__ == "__main__":
    evaluate_text_model()
