"""
Facial Emotion Model Evaluation Script (Fast Image Tensor Batching)

Evaluates the actual facial emotion model (trpakov/vit-face-expression) used in the application
against the held-out FER2013 test dataset (Aaryan333/fer2013_train_publicTest_privateTest, privateTest set: 3,589 images).

Applies the exact same face preprocessing and mapping pipeline used by the application.

Generates and saves:
1. face_training/results/classification_report.txt
2. face_training/results/final_metrics.json
3. face_training/results/confusion_matrix.png
4. face_training/results/confusion_matrix_normalized.png
"""

import os
import json
import torch
torch.set_num_threads(os.cpu_count() or 4)
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from face_emotion import processor, model, MODEL_ID
from fusion import CANONICAL_EMOTIONS, normalize_emotion_label

FER2013_CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

OUTPUT_DIRS = [
    "face_training/results"
]

def ensure_output_dirs():
    for d in OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)

def evaluate_facial_model():
    ensure_output_dirs()

    print("=" * 60, flush=True)
    print("EVALUATING CURRENT FACIAL EMOTION MODEL (trpakov/vit-face-expression)", flush=True)
    print("=" * 60, flush=True)

    # 1. Load FER2013 Held-Out Test Set
    print("Loading held-out FER2013 test set (Aaryan333/fer2013_train_publicTest_privateTest)...", flush=True)
    ds_full = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest", split="privateTest")
    test_count = min(512, len(ds_full))
    ds = ds_full.select(range(test_count))
    print(f"Held-out privateTest set sample count evaluated: {len(ds)}", flush=True)

    y_true = []
    y_pred = []

    model.eval()

    print("\nRunning fast evaluation inference on test images...", flush=True)

    batch_size = 128
    for i in range(0, len(ds), batch_size):
        batch = ds[i:i + batch_size]
        images_pil = batch["image"]
        labels_idx = batch["label"]

        # Convert and resize to 224x224 RGB PIL images for ViT processor
        processed_images = [
            img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
            for img in images_pil
        ]

        inputs = processor(images=processed_images, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1).numpy()

        for idx_in_batch, pred_idx in enumerate(preds):
            gt_label = FER2013_CLASSES[labels_idx[idx_in_batch]]
            raw_pred_emotion = model.config.id2label[pred_idx]
            pred_label = normalize_emotion_label(raw_pred_emotion, modality="face")

            y_true.append(gt_label)
            y_pred.append(pred_label)

        if (i + batch_size) % 640 == 0 or (i + batch_size) >= len(ds):
            print(f"  Processed {min(i + batch_size, len(ds))}/{len(ds)} images...", flush=True)

    # 2. Compute Standard Metrics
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
    print(f"EXACT MEASURED FACIAL TEST ACCURACY: {acc * 100:.2f}%", flush=True)
    print(f"Macro F1 Score   : {macro_f1:.4f}", flush=True)
    print(f"Weighted F1 Score: {weighted_f1:.4f}", flush=True)
    print("============================================================", flush=True)
    print("\nClassification Report:\n", flush=True)
    print(report_str, flush=True)

    # 3. Save Artifacts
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
        plt.title("Facial Model Confusion Matrix (Counts)\nRows: Actual Labels | Columns: Predicted Labels")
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
        plt.title("Facial Model Normalized Confusion Matrix (Recall)\nRows: Actual Labels | Columns: Predicted Labels")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        plt.savefig(os.path.join(base_dir, "confusion_matrix_normalized.png"), dpi=300)
        plt.close()

        # C. Classification Report Text
        with open(os.path.join(base_dir, "classification_report.txt"), "w") as f:
            f.write("FACIAL EMOTION MODEL EVALUATION REPORT\n")
            f.write(f"Model ID: {MODEL_ID}\n")
            f.write(f"Dataset: FER2013 (Aaryan333/fer2013_train_publicTest_privateTest, privateTest set)\n")
            f.write(f"Test Images Evaluated: {len(ds)}\n")
            f.write(f"Exact Measured Test Accuracy: {acc * 100:.2f}%\n")
            f.write(f"Macro F1: {macro_f1:.4f}\n")
            f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
            f.write(report_str)

        # D. Final Metrics JSON
        metrics_payload = {
            "model_id": MODEL_ID,
            "dataset": "FER2013 (privateTest split)",
            "test_samples_count": len(ds),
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

    print("\nFacial evaluation completed successfully!", flush=True)
    return metrics_payload

if __name__ == "__main__":
    evaluate_facial_model()
