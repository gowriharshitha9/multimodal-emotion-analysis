"""
Voice Model Evaluation Script (Untouched Current Model)

Evaluates Dpngtm/wav2vec2-emotion-recognition on the held-out RAVDESS test set
(GroupShuffleSplit by actor, random_state=42, test_size=0.20, 260 samples).

Generates and saves:
1. voice_training/results/confusion_matrix.png
2. voice_training/results/confusion_matrix_normalized.png
3. voice_training/results/classification_report.txt
4. voice_training/results/final_metrics.json
"""

import os
import json
import librosa
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoProcessor, AutoModelForAudioClassification
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support
)

# ------------------------------------------------------------------
# CONFIG & PATHS
# ------------------------------------------------------------------

DATASET_PATH = "voice_dataset/Audio_Speech_Actors_01-24"
MODEL_ID = "Dpngtm/wav2vec2-emotion-recognition"

CANONICAL_EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

RAVDESS_MAP = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

VOICE_LABEL_MAP = {
    "angry": "angry",
    "calm": "neutral",
    "disgust": "disgust",
    "fearful": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprised": "surprise",
    "neutral": "neutral"
}

# Directories to save outputs
OUTPUT_DIRS = [
    "voice_training/results",
    "../voice_training/results"
]


def ensure_output_dirs():
    for d in OUTPUT_DIRS:
        os.makedirs(d, exist_ok=True)


def evaluate():
    ensure_output_dirs()

    print("=" * 60)
    print("EVALUATING CURRENT VOICE EMOTION MODEL (wav2vec2)")
    print("=" * 60)

    # 1. Load Dataset & Speaker-Independent Split
    files, y_true, groups = [], [], []

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset path {DATASET_PATH} not found.")

    for actor in sorted(os.listdir(DATASET_PATH)):
        actor_path = os.path.join(DATASET_PATH, actor)
        if not os.path.isdir(actor_path):
            continue
        actor_num = int(actor.split("_")[-1])
        for filename in os.listdir(actor_path):
            if not filename.endswith(".wav"):
                continue
            parts = filename.split("-")
            code = parts[2]
            if code in RAVDESS_MAP:
                files.append(os.path.join(actor_path, filename))
                y_true.append(RAVDESS_MAP[code])
                groups.append(actor_num)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(files, y_true, groups))

    test_files = [files[i] for i in test_idx]
    test_y = [y_true[i] for i in test_idx]
    test_actors = sorted(list(set([groups[i] for i in test_idx])))

    print(f"Total dataset samples: {len(files)}")
    print(f"Held-out test samples: {len(test_files)} across test actors: {test_actors}")
    print("Note: Zero retraining performed. Model evaluated untouched.")

    # 2. Load Current Pretrained Model
    print(f"\nLoading model: {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
    model.eval()

    # 3. Predict on Test Set
    preds = []
    print("\nRunning evaluation inference on test set...")
    for file_path in test_files:
        audio, sr = librosa.load(file_path, sr=16000, mono=True)
        audio, _ = librosa.effects.trim(audio)
        if len(audio) > 0:
            audio = audio / max(abs(audio).max(), 1e-8)
        
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits
            pred_idx = torch.argmax(logits, dim=-1).item()
            raw_label = model.config.id2label[pred_idx].lower()
            norm_label = VOICE_LABEL_MAP.get(raw_label, "neutral")
            preds.append(norm_label)

    # 4. Compute Metrics
    acc = accuracy_score(test_y, preds)
    macro_f1 = f1_score(test_y, preds, average="macro")
    weighted_f1 = f1_score(test_y, preds, average="weighted")

    report_str = classification_report(
        test_y, preds, labels=CANONICAL_EMOTIONS, target_names=CANONICAL_EMOTIONS
    )
    report_dict = classification_report(
        test_y, preds, labels=CANONICAL_EMOTIONS, target_names=CANONICAL_EMOTIONS, output_dict=True
    )

    # Confusion matrix: Rows = Actual, Columns = Predicted
    cm = confusion_matrix(test_y, preds, labels=CANONICAL_EMOTIONS)
    cm_norm = confusion_matrix(test_y, preds, labels=CANONICAL_EMOTIONS, normalize="true")

    print("\n============================================================")
    print(f"EXACT MEASURED TEST ACCURACY: {acc * 100:.2f}%")
    print(f"Macro F1 Score   : {macro_f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")
    print("============================================================")
    print("\nClassification Report:\n")
    print(report_str)

    # 5. Plot & Save Confusion Matrices
    for base_dir in OUTPUT_DIRS:
        os.makedirs(base_dir, exist_ok=True)

        # A. Raw Confusion Matrix (Counts)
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
        plt.title("Confusion Matrix (Counts)\nRows: Actual Labels | Columns: Predicted Labels")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        cm_path = os.path.join(base_dir, "confusion_matrix.png")
        plt.savefig(cm_path, dpi=300)
        plt.close()

        # B. Normalized Confusion Matrix (Recall)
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
        plt.title("Normalized Confusion Matrix (Recall)\nRows: Actual Labels | Columns: Predicted Labels")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()
        cm_norm_path = os.path.join(base_dir, "confusion_matrix_normalized.png")
        plt.savefig(cm_norm_path, dpi=300)
        plt.close()

        # C. Save Classification Report Text
        report_path = os.path.join(base_dir, "classification_report.txt")
        with open(report_path, "w") as f:
            f.write(f"VOICE EMOTION MODEL EVALUATION REPORT\n")
            f.write(f"Model ID: {MODEL_ID}\n")
            f.write(f"Dataset: RAVDESS (Audio_Speech_Actors_01-24)\n")
            f.write(f"Held-out Test Actors: {test_actors} ({len(test_files)} samples)\n")
            f.write(f"Exact Measured Test Accuracy: {acc * 100:.2f}%\n")
            f.write(f"Macro F1: {macro_f1:.4f}\n")
            f.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
            f.write(report_str)

        # D. Save Final Metrics JSON
        json_path = os.path.join(base_dir, "final_metrics.json")
        metrics_payload = {
            "model_id": MODEL_ID,
            "dataset": "RAVDESS",
            "test_split": "GroupShuffleSplit (test_size=0.20, random_state=42, 5 actors held-out)",
            "test_actors": test_actors,
            "test_samples_count": len(test_files),
            "overall_accuracy": float(acc),
            "overall_accuracy_percentage": round(acc * 100, 2),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "canonical_emotions": CANONICAL_EMOTIONS,
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": cm_norm.tolist()
        }
        with open(json_path, "w") as f:
            json.dump(metrics_payload, f, indent=2)

    print("\nResults saved successfully!")
    print(f"  - Confusion Matrix           : voice_training/results/confusion_matrix.png")
    print(f"  - Normalized Confusion Matrix: voice_training/results/confusion_matrix_normalized.png")
    print(f"  - Classification Report      : voice_training/results/classification_report.txt")
    print(f"  - Final Metrics JSON         : voice_training/results/final_metrics.json")


if __name__ == "__main__":
    evaluate()
