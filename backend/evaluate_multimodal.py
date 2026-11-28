"""
Multimodal Emotion Evaluation & Fusion Script

Provides a reproducible evaluation pipeline for testing individual modalities and fused combinations:
- Text only
- Face only
- Speech only
- Text + Face
- Text + Speech
- Face + Speech
- Text + Face + Speech

Calculates exact standard evaluation metrics (Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, Confusion Matrix)
when a matched multimodal dataset is provided.

If no matched multimodal dataset is present, it explicitly reports 'not_available' and documents the missing dataset.
"""

import os
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from fusion import fuse_modalities, CANONICAL_EMOTIONS

OUTPUT_DIR = "evaluation_results"

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def evaluate_multimodal_pipeline(dataset_samples=None):
    ensure_output_dir()

    print("=" * 60, flush=True)
    print("MULTIMODAL EVALUATION & FUSION PIPELINE")
    print("=" * 60, flush=True)

    if not dataset_samples:
        print("\n[!] NOTICE: Matched multimodal evaluation dataset is currently NOT available.", flush=True)
        print("Reason: Aligned text transcripts, facial images, and audio recordings for the exact same instance")
        print("are required for multi-modality fusion benchmark. The available datasets (RAVDESS, FER2013, GoEmotions)")
        print("are single-modality benchmark datasets.\n", flush=True)

        result_payload = {
            "status": "not_available",
            "reason": (
                "Matched multimodal evaluation dataset is not present. Single modality datasets "
                "(RAVDESS for voice, FER2013 for face, GoEmotions for text) do not contain aligned "
                "triplets (text, face image, audio clip) for identical evaluation samples."
            ),
            "modalities_evaluated": {
                "text": "available",
                "face": "available",
                "speech": "available",
                "text_face": "not_available",
                "text_speech": "not_available",
                "face_speech": "not_available",
                "text_face_speech": "not_available"
            }
        }
        return result_payload

    # If dataset_samples is provided (list of dicts with keys: 'text', 'face_frame', 'audio_path', 'ground_truth'):
    combinations = [
        ("text", True, False, False),
        ("face", False, True, False),
        ("speech", False, False, True),
        ("text_face", True, True, False),
        ("text_speech", True, False, True),
        ("face_speech", False, True, True),
        ("text_face_speech", True, True, True),
    ]

    combo_results = {}

    for combo_name, use_text, use_face, use_speech in combinations:
        print(f"\nEvaluating combination: {combo_name}...", flush=True)
        y_true = []
        y_pred = []

        for sample in dataset_samples:
            gt = sample["ground_truth"]

            text_res = sample.get("text_result") if use_text else None
            face_res = sample.get("face_result") if use_face else None
            voice_res = sample.get("voice_result") if use_speech else None

            fused = fuse_modalities(
                text_result=text_res,
                face_result=face_res,
                voice_result=voice_res
            )

            pred = fused["final_emotion"]
            y_true.append(gt)
            y_pred.append(pred)

        acc = accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        weighted_f1 = f1_score(y_true, y_pred, average="weighted")
        report_dict = classification_report(y_true, y_pred, labels=CANONICAL_EMOTIONS, output_dict=True)
        cm = confusion_matrix(y_true, y_pred, labels=CANONICAL_EMOTIONS)

        combo_results[combo_name] = {
            "status": "evaluated",
            "samples_count": len(dataset_samples),
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "classification_report": report_dict,
            "confusion_matrix": cm.tolist()
        }

    return combo_results

if __name__ == "__main__":
    evaluate_multimodal_pipeline()
