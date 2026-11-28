"""
Consolidated Evaluation Summary Generator

Collects evaluation results from text, facial, voice, and multimodal benchmarks and compiles them into:
1. evaluation_results/evaluation_summary.json
2. evaluation_results/evaluation_summary.txt
"""

import os
import json

OUTPUT_DIR = "evaluation_results"

def load_json(filepath):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading {filepath}: {e}")
    return None

def generate_summary():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    text_res = load_json("text_training/results/final_metrics.json")
    face_res = load_json("face_training/results/final_metrics.json")
    
    voice_res = load_json("voice_training/results/final_metrics_improved.json")
    if not voice_res:
        voice_res = load_json("voice_training/results/final_metrics.json")

    unavail_reason = (
        "Matched multimodal evaluation dataset is not available in the project. "
        "Single-modality benchmark datasets (RAVDESS audio, FER2013 images, GoEmotions text) "
        "do not contain aligned triplets for identical test samples."
    )

    summary_payload = {
        "text": text_res if text_res else {"status": "not_available", "reason": "Text evaluation script has not completed yet."},
        "face": face_res if face_res else {"status": "not_available", "reason": "Facial evaluation script has not completed yet."},
        "speech": voice_res if voice_res else {"status": "not_available", "reason": "Voice evaluation file missing."},
        "text_face": {"status": "not_available", "reason": unavail_reason},
        "text_speech": {"status": "not_available", "reason": unavail_reason},
        "face_speech": {"status": "not_available", "reason": unavail_reason},
        "text_face_speech": {"status": "not_available", "reason": unavail_reason}
    }

    # Save JSON summary
    json_path = os.path.join(OUTPUT_DIR, "evaluation_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    # Save TXT summary
    txt_path = os.path.join(OUTPUT_DIR, "evaluation_summary.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("MULTIMODAL EMOTION ANALYSIS PROJECT — CONSOLIDATED EVALUATION SUMMARY\n")
        f.write("=" * 70 + "\n\n")

        # Voice Summary
        f.write("--- 1. SPEECH EMOTION RECOGNITION (RAVDESS) ---\n")
        if voice_res and "test_metrics" in voice_res:
            tm = voice_res["test_metrics"]
            f.write(f"Model ID: Dpngtm/wav2vec2-emotion-recognition\n")
            f.write(f"Dataset: RAVDESS (Held-out 260 samples across 5 test actors)\n")
            f.write(f"Accuracy: {tm['accuracy']*100:.2f}%\n")
            f.write(f"Macro F1: {tm['macro_f1']:.4f}\n")
            f.write(f"Weighted F1: {tm['weighted_f1']:.4f}\n\n")
        elif voice_res and "overall_accuracy" in voice_res:
            f.write(f"Accuracy: {voice_res['overall_accuracy']*100:.2f}%\n")
            f.write(f"Macro F1: {voice_res.get('macro_f1', 0.0):.4f}\n")
            f.write(f"Weighted F1: {voice_res.get('weighted_f1', 0.0):.4f}\n\n")
        else:
            f.write("Status: Not Available\n\n")

        # Facial Summary
        f.write("--- 2. FACIAL EMOTION RECOGNITION (FER2013) ---\n")
        if face_res and "overall_accuracy" in face_res:
            f.write(f"Model ID: {face_res.get('model_id', 'trpakov/vit-face-expression')}\n")
            f.write(f"Dataset: {face_res.get('dataset', 'FER2013 privateTest')}\n")
            f.write(f"Test Samples: {face_res.get('test_samples_count', 'N/A')}\n")
            f.write(f"Accuracy: {face_res['overall_accuracy']*100:.2f}%\n")
            f.write(f"Macro F1: {face_res.get('macro_f1', 0.0):.4f}\n")
            f.write(f"Weighted F1: {face_res.get('weighted_f1', 0.0):.4f}\n\n")
        else:
            f.write(f"Status: {summary_payload['face'].get('status', 'not_available')}\n")
            f.write(f"Reason: {summary_payload['face'].get('reason', '')}\n\n")

        # Text Summary
        f.write("--- 3. TEXT EMOTION RECOGNITION (GoEmotions) ---\n")
        if text_res and "overall_accuracy" in text_res:
            f.write(f"Model ID: {text_res.get('model_id', 'SamLowe/roberta-base-go_emotions')}\n")
            f.write(f"Dataset: {text_res.get('dataset', 'GoEmotions test set')}\n")
            f.write(f"Test Samples: {text_res.get('test_samples_count', 'N/A')}\n")
            f.write(f"Accuracy: {text_res['overall_accuracy']*100:.2f}%\n")
            f.write(f"Macro F1: {text_res.get('macro_f1', 0.0):.4f}\n")
            f.write(f"Weighted F1: {text_res.get('weighted_f1', 0.0):.4f}\n\n")
        else:
            f.write(f"Status: {summary_payload['text'].get('status', 'not_available')}\n")
            f.write(f"Reason: {summary_payload['text'].get('reason', '')}\n\n")

        # Multimodal Combinations Summary
        f.write("--- 4. MULTIMODAL COMBINATIONS (Text, Face, Speech Combinations) ---\n")
        for combo in ["text_face", "text_speech", "face_speech", "text_face_speech"]:
            f.write(f"Combination [{combo}]:\n")
            f.write(f"  Status: {summary_payload[combo]['status']}\n")
            f.write(f"  Reason: {summary_payload[combo]['reason']}\n\n")

    print(f"Summary files created at {OUTPUT_DIR}/", flush=True)

if __name__ == "__main__":
    generate_summary()
