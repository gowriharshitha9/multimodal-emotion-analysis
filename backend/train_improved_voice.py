"""
Optimized Voice Model Targeted Improvement Pipeline

STRICT ISOLATION RULES:
1. Test set (260 samples, Actors 1, 9, 12, 17, 19) is 100% isolated & untouched.
2. Test set is NEVER used for training, validation, or augmentation.
3. Validation set (208 samples, Actors 21-24) is used ONLY for model selection.
4. Training set (780 samples, 15 actors) is used for training & controlled augmentation.
"""

import os
import json
import random
import copy
import librosa
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, AutoModelForAudioClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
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

LABEL2ID = {emotion: idx for idx, emotion in enumerate(CANONICAL_EMOTIONS)}
ID2LABEL = {idx: emotion for idx, emotion in enumerate(CANONICAL_EMOTIONS)}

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

TEST_ACTORS = {1, 9, 12, 17, 19}
VAL_ACTORS = {21, 22, 23, 24}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ------------------------------------------------------------------
# CONTROLLED AUDIO AUGMENTATION (TRAINING SET ONLY)
# ------------------------------------------------------------------

def augment_audio(audio):
    """Realistic, conservative audio augmentations for training samples ONLY."""
    augmented = audio.copy()
    
    # 1. Additive Background Gaussian Noise (SNR ~ 25dB)
    if random.random() < 0.5:
        noise = np.random.normal(0, 0.003, len(augmented))
        augmented = augmented + noise
        
    # 2. Gain / Volume Scaling (+/- 10%)
    if random.random() < 0.5:
        gain = random.uniform(0.9, 1.1)
        augmented = augmented * gain

    # 3. Short Time Masking (SpecAugment style)
    if random.random() < 0.3 and len(augmented) > 1600:
        mask_len = int(len(augmented) * random.uniform(0.02, 0.05))
        mask_start = random.randint(0, len(augmented) - mask_len)
        augmented[mask_start : mask_start + mask_len] = 0.0
        
    if len(augmented) > 0:
        augmented = augmented / max(abs(augmented).max(), 1e-8)
        
    return augmented

# ------------------------------------------------------------------
# RAM-CACHED PYTORCH DATASET
# ------------------------------------------------------------------

class FastRAMAudioDataset(Dataset):
    def __init__(self, audio_list, labels, processor, is_training=False, apply_aug=False):
        self.audio_list = audio_list
        self.labels = labels
        self.processor = processor
        self.is_training = is_training
        self.apply_aug = apply_aug

    def __len__(self):
        return len(self.audio_list)

    def __getitem__(self, idx):
        audio = self.audio_list[idx]
        label_str = self.labels[idx]
        target = LABEL2ID[label_str]

        if self.is_training and self.apply_aug:
            audio = augment_audio(audio)

        inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        input_values = inputs["input_values"].squeeze(0)

        return input_values, torch.tensor(target, dtype=torch.long)


def pad_collate_fn(batch):
    input_values = [item[0] for item in batch]
    targets = torch.tensor([item[1] for item in batch], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(input_values, batch_first=True, padding_value=0.0)
    return padded, targets

# ------------------------------------------------------------------
# PIPELINE EXECUTION
# ------------------------------------------------------------------

def run_improvement_pipeline():
    print("=" * 70)
    print("OPTIMIZED VOICE MODEL TARGETED IMPROVEMENT PIPELINE")
    print("=" * 70)

    # 1. Dataset Loading & Pre-caching into RAM
    print("\n[1] Pre-loading audio files into RAM cache...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    train_audio, train_y = [], []
    val_audio, val_y = [], []
    test_audio, test_y = [], []

    total_files = 0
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
                file_path = os.path.join(actor_path, filename)
                emotion_str = RAVDESS_MAP[code]

                # Load audio waveform once into RAM
                audio, _ = librosa.load(file_path, sr=16000, mono=True)
                audio, _ = librosa.effects.trim(audio)
                if len(audio) > 0:
                    audio = audio / max(abs(audio).max(), 1e-8)

                if actor_num in TEST_ACTORS:
                    test_audio.append(audio)
                    test_y.append(emotion_str)
                elif actor_num in VAL_ACTORS:
                    val_audio.append(audio)
                    val_y.append(emotion_str)
                else:
                    train_audio.append(audio)
                    train_y.append(emotion_str)
                
                total_files += 1

    print("\n[2] STRICT ISOLATED SPLITS (Grouped by Actor):")
    print(f"  - Training Set   : {len(train_audio)} samples (15 actors)")
    print(f"  - Validation Set : {len(val_audio)} samples (4 actors: {sorted(list(VAL_ACTORS))})")
    print(f"  - Untouched Test : {len(test_audio)} samples (5 actors: {sorted(list(TEST_ACTORS))})")

    # Class Weights on TRAINING SET ONLY
    train_label_counts = [train_y.count(em) for em in CANONICAL_EMOTIONS]
    total_train = len(train_y)
    raw_class_weights = [total_train / (7.0 * count) for count in train_label_counts]
    
    # Emphasize happy (idx 3) and sad (idx 5) with 1.3x loss multiplier
    class_weights = copy.deepcopy(raw_class_weights)
    class_weights[LABEL2ID["happy"]] *= 1.30
    class_weights[LABEL2ID["sad"]] *= 1.30
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    print("\n[3] Training Set Class Distribution & Class Weights:")
    for em, count, weight in zip(CANONICAL_EMOTIONS, train_label_counts, class_weights):
        print(f"  - {em:10s}: {count:3d} samples | Weight: {weight:.4f}")

    # Create DataLoaders
    train_loader = DataLoader(
        FastRAMAudioDataset(train_audio, train_y, processor, is_training=True, apply_aug=False),
        batch_size=8, shuffle=True, collate_fn=pad_collate_fn
    )
    train_aug_loader = DataLoader(
        FastRAMAudioDataset(train_audio, train_y, processor, is_training=True, apply_aug=True),
        batch_size=8, shuffle=True, collate_fn=pad_collate_fn
    )
    val_loader = DataLoader(
        FastRAMAudioDataset(val_audio, val_y, processor, is_training=False, apply_aug=False),
        batch_size=8, shuffle=False, collate_fn=pad_collate_fn
    )
    test_loader = DataLoader(
        FastRAMAudioDataset(test_audio, test_y, processor, is_training=False, apply_aug=False),
        batch_size=8, shuffle=False, collate_fn=pad_collate_fn
    )

    # Evaluation helper
    def evaluate_model(model_obj, loader):
        model_obj.eval()
        preds, trues = [], []
        
        with torch.no_grad():
            for audio, targets in loader:
                audio = audio.to(DEVICE)
                logits = model_obj(audio).logits
                pred_indices = torch.argmax(logits, dim=-1).cpu().numpy()

                for p_idx in pred_indices:
                    raw_lbl = model_obj.config.id2label[p_idx].lower()
                    norm_lbl = VOICE_LABEL_MAP.get(raw_lbl, "neutral")
                    preds.append(LABEL2ID[norm_lbl])
                trues.extend(targets.numpy())

        acc = accuracy_score(trues, preds)
        macro_f1 = f1_score(trues, preds, average="macro")
        weighted_f1 = f1_score(trues, preds, average="weighted")
        report = classification_report(
            trues, preds, target_names=CANONICAL_EMOTIONS, output_dict=True
        )
        report_str = classification_report(
            trues, preds, target_names=CANONICAL_EMOTIONS
        )
        cm = confusion_matrix(trues, preds)
        cm_norm = confusion_matrix(trues, preds, normalize="true")

        return {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "report_dict": report,
            "report_str": report_str,
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_normalized": cm_norm.tolist()
        }

    # ------------------------------------------------------------------
    # EXPERIMENT 0: CURRENT UNTOUCHED BASELINE
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 0: UNTOUCHED BASELINE MODEL")
    print("=" * 60)
    
    baseline_model = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(DEVICE)
    baseline_val_metrics = evaluate_model(baseline_model, val_loader)
    baseline_test_metrics = evaluate_model(baseline_model, test_loader)

    print(f"Baseline Val Accuracy  : {baseline_val_metrics['accuracy'] * 100:.2f}% | Val Macro F1: {baseline_val_metrics['macro_f1']:.4f}")
    print(f"Baseline Test Accuracy : {baseline_test_metrics['accuracy'] * 100:.2f}% | Test Macro F1: {baseline_test_metrics['macro_f1']:.4f}")

    # ------------------------------------------------------------------
    # EXPERIMENT 1: FINE-TUNING WITH CLASS-WEIGHTED LOSS
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: FINE-TUNING + CLASS-WEIGHTED LOSS")
    print("=" * 60)

    model_exp1 = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(DEVICE)
    
    # Differential LR: 1e-5 for backbone encoder, 1e-4 for classifier
    optimizer1 = torch.optim.AdamW([
        {"params": model_exp1.wav2vec2.parameters(), "lr": 1e-5},
        {"params": model_exp1.classifier.parameters(), "lr": 1e-4}
    ], weight_decay=0.01)
    
    criterion_weighted = nn.CrossEntropyLoss(weight=class_weights_tensor)

    best_val_f1_exp1 = -1.0
    best_model_exp1_state = None

    EPOCHS = 4
    for epoch in range(EPOCHS):
        model_exp1.train()
        total_loss = 0.0
        for audio, targets in train_loader:
            audio = audio.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer1.zero_grad()
            logits = model_exp1(audio).logits
            loss = criterion_weighted(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_exp1.parameters(), 1.0)
            optimizer1.step()

            total_loss += loss.item()

        val_m = evaluate_model(model_exp1, val_loader)
        print(f"  Exp 1 - Epoch {epoch+1}/{EPOCHS} Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_m['accuracy']*100:.2f}% | Val Macro-F1: {val_m['macro_f1']:.4f}")

        if val_m["macro_f1"] > best_val_f1_exp1:
            best_val_f1_exp1 = val_m["macro_f1"]
            best_model_exp1_state = copy.deepcopy(model_exp1.state_dict())

    model_exp1.load_state_dict(best_model_exp1_state)
    exp1_val_metrics = evaluate_model(model_exp1, val_loader)

    # ------------------------------------------------------------------
    # EXPERIMENT 2: FINE-TUNING + CLASS-WEIGHTED LOSS + AUDIO AUGMENTATION
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: CLASS-WEIGHTED LOSS + AUDIO AUGMENTATION")
    print("=" * 60)

    model_exp2 = AutoModelForAudioClassification.from_pretrained(MODEL_ID).to(DEVICE)
    optimizer2 = torch.optim.AdamW([
        {"params": model_exp2.wav2vec2.parameters(), "lr": 1e-5},
        {"params": model_exp2.classifier.parameters(), "lr": 1e-4}
    ], weight_decay=0.01)

    best_val_f1_exp2 = -1.0
    best_model_exp2_state = None

    for epoch in range(EPOCHS):
        model_exp2.train()
        total_loss = 0.0
        for audio, targets in train_aug_loader:
            audio = audio.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer2.zero_grad()
            logits = model_exp2(audio).logits
            loss = criterion_weighted(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_exp2.parameters(), 1.0)
            optimizer2.step()

            total_loss += loss.item()

        val_m = evaluate_model(model_exp2, val_loader)
        print(f"  Exp 2 - Epoch {epoch+1}/{EPOCHS} Loss: {total_loss/len(train_aug_loader):.4f} | Val Acc: {val_m['accuracy']*100:.2f}% | Val Macro-F1: {val_m['macro_f1']:.4f}")

        if val_m["macro_f1"] > best_val_f1_exp2:
            best_val_f1_exp2 = val_m["macro_f1"]
            best_model_exp2_state = copy.deepcopy(model_exp2.state_dict())

    model_exp2.load_state_dict(best_model_exp2_state)
    exp2_val_metrics = evaluate_model(model_exp2, val_loader)

    # ------------------------------------------------------------------
    # MODEL SELECTION (STRICTLY BASED ON VALIDATION MACRO-F1)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("CANDIDATE SELECTION (BASED ON VALIDATION MACRO-F1)")
    print("=" * 60)
    print(f"  Baseline (Exp 0) Val Macro-F1 : {baseline_val_metrics['macro_f1']:.4f} (Val Acc: {baseline_val_metrics['accuracy']*100:.2f}%)")
    print(f"  Exp 1 (Weighted) Val Macro-F1 : {exp1_val_metrics['macro_f1']:.4f} (Val Acc: {exp1_val_metrics['accuracy']*100:.2f}%)")
    print(f"  Exp 2 (Augmented) Val Macro-F1: {exp2_val_metrics['macro_f1']:.4f} (Val Acc: {exp2_val_metrics['accuracy']*100:.2f}%)")

    best_candidate_name = "Baseline (Exp 0)"
    selected_model_obj = baseline_model

    if exp1_val_metrics["macro_f1"] > baseline_val_metrics["macro_f1"] and exp1_val_metrics["macro_f1"] >= exp2_val_metrics["macro_f1"]:
        best_candidate_name = "Experiment 1 (Class-Weighted Loss)"
        selected_model_obj = model_exp1
    elif exp2_val_metrics["macro_f1"] > baseline_val_metrics["macro_f1"] and exp2_val_metrics["macro_f1"] > exp1_val_metrics["macro_f1"]:
        best_candidate_name = "Experiment 2 (Weighted + Augmentation)"
        selected_model_obj = model_exp2

    print(f"\n[Selection] Selected candidate for Final Test Evaluation: {best_candidate_name}")

    # ------------------------------------------------------------------
    # FINAL UNTOUCHED TEST EVALUATION
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION ON UNTOUCHED 260-SAMPLE TEST SET")
    print("=" * 60)

    final_test_metrics = evaluate_model(selected_model_obj, test_loader)
    
    baseline_acc = baseline_test_metrics["accuracy"]
    improved_acc = final_test_metrics["accuracy"]
    baseline_macro_f1 = baseline_test_metrics["macro_f1"]
    improved_macro_f1 = final_test_metrics["macro_f1"]

    happy_base_f1 = baseline_test_metrics["report_dict"]["happy"]["f1-score"]
    happy_imp_f1 = final_test_metrics["report_dict"]["happy"]["f1-score"]
    
    sad_base_f1 = baseline_test_metrics["report_dict"]["sad"]["f1-score"]
    sad_imp_f1 = final_test_metrics["report_dict"]["sad"]["f1-score"]

    print(f"\nBASELINE TEST ACCURACY : {baseline_acc * 100:.2f}% | Macro-F1: {baseline_macro_f1:.4f}")
    print(f"IMPROVED TEST ACCURACY : {improved_acc * 100:.2f}% | Macro-F1: {improved_macro_f1:.4f}")
    print(f"Happy Class F1        : Baseline {happy_base_f1:.4f} -> Improved {happy_imp_f1:.4f}")
    print(f"Sad Class F1          : Baseline {sad_base_f1:.4f} -> Improved {sad_imp_f1:.4f}")

    # Save Improved Checkpoint separately
    improved_ckpt_path = "voice_training/improved_wav2vec2_emotion.pt"
    os.makedirs("voice_training", exist_ok=True)
    torch.save(selected_model_obj.state_dict(), improved_ckpt_path)
    print(f"\nSaved improved checkpoint to: {improved_ckpt_path}")

    # Model Replacement Decision Rule
    model_replaced = False
    if improved_acc > baseline_acc or (improved_acc == baseline_acc and improved_macro_f1 > baseline_macro_f1):
        model_replaced = True
        print("\n[Decision] Improved model outperformed baseline! Replacing inference model.")
        torch.save(selected_model_obj.state_dict(), "voice_model_finetuned.pt")
    else:
        print("\n[Decision] Improved training did not outperform the existing baseline, so the baseline model was retained.")

    # ------------------------------------------------------------------
    # SAVE REQUIRED RESULTS FILES TO voice_training/results/
    # ------------------------------------------------------------------
    results_dir = "voice_training/results"
    os.makedirs(results_dir, exist_ok=True)

    cm_imp = np.array(final_test_metrics["confusion_matrix"])
    cm_norm_imp = np.array(final_test_metrics["confusion_matrix_normalized"])

    # 1. Confusion Matrix (Counts)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_imp, annot=True, fmt="d", cmap="Blues",
        xticklabels=CANONICAL_EMOTIONS, yticklabels=CANONICAL_EMOTIONS, cbar=True
    )
    plt.title(f"Improved Voice Model Confusion Matrix (Counts)\nTest Accuracy: {improved_acc*100:.2f}%")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix_improved.png"), dpi=300)
    plt.close()

    # 2. Normalized Confusion Matrix (Recall)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_norm_imp, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=CANONICAL_EMOTIONS, yticklabels=CANONICAL_EMOTIONS, cbar=True
    )
    plt.title(f"Improved Voice Model Normalized Confusion Matrix (Recall)\nTest Accuracy: {improved_acc*100:.2f}%")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix_normalized_improved.png"), dpi=300)
    plt.close()

    # 3. Classification Report Text
    with open(os.path.join(results_dir, "classification_report_improved.txt"), "w") as f:
        f.write("IMPROVED VOICE MODEL EVALUATION REPORT\n")
        f.write(f"Selected Candidate: {best_candidate_name}\n")
        f.write(f"Test Accuracy: {improved_acc*100:.2f}%\n")
        f.write(f"Macro F1: {improved_macro_f1:.4f}\n")
        f.write(f"Weighted F1: {final_test_metrics['weighted_f1']:.4f}\n\n")
        f.write(final_test_metrics["report_str"])

    # 4. Final Metrics JSON
    final_payload = {
        "selected_candidate": best_candidate_name,
        "baseline_test_accuracy": float(baseline_acc),
        "improved_test_accuracy": float(improved_acc),
        "baseline_macro_f1": float(baseline_macro_f1),
        "improved_macro_f1": float(improved_macro_f1),
        "happy_improved": happy_imp_f1 > happy_base_f1,
        "sad_improved": sad_imp_f1 > sad_base_f1,
        "model_replaced": model_replaced,
        "test_metrics": final_test_metrics
    }
    with open(os.path.join(results_dir, "final_metrics_improved.json"), "w") as f:
        json.dump(final_payload, f, indent=2)

    return final_payload


if __name__ == "__main__":
    run_improvement_pipeline()
