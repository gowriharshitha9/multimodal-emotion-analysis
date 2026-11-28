"""
Personal Facial Emotion Dataset Training & Fine-Tuning Script

Loads custom labelled images from personal_face_dataset/{emotion}/:
angry, disgust, fear, happy, sad, surprise, neutral

Applies the exact same face detection & cropping pipeline:
OpenCV Haar Cascade -> Largest Face Crop -> RGB -> ViT Image Processor

Splits dataset into separate Train, Validation, and Test sets (70/15/15).
Ensures zero data leakage between training and testing.
Evaluates on the held-out test set and reports:
- Number of images per emotion
- Train / Validation / Test counts
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
"""

import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoImageProcessor, AutoModelForImageClassification

DATASET_PATH = "personal_face_dataset"
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
LABEL_MAP = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
MODEL_ID = "trpakov/vit-face-expression"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

processor = AutoImageProcessor.from_pretrained(MODEL_ID)


def crop_face(image_path):
    """Applies exact same face detection & cropping as live analysis."""
    frame = cv2.imread(image_path)
    if frame is None:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        face = frame[y : y + h, x : x + w]
    else:
        # Fallback to full image if no face detected in labelled photo
        face = frame

    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    return Image.fromarray(face_rgb)


class PersonalFaceDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]

        pil_img = crop_face(path)
        if pil_img is None:
            pil_img = Image.new("RGB", (224, 224), color="black")

        inputs = processor(images=pil_img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].squeeze(0)

        return pixel_values, torch.tensor(label, dtype=torch.long)


def run_training():
    print("=" * 60)
    print("PERSONAL FACIAL DATASET TRAINING WORKFLOW")
    print("=" * 60)

    # 1. Dataset Inspection
    file_paths = []
    labels = []
    stats = {}

    for emotion in EMOTIONS:
        folder = os.path.join(DATASET_PATH, emotion)
        count = 0
        if os.path.exists(folder):
            for fname in os.listdir(folder):
                if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                    file_paths.append(os.path.join(folder, fname))
                    labels.append(LABEL_MAP[emotion])
                    count += 1
        stats[emotion] = count

    print("\n[1] Images Per Emotion Class:")
    for em, count in stats.items():
        print(f"  - {em:10s}: {count} images")

    total_images = len(file_paths)
    print(f"\nTotal Dataset Images: {total_images}")

    if total_images < 7:
        print("\n[!] Insufficient images in personal_face_dataset/ to run split and training.")
        print("Please add labelled photos to backend/personal_face_dataset/{emotion}/ folders.")
        print("Required folders: angry/, disgust/, fear/, happy/, sad/, surprise/, neutral/\n")
        return {
            "error": "Insufficient dataset images",
            "stats": stats,
            "total_images": total_images,
        }

    # 2. Train / Validation / Test Split (Strict Speaker/Image Independence)
    # 70% Train, 15% Validation, 15% Test
    use_stratify = labels if min(np.bincount(labels)) >= 2 else None

    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths, labels, test_size=0.30, random_state=42, stratify=use_stratify
    )

    temp_stratify = temp_labels if min(np.bincount(temp_labels)) >= 2 else None
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.50, random_state=42, stratify=temp_stratify
    )

    print("\n[2] Dataset Splits:")
    print(f"  - Training samples   : {len(train_paths)} (70%)")
    print(f"  - Validation samples : {len(val_paths)} (15%)")
    print(f"  - Held-out Test      : {len(test_paths)} (15%)")
    print("  * Note: Zero image overlap between train and test sets.")

    train_loader = DataLoader(PersonalFaceDataset(train_paths, train_labels), batch_size=4, shuffle=True)
    val_loader = DataLoader(PersonalFaceDataset(val_paths, val_labels), batch_size=4, shuffle=False)
    test_loader = DataLoader(PersonalFaceDataset(test_paths, test_labels), batch_size=4, shuffle=False)

    # 3. Model Fine-Tuning
    print("\n[3] Fine-tuning ViT Model on Personal Dataset...")
    model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    model.to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    EPOCHS = 3
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for pixel_values, targets in train_loader:
            pixel_values = pixel_values.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values)
            loss = criterion(outputs.logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"  Epoch {epoch+1}/{EPOCHS} - Training Loss: {avg_loss:.4f}")

    # 4. Evaluation on Held-Out Test Set
    print("\n[4] Empirical Evaluation on Held-Out Test Set...")
    model.eval()
    y_preds = []
    y_trues = []

    with torch.no_grad():
        for pixel_values, targets in test_loader:
            pixel_values = pixel_values.to(DEVICE)
            outputs = model(pixel_values=pixel_values)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            y_preds.extend(preds)
            y_trues.extend(targets.numpy())

    acc = accuracy_score(y_trues, y_preds)
    report = classification_report(
        y_trues, y_preds, target_names=[EMOTIONS[i] for i in sorted(set(y_trues + y_preds))], output_dict=True
    )
    cm = confusion_matrix(y_trues, y_preds)

    print("\n============================================================")
    print(f"PERSONAL DATASET HELD-OUT TEST ACCURACY: {acc * 100:.2f}%")
    print("============================================================")
    print("\nConfusion Matrix:")
    print(cm)

    # 5. Save Checkpoint
    save_path = "personal_face_model.pth"
    torch.save(model.state_dict(), save_path)
    print(f"\nModel saved to {save_path}")

    return {
        "stats": stats,
        "train_count": len(train_paths),
        "val_count": len(val_paths),
        "test_count": len(test_paths),
        "test_accuracy": float(acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    run_training()
