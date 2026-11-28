import os
import numpy as np
import librosa
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import WavLMModel
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# CONFIG
# ============================================================

DATASET_PATH = "voice_dataset/Audio_Speech_Actors_01-24"

EMOTIONS = {
    "01": 0,  # neutral
    "03": 1,  # happy
    "04": 2,  # sad
    "05": 3,  # angry
    "06": 4,  # fear
    "07": 5,  # disgust
    "08": 6,  # surprise
}

LABEL_NAMES = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ============================================================
# DATASET
# ============================================================

class RAVDESSDataset(Dataset):

    def __init__(self, files, labels):

        self.files = files
        self.labels = labels

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        path = self.files[index]
        label = self.labels[index]

        audio, _ = librosa.load(
            path,
            sr=16000,
            mono=True
        )

        # Remove silence
        audio, _ = librosa.effects.trim(audio)

        # Limit very long recordings
        max_length = 16000 * 4

        if len(audio) > max_length:
            audio = audio[:max_length]

        # Pad short recordings
        if len(audio) < max_length:
            audio = np.pad(
                audio,
                (0, max_length - len(audio))
            )

        audio = torch.tensor(
            audio,
            dtype=torch.float32
        )

        return audio, torch.tensor(
            label,
            dtype=torch.long
        )


# ============================================================
# LOAD RAVDESS
# ============================================================

files = []
labels = []
groups = []

for actor in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(
        DATASET_PATH,
        actor
    )

    if not os.path.isdir(actor_path):
        continue

    actor_number = actor.split("_")[-1]

    for filename in os.listdir(actor_path):

        if not filename.endswith(".wav"):
            continue

        parts = filename.split("-")

        emotion_code = parts[2]

        if emotion_code not in EMOTIONS:
            continue

        files.append(
            os.path.join(
                actor_path,
                filename
            )
        )

        labels.append(
            EMOTIONS[emotion_code]
        )

        groups.append(
            int(actor_number)
        )


print()
print("Total samples:", len(files))


# ============================================================
# SPEAKER-INDEPENDENT SPLIT
# ============================================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        files,
        labels,
        groups
    )
)

train_files = [
    files[i]
    for i in train_idx
]

train_labels = [
    labels[i]
    for i in train_idx
]

test_files = [
    files[i]
    for i in test_idx
]

test_labels = [
    labels[i]
    for i in test_idx
]


print("Training samples:", len(train_files))
print("Testing samples:", len(test_files))


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = RAVDESSDataset(
    train_files,
    train_labels
)

test_dataset = RAVDESSDataset(
    test_files,
    test_labels
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

class WavLMEmotionModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.wavlm = WavLMModel.from_pretrained(
            "microsoft/wavlm-base"
        )

        hidden_size = self.wavlm.config.hidden_size

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=512,
            num_heads=8,
            batch_first=True
        )

        self.classifier = nn.Sequential(

            nn.Linear(512, 256),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                256,
                7
            )
        )


    def forward(self, audio):

        outputs = self.wavlm(
            input_values=audio
        )

        features = outputs.last_hidden_state

        lstm_output, _ = self.lstm(
            features
        )

        attention_output, _ = self.attention(
            lstm_output,
            lstm_output,
            lstm_output
        )

        pooled = attention_output.mean(
            dim=1
        )

        logits = self.classifier(
            pooled
        )

        return logits


# ============================================================
# CREATE MODEL
# ============================================================

model = WavLMEmotionModel()

model.to(DEVICE)


# ============================================================
# TRAINING
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-5,
    weight_decay=0.01
)


EPOCHS = 8


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for audio, target in train_loader:

        audio = audio.to(DEVICE)
        target = target.to(DEVICE)

        optimizer.zero_grad()

        output = model(
            audio
        )

        loss = criterion(
            output,
            target
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()


    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"Loss: {total_loss / len(train_loader):.4f}"
    )


# ============================================================
# EVALUATION
# ============================================================

model.eval()

predictions = []
actual = []


with torch.no_grad():

    for audio, target in test_loader:

        audio = audio.to(DEVICE)

        output = model(
            audio
        )

        predicted = torch.argmax(
            output,
            dim=1
        )

        predictions.extend(
            predicted.cpu().numpy()
        )

        actual.extend(
            target.numpy()
        )


accuracy = accuracy_score(
    actual,
    predictions
)


print()
print("=" * 50)
print(
    f"FINAL ACCURACY: {accuracy * 100:.2f}%"
)
print("=" * 50)

print()

print(
    classification_report(
        actual,
        predictions,
        target_names=LABEL_NAMES
    )
)


# ============================================================
# SAVE MODEL
# ============================================================

torch.save(
    model.state_dict(),
    "wavlm_emotion_model.pth"
)

print()
print(
    "Model saved as wavlm_emotion_model.pth"
)