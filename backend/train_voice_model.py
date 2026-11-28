import os
import librosa
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.metrics import confusion_matrix


# ==============================
# DATASET LOCATION
# ==============================

DATASET_PATH = "voice_dataset/Audio_Speech_Actors_01-24"


# ==============================
# EMOTION LABELS
# ==============================

EMOTIONS = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise",
}


# ==============================
# FEATURE EXTRACTION
# ==============================

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(
            file_path,
            sr=16000,
            mono=True
        )

        # Remove silence
        audio, _ = librosa.effects.trim(audio)

        # ------------------------------
        # 1. MFCC
        # ------------------------------
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        )

        # ------------------------------
        # 2. Delta MFCC
        # ------------------------------
        delta = librosa.feature.delta(mfcc)

        # ------------------------------
        # 3. Delta-Delta MFCC
        # ------------------------------
        delta2 = librosa.feature.delta(mfcc, order=2)

        # ------------------------------
        # 4. Chroma
        # ------------------------------
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=sample_rate
        )

        # ------------------------------
        # 5. Mel Spectrogram
        # ------------------------------
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sample_rate,
            n_mels=40
        )

        mel_db = librosa.power_to_db(
            mel,
            ref=np.max
        )

        # ------------------------------
        # 6. Spectral features
        # ------------------------------
        spectral_centroid = librosa.feature.spectral_centroid(
            y=audio,
            sr=sample_rate
        )

        spectral_bandwidth = librosa.feature.spectral_bandwidth(
            y=audio,
            sr=sample_rate
        )

        spectral_rolloff = librosa.feature.spectral_rolloff(
            y=audio,
            sr=sample_rate
        )

        zero_crossing = librosa.feature.zero_crossing_rate(audio)

        rms = librosa.feature.rms(y=audio)

        # ------------------------------
        # Combine statistics
        # ------------------------------

        feature_groups = [
            mfcc,
            delta,
            delta2,
            chroma,
            mel_db,
            spectral_centroid,
            spectral_bandwidth,
            spectral_rolloff,
            zero_crossing,
            rms
        ]

        features = []

        for feature in feature_groups:
            features.append(np.mean(feature, axis=1))
            features.append(np.std(feature, axis=1))

        return np.concatenate(features)

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ==============================
# LOAD DATASET
# ==============================

features = []
labels = []
groups = []

print("\nLoading RAVDESS dataset...\n")

for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    # Actor_01 -> 1
    actor_number = actor_folder.split("_")[-1]

    for filename in os.listdir(actor_path):

        if not filename.lower().endswith(".wav"):
            continue

        # Example:
        # 03-01-05-01-02-01-12.wav

        parts = filename.split("-")

        if len(parts) < 3:
            continue

        emotion_code = parts[2]

        # Ignore "calm" so that all modalities use
        # the same 7 emotion classes.
        if emotion_code not in EMOTIONS:
            continue

        file_path = os.path.join(actor_path, filename)

        feature_vector = extract_features(file_path)

        if feature_vector is not None:
            features.append(feature_vector)
            labels.append(EMOTIONS[emotion_code])
            groups.append(actor_number)

    print(f"Processed {actor_folder}")


X = np.array(features)
y = np.array(labels)
groups = np.array(groups)

print("\nDataset loaded successfully!")
print("Total samples:", len(X))
print("Feature size:", X.shape[1])

print("\nEmotion distribution:")

for emotion in EMOTIONS.values():
    count = np.sum(y == emotion)
    print(f"{emotion}: {count}")


# ==============================
# TRAIN / TEST SPLIT
# ==============================

# IMPORTANT:
# We split by actor rather than randomly splitting files.
# This prevents the same speaker appearing in both
# training and testing data.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X[train_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_test = y[test_indices]


print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==============================
# MODEL
# ==============================

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
     CalibratedClassifierCV(
    SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        random_state=42
    ),
    ensemble=False
)   
    )
])


# ==============================
# TRAIN
# ==============================

print("\nTraining voice emotion model...\n")

model.fit(X_train, y_train)


# ==============================
# EVALUATION
# ==============================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\n==============================")
print("VOICE EMOTION MODEL RESULTS")
print("==============================")

print(f"\nAccuracy: {accuracy * 100:.2f}%\n")

print(classification_report(y_test, predictions))

cm = confusion_matrix(
    y_test,
    predictions,
    labels=list(EMOTIONS.values())
)

print("\nConfusion Matrix:")
print("Labels:", list(EMOTIONS.values()))
print(cm)


# ==============================
# SAVE MODEL
# ==============================

MODEL_PATH = "voice_model.joblib"

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print(f"Location: {MODEL_PATH}")