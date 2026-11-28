import librosa
import torch

from transformers import AutoProcessor, AutoModelForAudioClassification


MODEL_ID = "r-f/wav2vec-english-speech-emotion-recognition"

print("Loading pretrained emotion model...")

processor = AutoProcessor.from_pretrained(MODEL_ID)

model = AutoModelForAudioClassification.from_pretrained(
    MODEL_ID
)

model.eval()

print("Model loaded successfully!")
print("Labels:", model.config.id2label)


def predict_emotion(audio_path):

    # Load audio
    audio, sample_rate = librosa.load(
        audio_path,
        sr=16000,
        mono=True
    )

    # Remove silence
    audio, _ = librosa.effects.trim(audio)

    # Normalize
    if len(audio) > 0:
        audio = audio / max(
            abs(audio).max(),
            1e-8
        )

    # Prepare model input
    inputs = processor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )

    # Prediction
    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    # Convert probabilities to dictionary
    probability_dict = {}

    for i, probability in enumerate(probabilities):

        label = model.config.id2label[i]

        probability_dict[label] = float(
            probability
        )

    # Get predicted emotion
    predicted_index = torch.argmax(
        probabilities
    ).item()

    raw_emotion = model.config.id2label[
        predicted_index
    ]

    # Map raw label (e.g. calm -> neutral, fearful -> fear, surprised -> surprise)
    from fusion import normalize_emotion_label, normalize_probabilities
    predicted_emotion = normalize_emotion_label(raw_emotion, modality="voice")

    confidence = float(
        probabilities[predicted_index]
    )

    norm_probs = normalize_probabilities(probability_dict, modality="voice")

    return {
        "emotion": predicted_emotion,
        "raw_emotion": raw_emotion,
        "confidence": confidence,
        "probabilities": norm_probs,
        "raw_probabilities": probability_dict
    }



# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print()
    print("Pretrained voice emotion model is ready.")
    print()
    print("To test an audio file:")
    print("Call predict_emotion('your_audio.wav')")