from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

import os
import tempfile
import subprocess
import imageio_ffmpeg
import cv2
import numpy as np

from voice_pretrained import predict_emotion
from face_emotion import predict_face_emotion
from fusion import (
    normalize_emotion_label,
    normalize_probabilities,
    fuse_modalities,
    CANONICAL_EMOTIONS
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------- TEXT EMOTION MODEL ----------------

print("Loading text emotion model...")

text_emotion_model = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    top_k=None
)

print("Text emotion model loaded!")


# ---------------- HOME ----------------

@app.get("/")
def home():
    return {
        "message": "Emotion Analysis Backend is running!"
    }


# ---------------- TEXT ANALYSIS ----------------

@app.post("/api/analyze/text")
async def analyze_text(data: dict):

    text = data.get("text", "").strip()

    if not text:
        return {
            "emotion": "neutral",
            "confidence": 0.0,
            "probabilities": {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
        }

    results = text_emotion_model(text)[0]

    raw_probs = {
        item["label"]: item["score"]
        for item in results
    }

    norm_probs = normalize_probabilities(raw_probs, modality="text")

    best_result = max(
        results,
        key=lambda x: x["score"]
    )

    raw_emotion = best_result["label"]
    norm_emotion = normalize_emotion_label(raw_emotion, modality="text")

    return {
        "emotion": norm_emotion,
        "raw_emotion": raw_emotion,
        "confidence": best_result["score"],
        "probabilities": norm_probs,
        "raw_probabilities": raw_probs
    }


# ---------------- VOICE ANALYSIS ----------------

@app.post("/api/analyze/voice")
async def analyze_voice(file: UploadFile = File(...)):

    webm_path = None
    wav_path = None

    try:

        audio_data = await file.read()

        # Save browser WebM recording
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".webm"
        ) as temp_file:

            temp_file.write(audio_data)
            webm_path = temp_file.name


        # Get FFmpeg bundled with imageio-ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        # Temporary WAV output
        wav_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        )

        wav_path = wav_file.name
        wav_file.close()


        # Convert WebM → WAV
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                webm_path,
                "-ar",
                "16000",
                "-ac",
                "1",
                wav_path
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )


        print("WebM converted to WAV successfully!")


        # Run emotion model on WAV
        result = predict_emotion(wav_path)

        print("VOICE RESULT:", result)

        return result


    except Exception as error:

        print("Voice analysis error:", error)

        return {
            "emotion": "Unknown",
            "confidence": 0.0,
            "error": str(error)
        }


    finally:

        if webm_path and os.path.exists(webm_path):
            os.remove(webm_path)

        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)
# ---------------- FACE ANALYSIS ----------------

@app.post("/api/analyze/face")
async def analyze_face(file: UploadFile = File(...)):

    try:
        image_data = await file.read()

        # Convert uploaded image bytes into an OpenCV frame
        image_array = np.frombuffer(
            image_data,
            np.uint8
        )

        frame = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if frame is None:
            return {
                "emotion": "Unknown",
                "confidence": 0.0,
                "face_detected": False,
                "error": "Invalid image"
            }

        result = predict_face_emotion(frame)

        print("FACE RESULT:", result)

        return result

    except Exception as error:

        print("Face analysis error:", error)

        return {
            "emotion": "Unknown",
            "confidence": 0.0,
            "face_detected": False,
            "error": str(error)
        }


# ---------------- MULTIMODAL FUSION ANALYSIS ----------------

@app.post("/api/analyze/multimodal")
async def analyze_multimodal(data: dict):
    """
    Multimodal fusion endpoint.
    Performs confidence-weighted fusion across text, face, and voice results.
    """
    text_result = data.get("text_result")
    face_result = data.get("face_result")
    voice_result = data.get("voice_result")

    # If raw text was provided in 'text' key
    if not text_result and data.get("text"):
        text_result = await analyze_text({"text": data.get("text")})

    fused = fuse_modalities(
        text_result=text_result,
        face_result=face_result,
        voice_result=voice_result
    )

    return fused


# ---------------- PERSONAL DATASET MANAGEMENT ----------------

from fastapi import Form
import time

@app.get("/api/dataset/stats")
def get_dataset_stats():
    """Returns number of images per emotion class in personal_face_dataset/."""
    base_dir = "personal_face_dataset"
    emotions = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    stats = {}
    total = 0
    for em in emotions:
        path = os.path.join(base_dir, em)
        count = 0
        if os.path.exists(path):
            count = len([
                f for f in os.listdir(path)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
        stats[em] = count
        total += count

    return {
        "stats": stats,
        "total_images": total
    }


@app.post("/api/dataset/upload_face")
async def upload_personal_face(
    emotion: str = Form(...),
    file: UploadFile = File(...)
):
    """Saves a labelled face photo to personal_face_dataset/{emotion}/."""
    clean_emotion = emotion.strip().lower()
    if clean_emotion not in CANONICAL_EMOTIONS:
        return {"error": f"Invalid emotion class. Must be one of {CANONICAL_EMOTIONS}"}

    target_dir = os.path.join("personal_face_dataset", clean_emotion)
    os.makedirs(target_dir, exist_ok=True)

    filename = f"{int(time.time() * 1000)}_{file.filename}"
    save_path = os.path.join(target_dir, filename)

    contents = await file.read()
    with open(save_path, "wb") as f:
        f.write(contents)

    return {
        "message": f"Successfully uploaded photo to {clean_emotion}/",
        "saved_path": save_path,
        "emotion": clean_emotion
    }


@app.post("/api/dataset/train")
def train_personal_dataset():
    """Triggers dataset training script on personal_face_dataset."""
    from train_personal_face import run_training
    result = run_training()
    return result

            