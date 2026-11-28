"""
Multimodal Emotion Fusion Module

Normalizes labels from Text, Facial, and Voice models into 7 canonical emotions:
angry, disgust, fear, happy, sad, surprise, neutral.

Computes confidence-weighted multimodal fusion, handles missing modalities,
and calculates:
- final_emotion
- fusion_score (Weighted Multimodal Confidence - NOT accuracy)
- agreement (e.g., '3/3', '2/3', '1/2', '1/1', '0/0')
"""

from typing import Dict, Any, Optional, List, Tuple

CANONICAL_EMOTIONS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]

# ------------------------------------------------------------------
# LABEL MAPPINGS
# ------------------------------------------------------------------

# GoEmotions (28 classes) -> 7 Canonical Emotions
GO_EMOTIONS_MAPPING = {
    "admiration": "happy",
    "amusement": "happy",
    "anger": "angry",
    "annoyance": "angry",
    "approval": "happy",
    "caring": "happy",
    "confusion": "surprise",
    "curiosity": "surprise",
    "desire": "happy",
    "disappointment": "sad",
    "disapproval": "angry",
    "disgust": "disgust",
    "embarrassment": "sad",
    "excitement": "happy",
    "fear": "fear",
    "gratitude": "happy",
    "grief": "sad",
    "joy": "happy",
    "love": "happy",
    "nervousness": "fear",
    "optimism": "happy",
    "pride": "happy",
    "realization": "surprise",
    "relief": "happy",
    "remorse": "sad",
    "sadness": "sad",
    "surprise": "surprise",
    "neutral": "neutral"
}

# Voice model (wav2vec2) raw labels -> 7 Canonical Emotions
VOICE_EMOTIONS_MAPPING = {
    "angry": "angry",
    "calm": "neutral",
    "disgust": "disgust",
    "fearful": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprised": "surprise",
    "neutral": "neutral"
}

# Face model (ViT) raw labels -> 7 Canonical Emotions
FACE_EMOTIONS_MAPPING = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "neutral": "neutral"
}


def normalize_emotion_label(label: str, modality: str = "general") -> str:
    """Map any raw emotion string to one of the 7 canonical labels."""
    clean_label = str(label).strip().lower()
    
    if clean_label in CANONICAL_EMOTIONS:
        return clean_label

    if modality == "text":
        return GO_EMOTIONS_MAPPING.get(clean_label, "neutral")
    elif modality == "voice":
        return VOICE_EMOTIONS_MAPPING.get(clean_label, "neutral")
    elif modality == "face":
        return FACE_EMOTIONS_MAPPING.get(clean_label, "neutral")
    
    # Generic fallback mapping
    generic_map = {
        "joy": "happy",
        "happiness": "happy",
        "sadness": "sad",
        "anger": "angry",
        "fearful": "fear",
        "surprised": "surprise",
        "calm": "neutral"
    }
    
    return generic_map.get(clean_label, "neutral")



def normalize_probabilities(
    raw_probs: Dict[str, float],
    modality: str = "general"
) -> Dict[str, float]:
    """
    Map raw probability dictionary keys to 7 canonical emotions and aggregate.
    Returns a normalized probability distribution where sum == 1.0.
    """
    canonical_probs = {e: 0.0 for e in CANONICAL_EMOTIONS}
    
    if not raw_probs:
        canonical_probs["neutral"] = 1.0
        return canonical_probs

    for raw_label, prob in raw_probs.items():
        canonical = normalize_emotion_label(raw_label, modality=modality)
        canonical_probs[canonical] += float(prob)

    total = sum(canonical_probs.values())
    if total > 0:
        canonical_probs = {e: p / total for e, p in canonical_probs.items()}
    else:
        canonical_probs["neutral"] = 1.0

    return canonical_probs


def fuse_modalities(
    text_result: Optional[Dict[str, Any]] = None,
    face_result: Optional[Dict[str, Any]] = None,
    voice_result: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Confidence-weighted multimodal fusion.
    Handles missing modalities gracefully.
    Calculates final_emotion, fusion_score (NOT accuracy), and agreement.
    """
    active_modalities = []

    # 1. Evaluate Text Modality
    if text_result and isinstance(text_result, dict):
        if not text_result.get("error") and text_result.get("confidence", 0) > 0:
            raw_emotion = text_result.get("emotion", "neutral")
            norm_emotion = normalize_emotion_label(raw_emotion, modality="text")
            raw_probs = text_result.get("probabilities", {})
            norm_probs = normalize_probabilities(raw_probs, modality="text")
            conf = float(text_result.get("confidence", 0.0))
            
            active_modalities.append({
                "name": "text",
                "raw_emotion": raw_emotion,
                "emotion": norm_emotion,
                "confidence": conf,
                "probabilities": norm_probs
            })

    # 2. Evaluate Face Modality
    if face_result and isinstance(face_result, dict):
        if (
            not face_result.get("error")
            and face_result.get("face_detected", False)
            and face_result.get("confidence", 0) > 0
        ):
            raw_emotion = face_result.get("emotion", "neutral")
            norm_emotion = normalize_emotion_label(raw_emotion, modality="face")
            raw_probs = face_result.get("probabilities", {})
            norm_probs = normalize_probabilities(raw_probs, modality="face")
            conf = float(face_result.get("confidence", 0.0))
            
            active_modalities.append({
                "name": "face",
                "raw_emotion": raw_emotion,
                "emotion": norm_emotion,
                "confidence": conf,
                "probabilities": norm_probs
            })

    # 3. Evaluate Voice Modality
    if voice_result and isinstance(voice_result, dict):
        if not voice_result.get("error") and voice_result.get("confidence", 0) > 0:
            raw_emotion = voice_result.get("emotion", "neutral")
            norm_emotion = normalize_emotion_label(raw_emotion, modality="voice")
            raw_probs = voice_result.get("probabilities", {})
            norm_probs = normalize_probabilities(raw_probs, modality="voice")
            conf = float(voice_result.get("confidence", 0.0))
            
            active_modalities.append({
                "name": "voice",
                "raw_emotion": raw_emotion,
                "emotion": norm_emotion,
                "confidence": conf,
                "probabilities": norm_probs
            })

    num_active = len(active_modalities)

    # If no active modalities are available
    if num_active == 0:
        return {
            "final_emotion": "neutral",
            "fusion_score": 0.0,
            "agreement": "0/0",
            "active_modalities_count": 0,
            "active_modalities": [],
            "fused_probabilities": {e: (1.0 if e == "neutral" else 0.0) for e in CANONICAL_EMOTIONS}
        }

    # Compute confidence-weighted probability vector
    weighted_scores = {e: 0.0 for e in CANONICAL_EMOTIONS}
    total_weight = 0.0

    for mod in active_modalities:
        weight = max(mod["confidence"], 1e-4)
        total_weight += weight
        for e in CANONICAL_EMOTIONS:
            weighted_scores[e] += weight * mod["probabilities"][e]

    fused_probabilities = {
        e: (score / total_weight) if total_weight > 0 else (1.0 / len(CANONICAL_EMOTIONS))
        for e, score in weighted_scores.items()
    }

    # Determine final emotion (argmax of fused probabilities)
    final_emotion = max(
        CANONICAL_EMOTIONS,
        key=lambda e: fused_probabilities[e]
    )

    # Fusion score: fused confidence score for the winning emotion
    fusion_score = float(fused_probabilities[final_emotion])

    # Agreement calculation: count modalities whose top prediction matches final_emotion
    agreeing_count = sum(
        1 for mod in active_modalities if mod["emotion"] == final_emotion
    )
    agreement_str = f"{agreeing_count}/{num_active}"

    return {
        "final_emotion": final_emotion,
        "fusion_score": round(fusion_score, 4),
        "agreement": agreement_str,
        "active_modalities_count": num_active,
        "active_modalities": [mod["name"] for mod in active_modalities],
        "fused_probabilities": {e: round(p, 4) for e, p in fused_probabilities.items()}
    }
