import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


MODEL_ID = "trpakov/vit-face-expression"

print("Loading facial emotion model...")

processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)

model.eval()

EMOTIONS = model.config.id2label

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

print("Facial emotion model loaded!")


def predict_face_emotion(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) > 0:
        x, y, w, h = max(
            faces,
            key=lambda box: box[2] * box[3]
        )
        face = frame[
            y:y + h,
            x:x + w
        ]
        face_detected = True
        box_info = {
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h)
        }
    else:
        face = frame
        face_detected = False
        box_info = None

    face = cv2.cvtColor(
        face,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(face)

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    predicted_index = torch.argmax(
        probabilities
    ).item()

    emotion = EMOTIONS[predicted_index]

    confidence = float(
        probabilities[predicted_index]
    )

    probability_dict = {}
    for idx, prob in enumerate(probabilities):
        label = EMOTIONS[idx]
        probability_dict[label] = float(prob)

    return {
        "emotion": emotion,
        "confidence": confidence,
        "face_detected": face_detected,
        "box": box_info,
        "probabilities": probability_dict
    }