import torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import accuracy_score
from fusion import normalize_emotion_label

MODEL_ID = "trpakov/vit-face-expression"
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
model.eval()

ds = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest", split="privateTest")
FER_CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

y_true = []
y_pred_48 = []
y_pred_224 = []

print("Running fast check on 500 samples...", flush=True)
for i in range(500):
    sample = ds[i]
    pil_img = sample["image"].convert("RGB")
    gt = FER_CLASSES[sample["label"]]
    y_true.append(gt)

    # 48x48
    in1 = processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        out1 = model(**in1)
    p1_raw = model.config.id2label[torch.argmax(out1.logits, dim=-1).item()]
    y_pred_48.append(normalize_emotion_label(p1_raw, modality="face"))

    # 224x224
    img_224 = pil_img.resize((224, 224), Image.Resampling.BICUBIC)
    in2 = processor(images=img_224, return_tensors="pt")
    with torch.no_grad():
        out2 = model(**in2)
    p2_raw = model.config.id2label[torch.argmax(out2.logits, dim=-1).item()]
    y_pred_224.append(normalize_emotion_label(p2_raw, modality="face"))

acc48 = accuracy_score(y_true, y_pred_48)
acc224 = accuracy_score(y_true, y_pred_224)

print(f"500 Sample Accuracy - 48x48: {acc48*100:.2f}% | 224x224: {acc224*100:.2f}%", flush=True)
