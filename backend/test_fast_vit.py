import os
import time
import torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from sklearn.metrics import accuracy_score
from fusion import normalize_emotion_label

torch.set_num_threads(os.cpu_count() or 4)

MODEL_ID = "trpakov/vit-face-expression"
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
model.eval()

ds = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest", split="privateTest")
FER_CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

t0 = time.time()
batch_size = 128
y_true = []
y_pred = []

for i in range(0, min(512, len(ds)), batch_size):
    batch = ds[i:i + batch_size]
    imgs = [img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC) for img in batch["image"]]
    labels = batch["label"]
    
    inputs = processor(images=imgs, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=-1).numpy()
        
    for gt_idx, p_idx in zip(labels, preds):
        gt_str = FER_CLASSES[gt_idx]
        pred_raw = model.config.id2label[p_idx]
        pred_norm = normalize_emotion_label(pred_raw, modality="face")
        y_true.append(gt_str)
        y_pred.append(pred_norm)

t1 = time.time()
acc = accuracy_score(y_true, y_pred)
print(f"PROCESSED 512 SAMPLES IN {t1-t0:.2f}s! ACCURACY = {acc*100:.2f}%", flush=True)
