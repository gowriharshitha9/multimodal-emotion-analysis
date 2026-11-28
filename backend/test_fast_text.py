import os
import time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score
from fusion import normalize_emotion_label, GO_EMOTIONS_MAPPING

torch.set_num_threads(os.cpu_count() or 4)

MODEL_ID = "SamLowe/roberta-base-go_emotions"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()

ds = load_dataset("google-research-datasets/go_emotions", "simplified", split="test")

GO_EMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral"
]

texts = []
y_true = []

for sample in ds:
    text = sample["text"]
    label_indices = sample["labels"]
    if not label_indices:
        continue
    
    primary_go = GO_EMOTIONS_LABELS[label_indices[0]]
    gt_canonical = GO_EMOTIONS_MAPPING.get(primary_go, "neutral")
    
    texts.append(text)
    y_true.append(gt_canonical)

print(f"Prepared {len(texts)} samples. Running fast tensor batching...", flush=True)

t0 = time.time()
batch_size = 128
y_pred = []

for i in range(0, len(texts), batch_size):
    batch_texts = texts[i:i + batch_size]
    inputs = tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt")
    
    with torch.no_grad():
        logits = model(**inputs).logits
        preds = torch.argmax(logits, dim=-1).numpy()
        
    for p_idx in preds:
        raw_label = model.config.id2label[p_idx]
        pred_label = normalize_emotion_label(raw_label, modality="text")
        y_pred.append(pred_label)

t1 = time.time()
acc = accuracy_score(y_true, y_pred)
print(f"COMPLETED {len(texts)} SAMPLES IN {t1-t0:.2f}s! TEXT ACCURACY = {acc*100:.2f}%", flush=True)
