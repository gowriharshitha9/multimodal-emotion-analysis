import torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "trpakov/vit-face-expression"
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
model.eval()

ds = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest", split="privateTest")
FER_CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

print("Model id2label:", model.config.id2label)

for i in range(15):
    sample = ds[i]
    pil_img = sample["image"].convert("RGB")
    gt = FER_CLASSES[sample["label"]]

    # 1. 48x48 direct
    in1 = processor(images=pil_img, return_tensors="pt")
    out1 = model(**in1)
    p1 = model.config.id2label[torch.argmax(out1.logits, dim=-1).item()]

    # 2. Resized 224x224
    img_resized = pil_img.resize((224, 224), Image.Resampling.BICUBIC)
    in2 = processor(images=img_resized, return_tensors="pt")
    out2 = model(**in2)
    p2 = model.config.id2label[torch.argmax(out2.logits, dim=-1).item()]

    print(f"Sample {i}: GT={gt:8s} | 48x48 Pred={p1:8s} | 224x224 Pred={p2:8s}", flush=True)
