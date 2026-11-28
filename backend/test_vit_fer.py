import cv2
import torch
import numpy as np
from PIL import Image
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification
from face_emotion import predict_face_emotion, processor, model, EMOTIONS

ds = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest", split="privateTest")
print("Dataset size:", len(ds), flush=True)

# Test first 10 samples
for i in range(10):
    sample = ds[i]
    pil_img = sample["image"]
    label = sample["label"]
    
    # 1. Direct model prediction on PIL image (standard ViT input)
    inputs = processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        pred_idx = torch.argmax(logits, dim=-1).item()
        pred_label = EMOTIONS[pred_idx]
        
    # 2. Application predict_face_emotion prediction (with Haar cascade)
    frame_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    app_res = predict_face_emotion(frame_bgr)
    
    # 3. Resized frame BGR (224x224) predict_face_emotion
    resized_bgr = cv2.resize(frame_bgr, (224, 224))
    app_res_resized = predict_face_emotion(resized_bgr)
    
    print(f"Sample {i}: GT={label} | Direct ViT={pred_label} | App (48x48)={app_res['emotion']} (det={app_res['face_detected']}) | App (224x224)={app_res_resized['emotion']} (det={app_res_resized['face_detected']})", flush=True)
