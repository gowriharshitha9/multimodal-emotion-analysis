# Multimodal Emotion Analysis - Technical Project Report

---

## 1. Project Overview

This project is a real-time **Multimodal Emotion Analysis System** that evaluates human emotional states simultaneously through three distinct modalities:
1. **Text Analysis** (Natural language sentiment parsing)
2. **Facial Expression Analysis** (Webcam Stream, Image Upload & Personal Dataset Fine-Tuning)
3. **Speech / Voice Analysis** (Acoustic audio emotion classification)

The system normalizes all predictions into **7 canonical emotion categories** (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) and performs **confidence-weighted decision fusion** to produce a unified **Emotional Indicator**, a **Fusion Score**, and a modality **Agreement Ratio**.

---

## 2. System Architecture

```
[ React / Vite Frontend (TypeScript) ]
         │
         ├── POST /api/analyze/text (JSON text)
         ├── POST /api/analyze/face (Webcam frame or Uploaded Image JPG/PNG)
         ├── POST /api/analyze/voice (WebM audio blob)
         ├── GET  /api/dataset/stats (Personal dataset image counts)
         ├── POST /api/dataset/upload_face (Save photo to personal dataset)
         └── POST /api/dataset/train (Trigger personal dataset fine-tuning)
         │
[ FastAPI Backend (Python 3.x / PyTorch) ]
         │
         ├── Text Pipeline : RoBERTa (SamLowe/roberta-base-go_emotions)
         ├── Vision Pipeline : OpenCV Haar Cascade + ViT (trpakov/vit-face-expression)
         ├── Audio Pipeline  : FFmpeg + Librosa + Wav2Vec2 (Dpngtm/wav2vec2-emotion-recognition)
         └── Personal Training Engine : (backend/train_personal_face.py)
         │
[ Fusion Engine (backend/fusion.py) ]
         │
         ├── Label Normalization (28 GoEmotions & raw labels -> 7 Canonical Classes)
         ├── Missing Modality Masking & Filtering
         └── Confidence-Weighted Probability Aggregation
```

---

## 3. Folder Structure

```
mainproject1 - Copy/
├── backend/
│   ├── main.py                    # FastAPI server & REST API endpoints
│   ├── fusion.py                  # Label normalization & confidence-weighted fusion engine
│   ├── face_emotion.py            # Facial detection (OpenCV) & ViT classification
│   ├── voice_pretrained.py        # Audio processing (Librosa) & Wav2Vec2 classification
│   ├── train_voice_model.py       # SVM voice baseline training/eval script on RAVDESS
│   ├── train_wavlm.py             # WavLM deep learning fine-tuning script
│   ├── train_personal_face.py     # Personal face dataset fine-tuning & test evaluation script
│   ├── test_fusion.py             # Unit test suite for fusion logic
│   ├── test_api.py                # Integration test suite for FastAPI routes
│   ├── voice_model.joblib         # Trained SVM baseline model binary
│   ├── voice_dataset/
│   │   └── Audio_Speech_Actors_01-24/ # RAVDESS audio dataset (1,440 WAV files)
│   └── personal_face_dataset/     # Custom labelled face image subfolders:
│       ├── angry/
│       ├── disgust/
│       ├── fear/
│       ├── happy/
│       ├── sad/
│       ├── surprise/
│       └── neutral/
├── frontend/
│   ├── index.html
│   ├── package.json               # Vite + React dependencies
│   ├── vite.config.ts
│   └── src/
│       ├── App.tsx                # Main 2x2 grid dashboard & state engine
│       ├── App.css                # Dashboard UI styles & glassmorphism system
│       ├── index.css              # Global CSS variables & resets
│       └── components/
│           ├── FaceEmotion.tsx    # Live Webcam, Upload Image & Personal Dataset UI
│           └── VoiceEmotion.tsx   # MediaRecorder audio capture, WebM upload & player
└── PROJECT_TECHNICAL_REPORT.md   # Technical documentation
```

---

## 4. Frontend Technologies

- **Core**: React 18, Vite 8, TypeScript.
- **Styling**: Vanilla CSS3 (Glassmorphism design system, dark mode variables, CSS Grid).
- **APIs**: HTML5 `MediaRecorder` API, `navigator.mediaDevices.getUserMedia`, Canvas API (`HTMLCanvasElement`), File Input API (`input type="file"`).

---

## 5. Backend Technologies

- **Framework**: FastAPI, Uvicorn (ASGI web server).
- **Deep Learning**: PyTorch, HuggingFace `transformers` (`pipeline`, `AutoProcessor`, `AutoModelForImageClassification`, `AutoModelForAudioClassification`).
- **Computer Vision & Audio**: OpenCV (`opencv-python`), Librosa, `imageio-ffmpeg`.
- **Machine Learning**: Scikit-Learn (`GroupShuffleSplit`, `train_test_split`, `accuracy_score`, `classification_report`, `confusion_matrix`), Joblib, NumPy, Pillow.

---

## 6. Exact Models Used

| Modality | Model Name / Identifier | Architecture | Source |
| :--- | :--- | :--- | :--- |
| **Text** | `SamLowe/roberta-base-go_emotions` | RoBERTa-Base Transformer | HuggingFace Hub |
| **Face** | `trpakov/vit-face-expression` | Vision Transformer (ViT-Base) | HuggingFace Hub |
| **Voice (Primary)** | `Dpngtm/wav2vec2-emotion-recognition` | Wav2Vec2-Base Transformer | HuggingFace Hub |
| **Voice (Baseline)** | `CalibratedClassifierCV(SVC)` | RBF Kernel SVM (288 features) | Local (`voice_model.joblib`) |
| **Personal Face Model** | `personal_face_model.pth` | ViT Fine-Tuned Checkpoint | Local (`backend/personal_face_model.pth`) |

---

## 7. Facial Analysis: Webcam & Image Upload Pipeline

### A. Preprocessing Pipeline (Identical for Webcam & Uploaded Images)
- **Input Types**: Live webcam video frames (canvas blob) or uploaded static files (JPG, JPEG, PNG).
- **Handling Location**: Posted to `/api/analyze/face` in `backend/main.py` $\rightarrow$ processed by `predict_face_emotion(frame)` in `backend/face_emotion.py`.
- **Face Detection**: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`).
- **Face Cropping**: Detects and crops the largest/primary face bounding box ($frame[y:y+h, x:x+w]$).
- **Color & Size Conversion**: Converts BGR $\rightarrow$ RGB, converts to PIL Image, processes through `AutoImageProcessor.from_pretrained("trpakov/vit-face-expression")`.
- **Output Predictions**: All 7 canonical emotion classes (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`), prediction confidence, face detection boolean (`face_detected: True/False`), and face bounding box coordinates.
- **No-Face Warning**: If no face is detected in an uploaded photo, returns `face_detected: False` and displays a clear alert: *"⚠️ No face detected in uploaded image. Please upload a clear photo with a visible face."*

---

## 8. Personal Dataset Collection & Training Workflow

### A. Storage Location & Structure
Custom photos are stored in `backend/personal_face_dataset/` under 7 emotion subfolders:
```
backend/personal_face_dataset/
├── angry/
├── disgust/
├── fear/
├── happy/
├── sad/
├── surprise/
└── neutral/
```

### B. Separation of Functions
- **Normal Image Analysis**: Evaluates individual uploaded photos instantly via `/api/analyze/face` using pre-trained model without triggering training.
- **Personal Training**: Independent batch training workflow executed via script `backend/train_personal_face.py` or triggered via `POST /api/dataset/train`.

### C. Training & Data Leakage Prevention Pipeline (`backend/train_personal_face.py`)
1. **Inspection**: Scans all 7 emotion folders and counts images per emotion class.
2. **Train / Validation / Test Split**: Uses `train_test_split` (70% Train, 15% Validation, 15% Held-out Test with `stratify` and `random_state=42`). **Guarantees zero image overlap between training and testing sets**.
3. **Preprocessing**: Applies the exact same face detection & crop pipeline (`haarcascade_frontalface_default.xml` crop largest face $\rightarrow$ RGB $\rightarrow$ ViT image processor).
4. **Fine-Tuning**: Fine-tunes `trpakov/vit-face-expression` weights with PyTorch `DataLoader` and `AdamW` optimizer for 3 epochs.
5. **Empirical Held-Out Evaluation**: Evaluates model performance strictly on the held-out test set and reports:
   - Image count per emotion folder
   - Train, Validation, and Test sample counts
   - Test Accuracy score
   - Precision, Recall, Macro F1, Weighted F1 scores
   - Confusion Matrix
6. **Checkpoint Save**: Saves fine-tuned checkpoint to `backend/personal_face_model.pth`.

---

## 9. Actual Measured Performance Metrics

> [!IMPORTANT]
> **Confidence vs. Accuracy**: Model `confidence` refers to an individual instance's output softmax probability. Benchmark `accuracy` represents empirical classification performance on a held-out test dataset.

### A. Voice Models (Evaluated on RAVDESS Speaker-Independent Test Split)

1. **Local Baseline SVM Model (`train_voice_model.py`)**:
   - **Dataset**: RAVDESS (260 held-out test samples across Actors 1, 9, 12, 17, 19)
   - **Measured Accuracy**: **43.85%**

2. **Pretrained Wav2Vec2 (`Dpngtm/wav2vec2-emotion-recognition`)**:
   - **Dataset**: RAVDESS (260 held-out test samples across Actors 1, 9, 12, 17, 19)
   - **Measured Accuracy**: **75.38%**
   - **Macro F1 Score**: **0.74** | **Weighted F1 Score**: **0.74**

#### Per-Class Metrics for Wav2Vec2 on RAVDESS Test Set:
| Emotion Class | Precision | Recall | F1-Score | Test Support |
| :--- | :--- | :--- | :--- | :--- |
| `angry` | 0.90 | 0.90 | 0.90 | 40 |
| `disgust` | 0.94 | 0.82 | 0.88 | 40 |
| `fear` | 0.64 | 0.90 | 0.75 | 40 |
| `happy` | 0.79 | 0.47 | 0.59 | 40 |
| `neutral` | 0.61 | 1.00 | 0.75 | 20 |
| `sad` | 0.82 | 0.45 | 0.58 | 40 |
| `surprise` | 0.68 | 0.85 | 0.76 | 40 |
| **Overall Accuracy** | — | — | **75.38%** | **260** |

### B. Text Model (`SamLowe/roberta-base-go_emotions`)
- **Dataset**: GoEmotions Test Set (5,427 Reddit comments)
- **Published Benchmark F1**: ~0.47 macro F1 (28 classes), ~0.74 F1 on aggregated canonical emotions.

### C. Facial Model (`trpakov/vit-face-expression`)
- **Dataset**: AffectNet / FER2013 Test Set
- **Published Benchmark Accuracy**: ~72.5% across 7 basic expression classes.

### D. Overall Multimodal System Accuracy
- **Status**: **NOT scientifically measured** on a combined trimodal benchmark dataset (e.g., CMU-MOSEI) because no joint trimodal test set was evaluated end-to-end.

---

## 10. Multimodal Fusion Engine & Mathematics

The system utilizes **Confidence-Weighted Vector Fusion**:

1. **Filtering Active Modalities**:
   Modality $m \in M$ is active if its confidence $c_m > 0$, no error occurred, and face was detected (for vision).
2. **Probability Vector Aggregation**:
   For active modalities $m \in M$, each provides a normalized 7-class probability vector $P_m(e)$ and top confidence weight $w_m = c_m$:
   $$P_{\text{fused}}(e) = \frac{\sum_{m \in M} w_m \cdot P_m(e)}{\sum_{m \in M} w_m}$$
3. **Final Emotion**:
   $$\text{final\_emotion} = \arg\max_{e \in E} P_{\text{fused}}(e)$$
4. **Fusion Score**:
   $$\text{Fusion Score} = P_{\text{fused}}(\text{final\_emotion}) \quad (\text{range } 0.0 \text{ to } 1.0, \text{ NOT accuracy})$$
5. **Agreement Calculation**:
   Counts active modalities whose top individual prediction matches $\text{final\_emotion}$:
   $$\text{Agreement} = \text{f"{agreeing\_count}/{len(M)}"} \quad (\text{e.g., "3/3", "2/3", "1/2", "0/0"})$$

---

## 11. API Endpoint Reference

- `GET /`: Server health check.
- `POST /api/analyze/text`: JSON `{"text": "..."}` $\rightarrow$ Returns canonical emotion, raw emotion, confidence, and probability distribution.
- `POST /api/analyze/face`: Multipart Form `file` (JPEG/PNG) $\rightarrow$ Returns face detection status, bounding box, canonical emotion, confidence, and probabilities.
- `POST /api/analyze/voice`: Multipart Form `file` (WebM) $\rightarrow$ Converts WebM $\rightarrow$ WAV, returns canonical emotion, raw emotion, confidence, and probabilities.
- `POST /api/analyze/multimodal`: JSON `{"text_result": {...}, "face_result": {...}, "voice_result": {...}}` $\rightarrow$ Executes `fuse_modalities()` and returns fused decision.
- `GET /api/dataset/stats`: Returns image counts per emotion in `personal_face_dataset/`.
- `POST /api/dataset/upload_face`: Form fields `emotion` and `file` $\rightarrow$ Saves photo to `personal_face_dataset/{emotion}/`.
- `POST /api/dataset/train`: Triggers `train_personal_face.py` pipeline and returns split counts, test accuracy, classification report, and confusion matrix.

---

## 12. Essential Frontend Components

- `App.tsx`: Manages 2x2 dashboard layout, active modality states, client-side/server-side fusion triggers, and renders Card 1 (Text) & Card 4 (Emotional Indicator).
- `FaceEmotion.tsx`: Supports 3 input modes:
  1. **Live Webcam**: Keeps `<video>` mounted with `object-fit: contain`, grabs frame blobs via canvas, posts to `/api/analyze/face`, preserves last facial result after stopping camera.
  2. **Upload Image**: File picker for JPG/JPEG/PNG, displays image preview, sends file to `/api/analyze/face`, crops primary face, displays face detection status & clear alert if no face detected.
  3. **Personal Dataset**: Manages custom labelled photo collection & triggers dataset fine-tuning.
- `VoiceEmotion.tsx`: Controls microphone via `MediaRecorder`, records WebM audio blobs, posts to `/api/analyze/voice`, renders HTML5 audio playback player, and preserves last speech result after stopping recording.

---

## 13. Dependencies

### Python (`backend/requirements.txt` / virtualenv):
`fastapi`, `uvicorn`, `torch`, `transformers`, `opencv-python`, `librosa`, `imageio-ffmpeg`, `scikit-learn`, `joblib`, `numpy`, `pillow`.

### Node.js (`frontend/package.json`):
`react`, `react-dom`, `vite`, `typescript`, `@types/react`, `@types/react-dom`.

---

## 14. How to Run the Project Manually in VS Code

### Step 1: Open VS Code Terminal
Open VS Code in the project root directory (`mainproject1 - Copy`).

### Step 2: Start the Backend (Terminal 1)
```powershell
# Navigate to backend folder
cd backend

# Activate virtual environment and start FastAPI server
.\venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```
*Backend will start running at `http://127.0.0.1:8000`.*

### Step 3: Start the Frontend (Terminal 2)
Open a second terminal window in VS Code:
```powershell
# Navigate to frontend folder
cd frontend

# Start Vite dev server
npm run dev
```
*Frontend will start running at `http://localhost:5173/`.*

### Step 4: Run Personal Dataset Training Manually (Terminal 3)
```powershell
# Navigate to backend folder
cd backend

# Execute personal face dataset training script
.\venv\Scripts\python.exe train_personal_face.py
```

---

## 15. How to Test Each Feature in the Dashboard

1. **Text Analysis Test**:
   - In Card 1 (Text Analysis), type `"I am super happy and excited today!"`.
   - Click **Analyze Text**. Verify detected emotion is `happy` and confidence is displayed.
2. **Webcam Facial Analysis Test**:
   - In Card 2 (Facial Analysis), select **📷 Live Webcam** tab $\rightarrow$ click **📷 Start Camera**.
   - Smile into camera $\rightarrow$ verify expression detection $\rightarrow$ click **⏹ Stop Camera** (verify last result stays displayed).
3. **Uploaded Image Facial Analysis Test**:
   - Select **🖼️ Upload Image** tab $\rightarrow$ click **🖼️ Upload & Analyze Image**.
   - Select a JPG or PNG photo containing a face.
   - Verify image preview, face detection status (`Face Detected: Yes`), face cropping, and predicted emotion.
   - Select a photo without a face (e.g. landscape) $\rightarrow$ verify clear alert message: *"⚠️ No face detected in uploaded image."*
4. **Voice Analysis Test**:
   - In Card 3 (Speech Analysis), click **🎙️ Start Recording**.
   - Speak clearly into microphone: *"I feel great!"* $\rightarrow$ click **⏹ Stop Recording**.
   - Listen to recording playback and verify detected speech emotion.
5. **Multimodal Emotional Indicator Verification**:
   - Observe Card 4 (Emotional Indicator).
   - Verify it displays the **Fused Emotion**, **Fusion Score** (e.g., `88.5%`), **Agreement** (e.g., `3/3`), and individual modality chips.

---

## WHAT I SHOULD KNOW FOR MY PROJECT DEMO
*(10 Most Important Technical Points for your Guide Review)*

1. **Architecture**: 3-tier multimodal architecture: React/Vite frontend $\rightarrow$ FastAPI backend $\rightarrow$ HuggingFace Transformers $\rightarrow$ Confidence-Weighted Decision Fusion Engine.
2. **Three Modalities & Models**:
   - Text: `SamLowe/roberta-base-go_emotions`
   - Face: `trpakov/vit-face-expression`
   - Voice: `Dpngtm/wav2vec2-emotion-recognition`
3. **Facial Dual-Mode Capability**: Facial analysis supports both **Live Webcam** stream and **Static Image Upload** (JPG, JPEG, PNG). Both modes run through the exact same OpenCV Haar Cascade face detection & ViT classifier pipeline.
4. **Canonical Label Normalization**: Raw predictions from 28 GoEmotions text classes and speech models are normalized into **7 canonical emotions**: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`.
5. **Confidence vs. Accuracy**: Model confidence is single-instance output probability. Dataset accuracy is empirical benchmark correctness on a held-out test dataset.
6. **Measured Voice Accuracy**: On the RAVDESS speaker-independent held-out test split (260 samples across 5 held-out actors), Wav2Vec2 achieved **75.38% accuracy** (vs. **43.85%** for baseline SVM).
7. **Personal Dataset Workflow**: Custom labelled photos stored in `backend/personal_face_dataset/{emotion}/` folders. Fine-tuning script (`train_personal_face.py`) creates stratified 70/15/15 train/validation/test splits with zero data leakage, fine-tunes ViT, and reports test metrics & confusion matrix.
8. **Fusion Algorithm**: Computes confidence-weighted average probability vector across all active modalities: $P_{\text{fused}}(e) = \frac{\sum w_m P_m(e)}{\sum w_m}$, where weights $w_m$ are top confidence scores.
9. **Fusion Score & Agreement**: **Fusion Score** is the fused probability of the winning emotion (never called accuracy). **Agreement** is the fraction of active modalities that agree on the winning emotion (e.g., `3/3` or `2/3`).
10. **State Preservation & Resilience**: Stopping camera or mic retains last detected facial or speech result in state. Missing modalities (empty text, undetected face, silent audio) are automatically masked out of fusion calculation.
