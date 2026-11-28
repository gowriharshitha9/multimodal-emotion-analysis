import sys
import torch
import transformers
from datasets import load_dataset

print("Python version:", sys.version, flush=True)
print("PyTorch version:", torch.__version__, flush=True)

print("\n--- Testing GoEmotions dataset loading ---", flush=True)
try:
    ds_text = load_dataset("google-research-datasets/go_emotions", "raw", split="test")
    print("GoEmotions (raw) loaded. Test set count:", len(ds_text), flush=True)
    print("Sample keys:", ds_text[0].keys(), flush=True)
    print("Sample text:", ds_text[0]["text"], flush=True)
except Exception as e:
    print("Failed loading go_emotions (raw):", e, flush=True)

print("\n--- Testing FER2013 dataset loading ---", flush=True)
fer_options = [
    "clip-benchmark/test-FER2013",
    "dima806/facial_emotions_image_dataset",
    "timm/fer2013",
    "biorxiv/fer2013"
]

for repo in fer_options:
    try:
        print(f"Trying load_dataset('{repo}')...", flush=True)
        ds_face = load_dataset(repo)
        print(f"SUCCESS: {repo} loaded. Splits: {list(ds_face.keys())}", flush=True)
        split_name = "test" if "test" in ds_face else list(ds_face.keys())[0]
        sample = ds_face[split_name][0]
        print(f"Split '{split_name}' count: {len(ds_face[split_name])}", flush=True)
        print("Sample keys:", sample.keys(), flush=True)
        break
    except Exception as e:
        print(f"Failed {repo}: {e}", flush=True)
