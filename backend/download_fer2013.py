import sys
import os
import torch
import numpy as np
from PIL import Image

print("Testing loading FER2013 from HuggingFace dataset repos...", flush=True)

# Try repo 1: clip-benchmark/wds_fer2013 or Aaryan333 or AutumnQiu or timm
from datasets import load_dataset

target_repo = None
ds = None

for repo in ["Aaryan333/fer2013_train_publicTest_privateTest", "AutumnQiu/fer2013", "haideraltahan/wds_fer2013"]:
    try:
        print(f"Loading {repo}...", flush=True)
        ds = load_dataset(repo)
        target_repo = repo
        print(f"Successfully loaded {repo}!", flush=True)
        print("Splits:", list(ds.keys()), flush=True)
        break
    except Exception as e:
        print(f"Failed {repo}: {e}", flush=True)

if ds is not None:
    test_split_name = "test" if "test" in ds else ("privateTest" if "privateTest" in ds else list(ds.keys())[0])
    test_ds = ds[test_split_name]
    print(f"Using split '{test_split_name}' with {len(test_ds)} samples.", flush=True)
    sample = test_ds[0]
    print("Sample keys:", list(sample.keys()), flush=True)
    print("Sample:", {k: type(v).__name__ for k, v in sample.items()}, flush=True)
