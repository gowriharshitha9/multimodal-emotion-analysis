import sys
from datasets import load_dataset

repos = [
    "AutumnQiu/fer2013",
    "chitradrishti/fer2013",
    "Jeneral/fer-2013",
    "haideraltahan/wds_fer2013",
    "Aaryan333/fer2013_train_publicTest_privateTest"
]

for r in repos:
    print(f"\n--- Checking {r} ---", flush=True)
    try:
        ds = load_dataset(r)
        print(f"SUCCESS {r}: splits={list(ds.keys())}", flush=True)
        split = "test" if "test" in ds else list(ds.keys())[0]
        print(f"  split '{split}' len={len(ds[split])}", flush=True)
        print(f"  sample={ds[split][0]}", flush=True)
    except Exception as e:
        print(f"Failed {r}: {e}", flush=True)
