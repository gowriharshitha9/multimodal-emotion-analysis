import sys
from datasets import get_dataset_config_names, load_dataset

print("Checking go_emotions configs...", flush=True)
try:
    configs = get_dataset_config_names("google-research-datasets/go_emotions")
    print("google-research-datasets/go_emotions configs:", configs, flush=True)
    for c in configs:
        ds = load_dataset("google-research-datasets/go_emotions", c)
        print(f"Config '{c}' splits:", list(ds.keys()), flush=True)
        if "test" in ds:
            print(f"  test count: {len(ds['test'])}, sample: {ds['test'][0]}", flush=True)
except Exception as e:
    print("Error checking go_emotions:", e, flush=True)

print("\nSearching for fer2013 repositories on HF...", flush=True)
fer_repos = [
    "jonatasgrosman/fer2013",
    "bhavya02/fer2013",
    "Ankur3006/fer2013",
    "Tariq/fer2013",
    "Hemant/fer2013",
    "Rajesh/fer2013",
    "dima806/facial_emotions_image_dataset",
    "Ozgur/fer2013",
    "shivam/fer2013",
    "datasets/fer2013",
    "fer2013"
]

for repo in fer_repos:
    try:
        ds = load_dataset(repo)
        print(f"SUCCESS: {repo} -> splits: {list(ds.keys())}", flush=True)
        for s in ds.keys():
            print(f"  {s}: count={len(ds[s])}, sample keys={list(ds[s][0].keys())}", flush=True)
            if "label" in ds[s][0]:
                print(f"  label example: {ds[s][0]['label']}", flush=True)
            if "emotion" in ds[s][0]:
                print(f"  emotion example: {ds[s][0]['emotion']}", flush=True)
        break
    except Exception as e:
        print(f"Repo {repo} failed: {e}", flush=True)
