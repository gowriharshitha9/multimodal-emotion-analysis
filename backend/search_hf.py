from huggingface_hub import HfApi

api = HfApi()
print("Searching for 'fer2013' on HF Hub...", flush=True)
datasets_list = list(api.list_datasets(search="fer2013", limit=20))
for d in datasets_list:
    print(f"ID: {d.id}, downloads: {getattr(d, 'downloads', 0)}", flush=True)

print("\nSearching for 'facial' on HF Hub...", flush=True)
datasets_list2 = list(api.list_datasets(search="facial", limit=20))
for d in datasets_list2:
    print(f"ID: {d.id}, downloads: {getattr(d, 'downloads', 0)}", flush=True)
