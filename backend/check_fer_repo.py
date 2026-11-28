from datasets import load_dataset

print("Testing Jeneral/fer-2013...", flush=True)
try:
    ds = load_dataset("Jeneral/fer-2013")
    print("SUCCESS Jeneral/fer-2013:", list(ds.keys()), flush=True)
    for k in ds.keys():
        print(f"  {k} count: {len(ds[k])}, sample: {ds[k][0]}", flush=True)
except Exception as e:
    print("Failed Jeneral/fer-2013:", e, flush=True)

print("Testing Aaryan333/fer2013_train_publicTest_privateTest...", flush=True)
try:
    ds2 = load_dataset("Aaryan333/fer2013_train_publicTest_privateTest")
    print("SUCCESS Aaryan333:", list(ds2.keys()), flush=True)
    for k in ds2.keys():
        print(f"  {k} count: {len(ds2[k])}, sample: {ds2[k][0]}", flush=True)
except Exception as e:
    print("Failed Aaryan333:", e, flush=True)
