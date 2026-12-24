"""Write meta/model_revisions.csv: the Hugging Face commit (snapshot) of every model and dataset in the local caches."""
import csv
import glob
import os

roots = [os.environ.get("HF_HOME", ""), r"D:\hf_cache", os.path.expanduser(r"~\.cache\huggingface")]
rows = set()
for r in roots:
    hub = os.path.join(r, "hub")
    for d in glob.glob(os.path.join(hub, "*--*")):
        kind, _, name = os.path.basename(d).partition("--")
        snaps = os.path.join(d, "snapshots")
        if os.path.isdir(snaps):
            for s in os.listdir(snaps):
                rows.add((kind.rstrip("s"), name.replace("--", "/"), s))
os.makedirs("meta", exist_ok=True)
with open(os.path.join("meta", "model_revisions.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["type", "repo", "revision"])
    w.writerows(sorted(rows))
for r in sorted(rows):
    print(*r)
