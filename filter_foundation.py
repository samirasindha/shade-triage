import json
from collections import Counter
from huggingface_hub import list_repo_files, HfFileSystem

REPO = "McAuley-Lab/Amazon-Reviews-2023"
files = list_repo_files(REPO, repo_type="dataset")
meta_path = [f for f in files if "meta_categories" in f and "Beauty_and_Personal_Care" in f][0]
print("Using:", meta_path)

reviews = [json.loads(l) for l in open("data/amazon_foundation_shade.jsonl")]
wanted = {r["product"] for r in reviews}
print(f"Looking up {len(wanted):,} products...")

fs = HfFileSystem()
info, seen = {}, 0
with fs.open(f"datasets/{REPO}/{meta_path}", "rb") as fh:
    for raw in fh:
        seen += 1
        m = json.loads(raw)
        if m.get("parent_asin") in wanted:
            info[m["parent_asin"]] = {"title": m.get("title") or "",
                                      "categories": m.get("categories") or []}
            if len(info) == len(wanted):
                break
        if seen % 100_000 == 0:
            print(f"scanned {seen:,} products, found {len(info):,}")

def is_foundation(p):
    cats = " > ".join(p["categories"]).lower()
    title = p["title"].lower()
    if "foundation" in cats:
        return True
    bad = ["brush", "sponge", "blender", "wig", "hair", "primer", "blush"]
    return "foundation" in title and not any(b in title for b in bad)

kept = [r | info[r["product"]] for r in reviews
        if r["product"] in info and is_foundation(info[r["product"]])]

with open("data/foundation_reviews.jsonl", "w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")

print(f"\nFound details for {len(info):,} of {len(wanted):,} products")
print(f"Kept {len(kept):,} of {len(reviews):,} reviews as real foundation")
print("Products kept:", len({r['product'] for r in kept}))
print("Star ratings:", dict(sorted(Counter(r['rating'] for r in kept).items())))
print("\nTop categories:")
for c, n in Counter(" > ".join(r["categories"]) for r in kept).most_common(8):
    print(f"  {n:5}  {c or '(none listed)'}")
