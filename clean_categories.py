import json
from collections import Counter

rows = [json.loads(l) for l in open("data/foundation_reviews.jsonl")]

def ok(r):
    leaf = (r["categories"][-1] if r["categories"] else "").lower()
    return "primer" not in leaf and "brush" not in leaf

clean = [r for r in rows if ok(r)]
with open("data/foundation_reviews.jsonl", "w") as f:
    for r in clean:
        f.write(json.dumps(r) + "\n")

print(f"Kept {len(clean):,} of {len(rows):,}")
print("Products:", len({r['product'] for r in clean}))
print("Star ratings:", dict(sorted(Counter(r['rating'] for r in clean).items())))
