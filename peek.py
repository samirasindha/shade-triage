import json, random

rows = [json.loads(l) for l in open("data/amazon_foundation_shade.jsonl")]
low = [r for r in rows if r["rating"] and r["rating"] <= 3]
print(f"{len(low)} reviews rated 1-3 stars\n")

random.seed(7)
for i, r in enumerate(random.sample(low, 30), 1):
    text = f"{r['title']}. {r['text']}".replace("\n", " ")
    print(f"{i}. [{int(r['rating'])} stars] {text[:250]}\n")
