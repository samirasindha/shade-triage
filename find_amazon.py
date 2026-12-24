import json, re
from collections import Counter
from datasets import load_dataset

URL = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories/Beauty_and_Personal_Care.jsonl"
ds = load_dataset("json", data_files=URL, split="train", streaming=True)

shade = re.compile(r"\b(?:shade|orange|pink|ashy|gr[ae]y|undertone|too light|too dark|oxidi[sz]|match(?:ed|es)?|yellow)", re.I)
OUT = "data/amazon_foundation_shade.jsonl"
kept, seen, ratings, products = 0, 0, Counter(), set()

with open(OUT, "w") as f:
    for r in ds:
        seen += 1
        text = f"{r.get('title') or ''} {r.get('text') or ''}"
        if "foundation" in text.lower() and shade.search(text):
            row = {"rating": r.get("rating"), "title": r.get("title"),
                   "text": r.get("text"), "product": r.get("parent_asin")}
            f.write(json.dumps(row) + "\n")
            f.flush()
            kept += 1
            ratings[row["rating"]] += 1
            products.add(row["product"])
        if seen % 200_000 == 0:
            print(f"scanned {seen:,} reviews, kept {kept:,}")
        if kept >= 5000:
            break

print(f"\nDone. Scanned {seen:,}, kept {kept:,} from {len(products):,} products")
print("Star ratings:", dict(sorted(ratings.items())))
