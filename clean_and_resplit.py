"""Clean review text, remove mixing and nail products, and rebuild the test set.

Keeps the exact same product split as make_splits.py (seed 42), keeps your
dev labels, and rebuilds the (still unlabeled) test set without excluded items.
"""
import csv
import html
import json
import random
import re

# 1. Load the same file make_splits.py used, with the same ids
rows = [json.loads(l) for l in open("data/foundation_reviews.jsonl")]
for i, r in enumerate(rows):
    r["id"] = i

# 2. Recreate the exact product split from make_splits.py
random.seed(42)
products = sorted({r["product"] for r in rows})
random.shuffle(products)
n = len(products)
test_p = set(products[: int(n * 0.20)])
dev_p = set(products[int(n * 0.20): int(n * 0.27)])


# 3. Clean text: decode &#34; etc, turn <br /> into spaces, tidy whitespace
def clean(s):
    s = html.unescape(s or "")
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


for r in rows:
    r["title"] = clean(r["title"])
    r["text"] = clean(r["text"])

# 4. Exclude mixing products and nail products (decided 2026-12-11)
EXCLUDE = re.compile(
    r"mixer|mixing|spatula|shade adjust|hue shifter|cover drops|glow boosting"
    r"|foundation corrector|white (?:liquid )?foundation"
    r"|\bnail|gel polish|manicure|pedicure|basecoat",
    re.I,
)


def excluded(r):
    return bool(EXCLUDE.search(r["title"]))


removed = [r for r in rows if excluded(r)]
kept = [r for r in rows if not excluded(r)]

print(f"Removed {len(removed)} reviews from {len({r['product'] for r in removed})} products:")
for t in sorted({r["title"][:90] for r in removed}):
    print("  -", t)

# 5. Save the clean full dataset with each review's split
for r in kept:
    r["split"] = "test" if r["product"] in test_p else "dev" if r["product"] in dev_p else "train"
with open("data/foundation_clean.jsonl", "w") as f:
    for r in kept:
        f.write(json.dumps(r) + "\n")

# 6. Dev: keep your labels, drop excluded rows, use the cleaned text
by_id = {r["id"]: r for r in kept}
FIELDS = ["id", "rating", "text", "relevant", "depth", "undertone", "oxidizes"]
dev_rows = list(csv.DictReader(open("data/dev_to_label.csv", newline="")))
dev_keep = []
for d in dev_rows:
    r = by_id.get(int(d["id"]))
    if r is None:
        continue
    d["text"] = f"{r['title']}. {r['text']}"
    dev_keep.append(d)
with open("data/dev_labeled.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(dev_keep)

# 7. Test: rebuild 400 from the same test products (test is still unlabeled)
already = list(csv.DictReader(open("data/test_to_label.csv", newline="")))
if any(row["relevant"] for row in already):
    raise SystemExit("Stopped: test_to_label.csv already has labels. Not overwriting it.")

rare = re.compile(r"\b(?:pink|red|ashy|gr[ae]y)\b|oxidi[sz]|turn(?:s|ed)? orange", re.I)
random.seed(43)


def pick(pool, k):
    pool = pool[:]
    random.shuffle(pool)
    rare_ones = [r for r in pool if rare.search(f"{r['title']} {r['text']}")]
    rare_ids = {r["id"] for r in rare_ones}
    low = [r for r in pool if r["rating"] <= 3 and r["id"] not in rare_ids]
    chosen = rare_ones[: int(k * 0.35)]
    chosen += low[: int(k * 0.65) - len(chosen)]
    chosen_ids = {r["id"] for r in chosen}
    rest = [r for r in pool if r["id"] not in chosen_ids]
    chosen += rest[: k - len(chosen)]
    return chosen[:k]


test = pick([r for r in kept if r["split"] == "test"], 400)
with open("data/test_to_label.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(FIELDS)
    for r in test:
        w.writerow([r["id"], int(r["rating"]), f"{r['title']}. {r['text']}", "", "", "", ""])

train = [r for r in kept if r["split"] == "train"]
with open("data/train_pool.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(r) + "\n")

# 8. Summary and leakage checks
print(f"\nClean dataset: {len(kept):,} reviews")
print(f"Dev labeled: {len(dev_keep)} (removed {len(dev_rows) - len(dev_keep)} excluded)")
print(f"Test to label: {len(test)}")
print(f"Train pool: {len(train):,}")
test_prods = {by_id[int(x['id'])]['product'] for x in csv.DictReader(open('data/test_to_label.csv'))}
dev_prods = {by_id[int(x['id'])]['product'] for x in dev_keep}
print("Product overlap test/dev:", len(test_prods & dev_prods), "(should be 0)")
print("Leftover &#34; or <br in test text:",
      sum(('&#34;' in r['text'] or '<br' in r['text']) for r in test), "(should be 0)")
