import json, random, re, csv

random.seed(42)
rows = [json.loads(l) for l in open("data/foundation_reviews.jsonl")]
for i, r in enumerate(rows):
    r["id"] = i

products = sorted({r["product"] for r in rows})
random.shuffle(products)
n = len(products)
test_p = set(products[: int(n * 0.20)])
dev_p = set(products[int(n * 0.20): int(n * 0.27)])

rare = re.compile(r"\b(?:pink|red|ashy|gr[ae]y|oxidi[sz]|turn(?:s|ed)? orange)", re.I)

def pick(pool, k):
    pool = pool[:]
    random.shuffle(pool)
    rare_ones = [r for r in pool if rare.search(f"{r['title']} {r['text']}")]
    low = [r for r in pool if r["rating"] <= 3 and r not in rare_ones]
    rest = [r for r in pool if r not in rare_ones and r not in low]
    chosen = rare_ones[: int(k * 0.35)]
    chosen += low[: int(k * 0.65) - len(chosen)]
    chosen += [r for r in rest if r not in chosen][: k - len(chosen)]
    return chosen[:k]

test = pick([r for r in rows if r["product"] in test_p], 400)
dev = pick([r for r in rows if r["product"] in dev_p], 100)
train = [r for r in rows if r["product"] not in test_p | dev_p]

for name, data in [("test", test), ("dev", dev)]:
    with open(f"data/{name}_to_label.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "rating", "text", "relevant", "depth", "undertone", "oxidizes"])
        for r in data:
            text = f"{r['title']}. {r['text']}".replace("\n", " ")
            w.writerow([r["id"], int(r["rating"]), text, "", "", "", ""])

with open("data/train_pool.jsonl", "w") as f:
    for r in train:
        f.write(json.dumps(r) + "\n")

print(f"Products: test {len(test_p)}, dev {len(dev_p)}, train {n - len(test_p) - len(dev_p)}")
print(f"Reviews to label: test {len(test)}, dev {len(dev)}")
print(f"Unlabeled train pool: {len(train)}")
overlap = {r['product'] for r in test} & {r['product'] for r in dev}
print("Product overlap between test and dev:", len(overlap), "(should be 0)")
