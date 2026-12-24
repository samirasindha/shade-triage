import csv
from collections import Counter

for name in ["data/dev_labeled.csv", "data/test_to_label.csv"]:
    rows = list(csv.DictReader(open(name, newline="")))
    rel = [r for r in rows if r["relevant"] == "yes"]
    print(f"\n=== {name}: {len(rows)} reviews ===")
    print("Relevant:", Counter(r["relevant"] for r in rows))
    print("Depth:", Counter(r["depth"] for r in rel))
    print("Undertone:", Counter(r["undertone"] for r in rel))
    print("Oxidizes:", Counter(r["oxidizes"] for r in rel))
    empty = [r["id"] for r in rows if not r["relevant"]]
    if empty:
        print("UNLABELED ids:", empty)
