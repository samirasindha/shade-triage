import csv
for name in ["data/dev_labeled.csv", "data/test_to_label.csv"]:
    rows = list(csv.DictReader(open(name, newline="")))
    hits = [r for r in rows if r["depth"] == "good" and r["undertone"] == "not_mentioned"]
    print(f"\n=== {name}: {len(hits)} reviews with depth=good, undertone=not_mentioned ===\n")
    for r in hits[:15]:
        print(f"id {r['id']}: {r['text'][:220]}\n")
