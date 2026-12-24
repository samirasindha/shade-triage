import csv, re, shutil

for name in ["data/dev_labeled.csv", "data/test_to_label.csv"]:
    shutil.copy(name, name.replace(".csv", "_before_rule1_fix.csv"))
    rows = list(csv.DictReader(open(name, newline="")))
    fixed, held = 0, []
    for r in rows:
        if r["depth"] == "good" and r["undertone"] == "not_mentioned":
            if re.search(r"undertone|under tone", r["text"], re.I):
                held.append(r)
            else:
                r["undertone"] = "good"
                fixed += 1
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n=== {name}: changed {fixed} to undertone=good, held {len(held)} for review ===")
    for r in held:
        m = re.search(r".{0,120}(undertone|under tone).{0,120}", r["text"], re.I)
        print(f"\nid {r['id']}: ...{m.group(0)}...")
