"""Rebuild Shade Triage's data files from Amazon Reviews 2023.

The review text is not in this repo. data/release/reviews_index.csv holds each
review's Amazon product ID and a SHA-256 fingerprint of its cleaned text (for
the rare supplement, of "product title. cleaned text", the form used in the
label files). This script looks up the products, streams the
Beauty_and_Personal_Care reviews, applies the same cleaning as
clean_and_resplit.py, keeps the reviews that match, and writes the full files.

Usage:  python rebuild_data.py --out data
The stream stops as soon as every review is found, but the rare-class
supplement may sit deep in the file, so a full run can take a while.
"""
import argparse, csv, glob, hashlib, html, json, os, re
from collections import Counter, defaultdict
from huggingface_hub import HfFileSystem

REPO = "datasets/McAuley-Lab/Amazon-Reviews-2023/raw"
REVIEWS = f"{REPO}/review_categories/Beauty_and_Personal_Care.jsonl"
META = f"{REPO}/meta_categories/meta_Beauty_and_Personal_Care.jsonl"
fp = lambda s: hashlib.sha256((s or "").strip().encode()).hexdigest()

def clean(s):
    s = html.unescape(s or "")
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

with open("data/release/reviews_index.csv", newline="") as f:
    index = list(csv.DictReader(f))
by_id = {r["id"]: r for r in index}
want_main, want_rare = defaultdict(list), defaultdict(list)
for r in index:
    (want_rare if r["split"] == "rare" else want_main)[(r["product"], r["text_sha256"])].append(r)

fs = HfFileSystem()
products = {r["product"] for r in index if r["product"]}
meta = {}
print(f"Looking up {len(products):,} products...")
with fs.open(META, "rb") as fh:
    for raw in fh:
        m = json.loads(raw)
        if m.get("parent_asin") in products:
            meta[m["parent_asin"]] = {"title": m.get("title") or "",
                                      "categories": m.get("categories") or []}
            if len(meta) == len(products):
                break
print(f"Found {len(meta):,} products")

found = {}
rare_full = {}  # exact stored text for rare rows
with fs.open(REVIEWS, "rb") as fh:
    for i, raw in enumerate(fh, 1):
        m = json.loads(raw)
        prod = m.get("parent_asin") or ""
        if prod in meta:
            text = clean(m.get("text"))
            for r in want_main.get((prod, fp(text)), []):
                found.setdefault(r["id"], text)
            # Rare rows were stored as "product title. review title. review text"
            rt = clean(m.get("title"))
            pt_raw = meta[prod]["title"]
            for pt in {pt_raw, clean(pt_raw), rt}:
                full = f"{pt}. {rt}. {text}"
                for r in want_rare.get((prod, fp(full)), []):
                    if r["id"] not in found:
                        found[r["id"]] = text
                        rare_full[r["id"]] = full
        if i % 500_000 == 0:
            print(f"scanned {i:,} reviews, found {len(found):,} of {len(index):,}")
        if len(found) == len(index):
            break
print(f"Found {len(found):,} of {len(index):,} reviews")

as_id = lambda s: int(s) if s.isdigit() else s
title_of = lambda i: meta.get(by_id[i]["product"], {}).get("title", "") if i in by_id else ""
clean_rows = []
for r in index:
    if r["split"] == "rare" or r["id"] not in found:
        continue
    p = meta.get(r["product"], {"title": "", "categories": []})
    clean_rows.append({"rating": float(r["rating"]), "title": p["title"], "text": found[r["id"]],
                       "product": r["product"], "categories": p["categories"],
                       "id": as_id(r["id"]), "split": r["split"]})
with open(os.path.join(args.out, "foundation_clean.jsonl"), "w") as f:
    for row in clean_rows:
        f.write(json.dumps(row) + "\n")
with open(os.path.join(args.out, "train_pool.jsonl"), "w") as f:
    for row in clean_rows:
        if row["split"] == "train":
            f.write(json.dumps(row) + "\n")
print("Splits:", dict(Counter(r["split"] for r in clean_rows)))

for p in sorted(glob.glob("data/release/*.csv")):
    name = os.path.basename(p)
    if name == "reviews_index.csv":
        continue
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = list(rows[0].keys())
    cols.insert(cols.index("rating") + 1, "text")
    for r in rows:
        if r["id"] in rare_full:
            r["text"] = rare_full[r["id"]]
        elif r["id"] in found:
            r["text"] = f"{title_of(r['id'])}. {found[r['id']]}"
        else:
            r["text"] = ""
    with open(os.path.join(args.out, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows, {sum(1 for r in rows if r['text'])} with text")
