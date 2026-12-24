"""Build a rare-class supplement set: foundation reviews that mention pink/cool/ashy
problems, from NEW products that are not in train, dev or test.

Streams Amazon Reviews 2023 past the 2,468,539 reviews already scanned, keeps
candidates, looks up their product categories, filters to real foundations,
cleans the text, and writes data/rare_to_label.csv (150 reviews, unlabeled).
"""
import csv
import html
import json
import random
import re
from itertools import islice

from huggingface_hub import HfFileSystem, list_repo_files

REPO = "McAuley-Lab/Amazon-Reviews-2023"
ALREADY_SCANNED = 2_468_539
MAX_CANDIDATES = 1500
TARGET = 150

fs = HfFileSystem()
files = list_repo_files(REPO, repo_type="dataset")
review_path = [f for f in files if "review_categories" in f and "Beauty_and_Personal_Care" in f][0]
meta_path = [f for f in files if "meta_categories" in f and "Beauty_and_Personal_Care" in f][0]

# Products already used anywhere, so the supplement has no leakage
used = {json.loads(l)["product"] for l in open("data/foundation_reviews.jsonl")}

RARE = re.compile(
    r"too pink|pinkish|pulls? pink|pink undertone|pink tone|turn(?:s|ed)? pink"
    r"|\bashy\b|ashen|chalky|gr[ae]yish|\bgr[ae]y\b|too cool|ruddy|too red|red undertone",
    re.I,
)

# 1. Stream reviews past what we already scanned and keep rare candidates
cands, seen = [], 0
with fs.open(f"datasets/{REPO}/{review_path}", "rb") as fh:
    for raw in islice(fh, ALREADY_SCANNED, None):
        seen += 1
        r = json.loads(raw)
        text = f"{r.get('title') or ''} {r.get('text') or ''}"
        if r.get("parent_asin") in used:
            continue
        if "foundation" in text.lower() and RARE.search(text):
            cands.append({"rating": r.get("rating"), "title": r.get("title"),
                          "text": r.get("text"), "product": r.get("parent_asin")})
        if seen % 500_000 == 0:
            print(f"scanned {seen:,} more reviews, candidates {len(cands):,}")
        if len(cands) >= MAX_CANDIDATES:
            break
print(f"Candidates: {len(cands):,} after scanning {seen:,} more reviews")

# 2. Look up product categories
wanted = {c["product"] for c in cands}
info, pseen = {}, 0
with fs.open(f"datasets/{REPO}/{meta_path}", "rb") as fh:
    for raw in fh:
        pseen += 1
        m = json.loads(raw)
        if m.get("parent_asin") in wanted:
            info[m["parent_asin"]] = {"ptitle": m.get("title") or "",
                                      "categories": m.get("categories") or []}
            if len(info) == len(wanted):
                break
        if pseen % 200_000 == 0:
            print(f"scanned {pseen:,} products, found {len(info):,} of {len(wanted):,}")

EXCLUDE = re.compile(
    r"mixer|mixing|spatula|shade adjust|hue shifter|cover drops|glow boosting"
    r"|foundation corrector|white (?:liquid )?foundation"
    r"|\bnail|gel polish|manicure|pedicure|basecoat",
    re.I,
)


def is_foundation(p):
    leaf = (p["categories"][-1] if p["categories"] else "").lower()
    if "primer" in leaf or "brush" in leaf:
        return False
    if EXCLUDE.search(p["ptitle"]):
        return False
    cats = " > ".join(p["categories"]).lower()
    return "foundation" in cats or "cc cream" in cats or (
        "foundation" in p["ptitle"].lower()
        and not any(b in p["ptitle"].lower() for b in ["brush", "sponge", "wig", "hair", "blush"]))


def clean(s):
    s = html.unescape(s or "")
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", s).strip()


keep = [c for c in cands if c["product"] in info and is_foundation(info[c["product"]])]

# 3. Max 3 reviews per product so a few products don't dominate
random.seed(44)
random.shuffle(keep)
per_prod, chosen = {}, []
for c in keep:
    if per_prod.get(c["product"], 0) >= 3:
        continue
    per_prod[c["product"]] = per_prod.get(c["product"], 0) + 1
    chosen.append(c)
    if len(chosen) >= TARGET:
        break

# 4. Write the file to label (ids start at 100000 so they never clash)
with open("data/rare_to_label.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "rating", "text", "relevant", "depth", "undertone", "oxidizes"])
    for i, c in enumerate(chosen):
        title = clean(info[c["product"]]["ptitle"]) or clean(c["title"])
        w.writerow([100000 + i, int(c["rating"] or 0),
                    f"{title}. {clean(c['title'])}. {clean(c['text'])}", "", "", "", ""])

with open("data/rare_supplement_meta.jsonl", "w") as f:
    for i, c in enumerate(chosen):
        f.write(json.dumps({"id": 100000 + i, "product": c["product"],
                            "categories": info[c["product"]]["categories"]}) + "\n")

print(f"\nFoundation candidates: {len(keep):,}")
print(f"Written to label: {len(chosen)} reviews from {len(per_prod)} new products")
print("Overlap with existing products:", len(set(per_prod) & used), "(should be 0)")
