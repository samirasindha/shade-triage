"""Tune zero-shot cutoffs on the DEV set only.

Uses cached scores (run `python evaluate.py zeroshot dev` first). Searches a
coarse grid (0.1 steps) so the cutoffs can't over-fit dev's 97 reviews (ties go
to the value closest to 0.5), then saves them to results/zs_thresholds.json.
"""
import csv
import itertools
import json

from evaluate import CLASSES, macro_f1, prf
from zeroshot import THRESHOLDS_FILE, decide, scores

rows = list(csv.DictReader(open("data/dev_labeled.csv", newline="")))
S = [scores(r["text"]) for r in rows]
GRID = [0.01, 0.02, 0.05] + [round(x * 0.1, 1) for x in range(1, 10)]
FALLBACK = {"depth": "not_mentioned", "undertone": "not_mentioned", "oxidizes": "no"}


def task_score(t, task):
    preds = [decide(s, t) for s in S]
    if task == "relevant":
        return prf([r["relevant"] for r in rows], [p["relevant"] for p in preds], "yes")[2]
    keep = [i for i, r in enumerate(rows) if r["relevant"] == "yes"]
    gold = [rows[i][task] for i in keep]
    pred = [preds[i][task] if preds[i]["relevant"] == "yes" else FALLBACK[task] for i in keep]
    if task == "oxidizes":
        return prf(gold, pred, "yes")[2]
    return macro_f1(gold, pred, CLASSES[task])


t = {"relevant": 0.5, "depth_problem": 0.5, "tone_problem": 0.5, "good": 0.5, "oxidizes": 0.5}

# 1. Relevance cutoff
t["relevant"] = max(GRID, key=lambda v: (task_score({**t, "relevant": v}, "relevant"), -abs(v - 0.5)))
# 2. Undertone (PRIMARY): problem cutoff and good cutoff together
best = max(itertools.product(GRID, GRID),
           key=lambda vg: (task_score({**t, "tone_problem": vg[0], "good": vg[1]}, "undertone"),
                          -abs(vg[0] - 0.5) - abs(vg[1] - 0.5)))
t["tone_problem"], t["good"] = best
# 3. Depth problem cutoff (keeps the same "good" cutoff)
t["depth_problem"] = max(GRID, key=lambda v: (task_score({**t, "depth_problem": v}, "depth"), -abs(v - 0.5)))
# 4. Oxidizes (dev has only 1 example, so keep the default unless clearly better)
ox = max(GRID, key=lambda v: task_score({**t, "oxidizes": v}, "oxidizes"))
if task_score({**t, "oxidizes": ox}, "oxidizes") > task_score(t, "oxidizes"):
    t["oxidizes"] = ox

json.dump(t, open(THRESHOLDS_FILE, "w"), indent=2)
print("Chosen cutoffs:", t)
for task in ["relevant", "depth", "undertone", "oxidizes"]:
    print(f"  dev {task}: {task_score(t, task):.3f}")
print(f"Saved {THRESHOLDS_FILE}")
