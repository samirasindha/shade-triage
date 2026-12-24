"""Score a model against the hand labels.

Usage:
    python evaluate.py baseline dev            # tuning (allowed any time)
    python evaluate.py baseline test --final   # final run (logged)
    python evaluate.py baseline rare --final   # rare-class supplement (logged)

Definitions (written before any test results, see CONTRACT.md):
- Relevant: precision, recall and F1 for "yes" on all reviews.
- Depth, undertone, oxidizes: scored only on reviews whose GOLD label is
  relevant = yes. If the model says "not relevant", its depth and undertone
  count as "not_mentioned" and oxidizes as "no".
- Undertone macro F1 (PRIMARY) averages F1 over all 5 undertone classes.
- 95% confidence intervals from 1,000 bootstrap resamples (seed 0).
"""
import csv
import json
import os
import random
import sys
from datetime import datetime

SETS = {
    "dev": "data/dev_labeled.csv",
    "test": "data/test_to_label.csv",
    "rare": "data/rare_to_label.csv",
}
CLASSES = {
    "depth": ["too_light", "too_dark", "good", "not_mentioned"],
    "undertone": ["too_warm", "too_cool", "ashy", "good", "not_mentioned"],
    "oxidizes": ["yes", "no"],
}


def load_model(name):
    if name == "baseline":
        from baseline import predict
        return predict
    if name == "zeroshot":
        from zeroshot import predict
        return predict
    if name == "finetuned":
        from finetuned import predict
        return predict
    raise SystemExit(f"Unknown model: {name}")


def prf(gold, pred, cls):
    tp = sum(g == cls and p == cls for g, p in zip(gold, pred))
    fp = sum(g != cls and p == cls for g, p in zip(gold, pred))
    fn = sum(g == cls and p != cls for g, p in zip(gold, pred))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1, tp + fn


def macro_f1(gold, pred, classes):
    present = [c for c in classes if c in gold]
    return sum(prf(gold, pred, c)[2] for c in present) / len(present) if present else 0.0


def bootstrap(gold, pred, fn, n=1000, seed=0):
    rng = random.Random(seed)
    idx = list(range(len(gold)))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        vals.append(fn([gold[i] for i in s], [pred[i] for i in s]))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def confusion(gold, pred, classes):
    width = max(len(c) for c in classes) + 2
    lines = ["gold \\ pred".ljust(width) + "".join(c[:9].rjust(10) for c in classes)]
    for g in classes:
        row = [sum(1 for a, b in zip(gold, pred) if a == g and b == p) for p in classes]
        lines.append(g.ljust(width) + "".join(str(x).rjust(10) for x in row))
    return "\n".join(lines)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    final = "--final" in sys.argv
    if len(args) != 2 or args[1] not in SETS:
        raise SystemExit(__doc__)
    model_name, set_name = args
    if set_name in ("test", "rare") and not final:
        raise SystemExit(f"'{set_name}' is a held-out set. Tune on dev; add --final only for the real run.")

    predict = load_model(model_name)
    rows = list(csv.DictReader(open(SETS[set_name], newline="")))
    preds = [predict(r["text"]) for r in rows]

    report = {"model": model_name, "set": set_name, "n": len(rows),
              "time": datetime.now().isoformat(timespec="seconds")}
    out = [f"\n===== {model_name} on {set_name} ({len(rows)} reviews) ====="]

    g_rel = [r["relevant"] for r in rows]
    p_rel = [p["relevant"] for p in preds]
    pr, rc, f1, sup = prf(g_rel, p_rel, "yes")
    report["relevant"] = {"precision": pr, "recall": rc, "f1": f1}
    out.append(f"\nRELEVANT  precision {pr:.3f}  recall {rc:.3f}  F1 {f1:.3f}  (gold yes = {sup})")

    keep = [i for i, r in enumerate(rows) if r["relevant"] == "yes"]
    fallback = {"depth": "not_mentioned", "undertone": "not_mentioned", "oxidizes": "no"}
    for task, classes in CLASSES.items():
        gold = [rows[i][task] for i in keep]
        pred = [preds[i][task] if preds[i]["relevant"] == "yes" else fallback[task] for i in keep]
        if task == "oxidizes":
            p, r_, f, s = prf(gold, pred, "yes")
            lo, hi = bootstrap(gold, pred, lambda a, b: prf(a, b, "yes")[2])
            report[task] = {"precision": p, "recall": r_, "f1": f, "ci95": [lo, hi], "support": s}
            out.append(f"\nOXIDIZES  precision {p:.3f}  recall {r_:.3f}  F1 {f:.3f}  "
                       f"95% CI [{lo:.3f}, {hi:.3f}]  (gold yes = {s})")
            continue
        m = macro_f1(gold, pred, classes)
        lo, hi = bootstrap(gold, pred, lambda a, b: macro_f1(a, b, classes))
        tag = "  <-- PRIMARY" if task == "undertone" else ""
        out.append(f"\n{task.upper()}  macro F1 {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]{tag}")
        per = {}
        for c in classes:
            p, r_, f, s = prf(gold, pred, c)
            per[c] = {"precision": p, "recall": r_, "f1": f, "support": s}
            out.append(f"  {c:<14} precision {p:.3f}  recall {r_:.3f}  F1 {f:.3f}  (n={s})")
        out.append(confusion(gold, pred, classes))
        report[task] = {"macro_f1": m, "ci95": [lo, hi], "per_class": per}

    print("\n".join(out))
    os.makedirs("results", exist_ok=True)
    path = f"results/{model_name}_{set_name}.json"
    json.dump(report, open(path, "w"), indent=2)
    print(f"\nSaved {path}")

    # Save mistakes for error analysis (dev only, so the test set stays unseen)
    if set_name == "dev":
        with open(f"results/{model_name}_dev_errors.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "field", "gold", "pred", "text"])
            for r, p in zip(rows, preds):
                for field in ["relevant", "depth", "undertone", "oxidizes"]:
                    if r["relevant"] == "yes" or field == "relevant":
                        g = r[field]
                        q = p[field] if p["relevant"] == "yes" or field == "relevant" else fallback[field]
                        if g != q:
                            w.writerow([r["id"], field, g, q, r["text"]])
        print(f"Saved results/{model_name}_dev_errors.csv")

    if final:
        with open("results/final_runs.log", "a") as f:
            f.write(f"{report['time']}  {model_name}  {set_name}  "
                    f"undertone_macro_f1={report['undertone']['macro_f1']:.3f}\n")


if __name__ == "__main__":
    main()
