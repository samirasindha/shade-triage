"""Train the fine-tuned Shade Triage model.

Trains on data/train_labeled.csv (Claude-labeled TRAINING reviews, never dev/test/rare).
After each epoch it scores DEV undertone macro F1 and keeps the best epoch.
Saves to models/finetuned/. Run with: caffeinate -i python train_finetune.py
"""
import csv
import json
import math
import os
import random
import sys
import time

import torch
from torch import nn

from evaluate import CLASSES, macro_f1
from finetuned import (BASE_MODEL, LABELS, SAVE_DIR, ShadeModel, collate, device, encode,
                       to_labels)

SEED, EPOCHS, BATCH, ACCUM, LR = 42, 10, 1, 8, 3e-5
base = sys.argv[1] if len(sys.argv) > 1 else BASE_MODEL

random.seed(SEED)
torch.manual_seed(SEED)

from transformers import AutoModel, AutoTokenizer

tok = AutoTokenizer.from_pretrained(base)
model = ShadeModel(AutoModel.from_pretrained(base).float())
model.encoder.gradient_checkpointing_enable()
dev = device()
model.to(dev)
print(f"Training on {dev}")

train = list(csv.DictReader(open("data/train_labeled.csv", newline="")))
dev_rows = list(csv.DictReader(open("data/dev_labeled.csv", newline="")))
for r in train + dev_rows:
    r["ids"] = encode(tok, r["text"])


def targets(r):
    t = {"relevant": LABELS["relevant"].index(r["relevant"])}
    for k in ["depth", "undertone", "oxidizes"]:
        t[k] = LABELS[k].index(r[k]) if r["relevant"] == "yes" else -100  # -100 = ignore
    return t


# Rare classes get extra weight (inverse square root of how common they are)
def class_weights(task):
    counts = [sum(1 for r in train if r["relevant"] == "yes" and r[task] == c) for c in LABELS[task]]
    w = [1.0 / max(c, 1) for c in counts]  # round 2: full inverse frequency
    m = sum(w) / len(w)
    return torch.tensor([x / m for x in w], dtype=torch.float)


loss_fns = {k: nn.CrossEntropyLoss(weight=class_weights(k).to(dev), ignore_index=-100)
            for k in ["depth", "undertone", "oxidizes"]}
loss_fns["relevant"] = nn.CrossEntropyLoss()

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * math.ceil(len(train) / (BATCH * ACCUM))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * steps))) * max(0.0, (steps - s) / steps))


@torch.no_grad()
def score_dev():
    model.eval()
    preds = []
    for i in range(0, len(dev_rows), 8):
        chunk = dev_rows[i:i + 8]
        ids, att = collate(tok, [r["ids"] for r in chunk])
        out = model(ids.to(dev), att.to(dev))
        for j in range(len(chunk)):
            preds.append(to_labels({k: v[j].cpu() for k, v in out.items()}))
    model.train()
    keep = [i for i, r in enumerate(dev_rows) if r["relevant"] == "yes"]
    gold = [dev_rows[i]["undertone"] for i in keep]
    pred = [preds[i]["undertone"] if preds[i]["relevant"] == "yes" else "not_mentioned" for i in keep]
    return macro_f1(gold, pred, CLASSES["undertone"])


os.makedirs(SAVE_DIR, exist_ok=True)
best, best_epoch, history = -1.0, 0, []
model.train()
for epoch in range(1, EPOCHS + 1):
    random.shuffle(train)
    start, total = time.time(), 0.0
    for b, i in enumerate(range(0, len(train), BATCH)):
        chunk = train[i:i + BATCH]
        ids, att = collate(tok, [r["ids"] for r in chunk])
        out = model(ids.to(dev), att.to(dev))
        loss = 0.0
        for k, fn in loss_fns.items():
            y = torch.tensor([targets(r)[k] for r in chunk], device=dev)
            if (y != -100).any():
                loss = loss + fn(out[k], y)
        (loss / ACCUM).backward()
        total += loss.detach().item()
        if (b + 1) % ACCUM == 0 or i + BATCH >= len(train):
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    f1 = score_dev()
    history.append({"epoch": epoch, "train_loss": total / (b + 1), "dev_undertone_macro_f1": f1})
    print(f"epoch {epoch}: train loss {total / (b + 1):.3f} | dev undertone macro F1 {f1:.3f} | {time.time() - start:.0f}s")
    if f1 > best:
        best, best_epoch = f1, epoch
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "weights.pt"))
        tok.save_pretrained(SAVE_DIR)
        print("  saved (best so far)")

json.dump({"base_model": base, "best_epoch": best_epoch, "best_dev_undertone_macro_f1": best,
           "seed": SEED, "epochs": EPOCHS, "lr": LR, "batch": BATCH * ACCUM,
           "train_size": len(train), "history": history},
          open(os.path.join(SAVE_DIR, "meta.json"), "w"), indent=2)
print(f"Done. Best epoch {best_epoch}, dev undertone macro F1 {best:.3f}. Saved to {SAVE_DIR}/")
