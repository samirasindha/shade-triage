"""Find where training produces NaN: GPU (mps) with/without checkpointing, and CPU."""
import csv
import sys

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from finetuned import BASE_MODEL, LABELS, ShadeModel, collate, encode

base = sys.argv[1] if len(sys.argv) > 1 else BASE_MODEL
tok = AutoTokenizer.from_pretrained(base)
rows = [r for r in csv.DictReader(open("data/train_labeled.csv", newline="")) if r["relevant"] == "yes"][:6]


def trial(device, checkpointing):
    torch.manual_seed(0)
    model = ShadeModel(AutoModel.from_pretrained(base).float())
    if checkpointing:
        model.encoder.gradient_checkpointing_enable()
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    ce = nn.CrossEntropyLoss()
    for step, r in enumerate(rows, 1):
        ids, att = collate(tok, [encode(tok, r["text"])])
        out = model(ids.to(device), att.to(device))
        bad_out = any(not torch.isfinite(v).all() for v in out.values())
        y = torch.tensor([LABELS["undertone"].index(r["undertone"])], device=device)
        loss = ce(out["undertone"], y)
        opt.zero_grad()
        loss.backward()
        bad_grad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        print(f"  step {step}: loss {loss.item():.4f} | outputs ok: {not bad_out} | gradients ok: {not bad_grad}")
        if bad_out or bad_grad or not torch.isfinite(loss):
            return False
    return True


results = {}
if torch.backends.mps.is_available():
    print("GPU (mps), memory-saving ON:")
    results["mps + checkpointing"] = trial("mps", True)
    print("GPU (mps), memory-saving OFF:")
    results["mps, no checkpointing"] = trial("mps", False)
print("CPU:")
results["cpu"] = trial("cpu", False)
print("\nSUMMARY:", {k: ("healthy" if v else "BROKEN") for k, v in results.items()})
