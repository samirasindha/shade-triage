"""Fine-tuned model for Shade Triage.

One shared text encoder (starting from the zero-shot model's weights, already
downloaded) with four small output heads: relevant, depth, undertone, oxidizes.
Trained by train_finetune.py on Claude-labeled TRAINING reviews only; the best
epoch is chosen on DEV; test and rare are scored once with --final.
"""
import json
import os

import torch
from torch import nn

BASE_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
SAVE_DIR = "models/finetuned"
MAX_TOKENS = 256  # long reviews keep their beginning AND end

LABELS = {
    "relevant": ["no", "yes"],
    "depth": ["too_light", "too_dark", "good", "not_mentioned"],
    "undertone": ["too_warm", "too_cool", "ashy", "good", "not_mentioned"],
    "oxidizes": ["no", "yes"],
}


class ShadeModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({k: nn.Linear(size, len(v)) for k, v in LABELS.items()})

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)  # average over real tokens
        pooled = self.dropout(pooled)
        return {k: head(pooled) for k, head in self.heads.items()}


def encode(tokenizer, text, max_tokens=MAX_TOKENS):
    """Tokenize; if too long, keep the first and last halves so complaints at the end survive."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    room = max_tokens - 2
    if len(ids) > room:
        half = room // 2
        ids = ids[:half] + ids[-(room - half):]
    ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
    return ids


def collate(tokenizer, batch_ids):
    width = max(len(x) for x in batch_ids)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([x + [pad] * (width - len(x)) for x in batch_ids])
    attention = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in batch_ids])
    return input_ids, attention


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def to_labels(logits_row):
    rel = LABELS["relevant"][int(logits_row["relevant"].argmax())]
    if rel == "no":
        return {"relevant": "no", "depth": "", "undertone": "", "oxidizes": ""}
    return {
        "relevant": "yes",
        "depth": LABELS["depth"][int(logits_row["depth"].argmax())],
        "undertone": LABELS["undertone"][int(logits_row["undertone"].argmax())],
        "oxidizes": LABELS["oxidizes"][int(logits_row["oxidizes"].argmax())],
    }


_loaded = None


def _load():
    global _loaded
    if _loaded is None:
        from transformers import AutoModel, AutoTokenizer
        meta = json.load(open(os.path.join(SAVE_DIR, "meta.json")))
        tok = AutoTokenizer.from_pretrained(SAVE_DIR)
        enc = AutoModel.from_pretrained(meta["base_model"]).float()
        model = ShadeModel(enc)
        model.load_state_dict(torch.load(os.path.join(SAVE_DIR, "weights.pt"), map_location="cpu"))
        dev = device()
        model.to(dev).eval()
        print(f"Loaded fine-tuned model (best epoch {meta['best_epoch']}) on {dev}")
        _loaded = (tok, model, dev)
    return _loaded


@torch.no_grad()
def predict(text):
    tok, model, dev = _load()
    input_ids, attention = collate(tok, [encode(tok, text)])
    logits = model(input_ids.to(dev), attention.to(dev))
    return to_labels({k: v[0].cpu() for k, v in logits.items()})


if __name__ == "__main__":
    import sys
    print(predict(" ".join(sys.argv[1:]) or "This foundation pulled way too orange on me."))
