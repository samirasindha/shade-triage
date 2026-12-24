"""Zero-shot candidate model for Shade Triage.

Model: MoritzLaurer/deberta-v3-base-zeroshot-v2.0 (MIT, 184M params).
It scores how strongly a review supports each statement below (0 to 1).
Cutoffs are tuned on DEV only (tune_zeroshot.py) and saved to
results/zs_thresholds.json. Scores are cached in results/private/zs_cache.jsonl as they
are computed, so a stopped run loses nothing.
"""
import hashlib
import json
import os
import re

MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
CACHE = "results/private/zs_cache.jsonl"
THRESHOLDS_FILE = "results/zs_thresholds.json"

HYPOTHESES = {
    "relevant": "This review talks about the color of the foundation.",
    "too_light": "The foundation is too light.",
    "too_dark": "The foundation is too dark.",
    "good": "The makeup shade is a good match for the person's skin.",
    "too_warm": "This text complains that the foundation is too orange or yellow.",
    "too_cool": "This text complains that the foundation is too pink or red.",
    "ashy": "This text complains that the foundation looks ashy or gray.",
    "oxidizes": "This text says the foundation changes color or darkens after a while.",
}

DEFAULT_THRESHOLDS = {"relevant": 0.5, "depth_problem": 0.5, "tone_problem": 0.5,
                      "good": 0.5, "oxidizes": 0.5}

_pipe = None
_cache = None
_new = 0


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(CACHE):
            for line in open(CACHE):
                d = json.loads(line)
                _cache[d["key"]] = d["scores"]
    return _cache


def _get_pipe():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading {MODEL} on {device} (first time downloads ~0.7 GB)...")
        _pipe = pipeline("zero-shot-classification", model=MODEL, device=device)
    return _pipe


METHOD = "v3-sentences"  # round 3: score each sentence, keep the strongest


def split_chunks(text, max_chunks=20):
    """Whole review plus each sentence (very short fragments skipped)."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    sents = list(dict.fromkeys(p.strip() for p in parts if len(p.split()) >= 4))
    return [text] + sents[:max_chunks]


def scores(text):
    """Score one review: max score per statement over the whole text and each sentence."""
    global _new
    cache = _load_cache()
    key = hashlib.sha1((MODEL + METHOD + json.dumps(HYPOTHESES, sort_keys=True) + text).encode("utf-8")).hexdigest()
    if key in cache:
        return cache[key]
    names, hyps = list(HYPOTHESES), list(HYPOTHESES.values())
    s = {n: 0.0 for n in names}
    outs = _get_pipe()(split_chunks(text), hyps, hypothesis_template="{}", multi_label=True, batch_size=8)
    if isinstance(outs, dict):
        outs = [outs]
    for out in outs:
        by_text = dict(zip(out["labels"], out["scores"]))
        for n, h in zip(names, hyps):
            s[n] = max(s[n], float(by_text[h]))
    cache[key] = s
    os.makedirs("results", exist_ok=True)
    with open(CACHE, "a") as f:
        f.write(json.dumps({"key": key, "scores": s}) + "\n")
    _new += 1
    if _new % 25 == 0:
        print(f"  scored {_new} new reviews...")
    return s


def decide(s, t):
    """Turn statement scores into labels using cutoffs t."""
    shade_finding = (
        max(s["too_light"], s["too_dark"]) >= t["depth_problem"]
        or max(s["too_warm"], s["too_cool"], s["ashy"]) >= t["tone_problem"]
        or s["good"] >= t["good"]
        or s["oxidizes"] >= t["oxidizes"]
    )
    if s["relevant"] < t["relevant"] and not shade_finding:
        return {"relevant": "no", "depth": "", "undertone": "", "oxidizes": ""}

    def pick(problems, cutoff):
        best = max(problems, key=lambda k: s[k])
        if s[best] >= cutoff:
            return best
        return "good" if s["good"] >= t["good"] else "not_mentioned"

    return {
        "relevant": "yes",
        "depth": pick(["too_light", "too_dark"], t["depth_problem"]),
        "undertone": pick(["too_warm", "too_cool", "ashy"], t["tone_problem"]),
        "oxidizes": "yes" if s["oxidizes"] >= t["oxidizes"] else "no",
    }


def thresholds():
    if os.path.exists(THRESHOLDS_FILE):
        return json.load(open(THRESHOLDS_FILE))
    return DEFAULT_THRESHOLDS


def predict(text):
    return decide(scores(text), thresholds())


if __name__ == "__main__":
    import sys
    t = " ".join(sys.argv[1:]) or "This was way too orange for my skin."
    print(scores(t))
    print(predict(t))
