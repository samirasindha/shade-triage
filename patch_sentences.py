import re
src = open("zeroshot.py").read()
start = src.index("def scores(text):")
end = src.index("def decide(s, t):")
new_scores = '''METHOD = "v3-sentences"  # round 3: score each sentence, keep the strongest


def split_chunks(text, max_chunks=20):
    """Whole review plus each sentence (very short fragments skipped)."""
    parts = re.split(r"(?<=[.!?])\\s+|\\n+", text)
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
        f.write(json.dumps({"key": key, "scores": s}) + "\\n")
    _new += 1
    if _new % 25 == 0:
        print(f"  scored {_new} new reviews...")
    return s


'''
src = src[:start] + new_scores + src[end:]
if "\nimport re\n" not in src:
    src = src.replace("import os\n", "import os\nimport re\n", 1)
open("zeroshot.py", "w").write(src)
print("sentence scoring:", 'METHOD = "v3-sentences"' in src)
