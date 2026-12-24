"""Keyword baseline for Shade Triage.

Uses short phrases ("too orange", "pulls pink") instead of single words, so
product titles like "Warm Golden" or "Medium Rose" don't trigger it, and skips
phrases that come right after a negation ("not too orange").

Tuned on the DEV set only (see CONTRACT.md). Round 2 changes, from dev errors:
- "yellow/pink undertone" removed as a complaint (usually describes the reviewer's skin)
- problem phrases skipped after "some/other/most/usually" (other products, rule 2)
- more good-match wording ("best matching", "right shade", "works with my complexion")
"""
import re

OTHER_PRODUCTS = re.compile(r"\b(?:other|some|most|many|every|all|usually|always|typically|normally|previous|old)\b[^.!?;]{0,30}$", re.I)
NEGATION = re.compile(r"\b(?:not|no|never|isn't|wasn't|doesn't|didn't|don't|without|nor)\b[^.!?,;]{0,12}$", re.I)

PATTERNS = {
    "too_warm": [
        r"too (?:orange|yellow|warm|golden|peachy)",
        r"(?:orange|yellow)(?:ish|y)? (?:tint|cast|hue)",
        r"(?:look|looks|looked|turn|turns|turned|went|goes|pulls?|pulled) (?:very |so |really |a bit |slightly )?(?:orange|yellow)",
        r"(?:very|so|really|way) (?:orange|yellow)",
    ],
    "too_cool": [
        r"too (?:pink|cool|red|rosy)",
        r"(?:pink|red)(?:ish|dish)? (?:tint|cast|hue)",
        r"(?:look|looks|looked|turn|turns|turned|went|goes|pulls?|pulled) (?:very |so |really |a bit |slightly )?(?:pink|red)",
        r"(?:very|so|really|way) pink",
    ],
    "ashy": [
        r"\bashy\b", r"\bashen\b", r"\bchalky\b", r"\bmuddy\b", r"\bpasty\b",
        r"gr[ae]y(?:ish)? (?:cast|tint|tone|look|hue)",
        r"(?:look|looks|looked|turn|turns|turned) (?:very |so |really |a bit |slightly )?gr[ae]y",
    ],
    "too_light": [
        r"too (?:light|pale|white|fair)",
        r"(?:bit|little|way|much|slightly|tad) (?:too )?light(?:er)?(?: than| for)",
        r"(?:need|needed|should have gotten|go|gone|went) (?:a |one )?(?:shade )?darker",
        r"lighter than (?:my|i|expected)",
    ],
    "too_dark": [
        r"too (?:dark|deep|tan|brown)",
        r"(?:bit|little|way|much|slightly|tad) (?:too )?dark(?:er)?(?: than| for)",
        r"(?:need|needed|should have gotten|go|gone|went) (?:a |one )?(?:shade )?lighter",
        r"darker than (?:my|i|expected)",
        r"lightest (?:shade|color) (?:is|was) (?:still |way )?(?:too )?(?:dark|deep)",
    ],
    "good_match": [
        r"(?:perfect|great|good|exact|excellent|nice|close|best|true) (?:color |shade )?match(?:ing)?",
        r"match(?:es|ed)? (?:my (?:skin|tone|complexion|color|colour|neck)|me |perfectly|well|great|so well|nicely|beautifully)",
        r"(?:right|perfect|great|good|exact) (?:shade|color|colour)\b(?! range)",
        r"(?:the )?(?:shade|color|colour) (?:is|was) (?:perfect|spot on|right|great|good)",
        r"works? (?:well |great )?(?:with|for) my (?:complexion|skin tone|skin color|coloring|colouring)",
        r"blend(?:s|ed)? (?:in )?(?:perfectly|seamlessly) (?:with|into) my skin",
    ],
    "oxidizes": [
        r"oxidi[sz]",
        r"(?:turns?|turned|gets?|got) (?:orange|darker) (?:after|as|throughout|during|by)",
        r"darkens? (?:after|as|throughout|during|over)",
    ],
}
COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in PATTERNS.items()}


def first_hit(text, key):
    """Position of the first non-negated match for this label, or None."""
    best = None
    for pat in COMPILED[key]:
        for m in pat.finditer(text):
            before = text[max(0, m.start() - 40):m.start()]
            if NEGATION.search(before):
                continue
            if key != "good_match" and OTHER_PRODUCTS.search(before):
                continue
            if best is None or m.start() < best:
                best = m.start()
            break
    return best


def predict(text):
    hits = {k: first_hit(text, k) for k in PATTERNS}

    shade_signal = any(hits[k] is not None for k in
                       ["too_warm", "too_cool", "ashy", "too_light", "too_dark", "good_match", "oxidizes"])
    if not shade_signal:
        return {"relevant": "no", "depth": "", "undertone": "", "oxidizes": ""}

    def earliest(keys):
        found = [(hits[k], k) for k in keys if hits[k] is not None]
        return min(found)[1] if found else None

    depth = earliest(["too_light", "too_dark"])
    undertone = earliest(["too_warm", "too_cool", "ashy"])
    good = hits["good_match"] is not None

    return {
        "relevant": "yes",
        "depth": depth or ("good" if good else "not_mentioned"),
        "undertone": undertone or ("good" if good else "not_mentioned"),
        "oxidizes": "yes" if hits["oxidizes"] is not None else "no",
    }


if __name__ == "__main__":
    import sys
    print(predict(" ".join(sys.argv[1:]) or "This was way too orange for my skin."))
