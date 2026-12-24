from zeroshot import _get_pipe

examples = [
    "This foundation pulled way too orange on me.",
    "The shade matches my skin perfectly.",
    "It made me look gray and ashy.",
    "Love the texture, great coverage, nice smell.",
]
wordings = {
    "relevant": ["This review talks about the color of the foundation.",
                 "The text is about whether a makeup shade matches someone's skin.",
                 "The color of the makeup is discussed."],
    "too_warm": ["The foundation is too orange.",
                 "The makeup looks orange or yellow.",
                 "This text complains that the foundation is too orange or yellow."],
    "good":     ["The foundation color matches.",
                 "The makeup shade is a good match for the person's skin.",
                 "The color is right."],
    "ashy":     ["The foundation looks gray.",
                 "The makeup makes the skin look ashy or gray.",
                 "This text complains that the foundation looks ashy."],
}
pipe = _get_pipe()
for ex in examples:
    print(f"\n=== {ex}")
    for label, hs in wordings.items():
        out = pipe(ex, hs, hypothesis_template="{}", multi_label=True)
        sc = dict(zip(out["labels"], out["scores"]))
        print(f"  {label:<9}" + "  ".join(f"[{i+1}] {sc[h]:.2f}" for i, h in enumerate(hs)))
