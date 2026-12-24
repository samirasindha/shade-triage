from zeroshot import _get_pipe

examples = [
    "This foundation made me look gray and ashy.",
    "This foundation is way too pink on me.",
    "The foundation was too light, I needed a darker shade.",
    "This foundation is too dark for my skin.",
    "This foundation looked fine at first but turned orange after an hour.",
    "This foundation is not too pink at all, it matches perfectly.",
    "Other foundations look ashy on me, but this one matches my skin.",
]
wordings = {
    "too_cool": ["This text complains that the foundation is too pink or red.", "The foundation is too pink."],
    "ashy":     ["This text complains that the foundation looks ashy or gray.", "The foundation looks ashy."],
    "too_light":["This text complains that the foundation shade is too light.", "The foundation is too light."],
    "too_dark": ["This text complains that the foundation shade is too dark.", "The foundation is too dark."],
    "oxidizes": ["This text says the foundation changes color or darkens after a while.", "The foundation oxidizes."],
}
pipe = _get_pipe()
for ex in examples:
    print(f"\n=== {ex}")
    for label, hs in wordings.items():
        out = pipe(ex, hs, hypothesis_template="{}", multi_label=True)
        sc = dict(zip(out["labels"], out["scores"]))
        print(f"  {label:<9}" + "  ".join(f"[{i+1}] {sc[h]:.2f}" for i, h in enumerate(hs)))
