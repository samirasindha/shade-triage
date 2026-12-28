# Shade Triage

**An NLP project that identifies why a foundation shade didn't match, using real customer reviews.**

Buying foundation online is hard because you can't try the shade first. Reviews often explain what went wrong ("pulled orange," "way too dark," "looked gray on me"), but there are thousands of them. I built a system that reads a review and answers four questions:

- Is the review about the foundation's shade?
- Was it too light, too dark, or a good match?
- Was the undertone too warm (orange or yellow), too cool (pink or red), ashy (gray), or a good match?
- Did it oxidize (change color after a few hours)?

I built and compared three approaches: **keyword rules**, a **zero-shot model**, and a **fine-tuned model**, and evaluated all three on reviews I labeled by hand.

## Results

Main test set: 400 hand-labeled reviews from 186 products that weren't used in training or tuning.

| Metric | Keyword rules | Zero-shot | Fine-tuned |
| --- | --- | --- | --- |
| **Undertone macro F1** (primary) | 0.429 | 0.394 | **0.462** |
| Depth macro F1 | 0.619 | 0.591 | **0.688** |
| "Too warm" complaints caught | 8 of 38 | 2 of 38 | **27 of 38** |
| "Good match" F1 | 0.631 | 0.793 | **0.802** |
| Shade relevance F1 | 0.746 | **0.922** | 0.865 |
| "Too cool" caught | **2 of 7** | 0 of 7 | 0 of 7 |
| "Ashy" caught | **2 of 4** | **2 of 4** | 0 of 4 |
| Oxidation F1 | **0.636** | 0.211 | 0.286 |

Fine-tuning on 570 labeled examples raised "too warm" detection from **21% to 71%** and gave the best depth and undertone scores. No model reached my target of 0.529 undertone macro F1, and all three struggled with the rarest complaints (too cool and ashy).

On a separate set of 150 reviews chosen for rare complaints, the keyword and zero-shot models (0.407 each) beat the fine-tuned model (0.369), which never predicted "ashy." It only had 10 ashy training examples.

## Why it's harder than it looks

Color words often aren't complaints about the product:

- "I have **yellow** undertones" describes the person's skin.
- "Other foundations look **orange** on me" is about other products.
- "It didn't **oxidize**" is the absence of a problem.
- "The box has a **pink** tint" is about packaging.

A useful model has to understand context, not just spot color words.

## How I built it

**Data.** I used the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) dataset (Beauty and Personal Care, about 24 million reviews). Because it was too big for my laptop, I streamed it, kept foundation reviews that mention shade, joined product categories to remove non-foundations (brushes, primers, mixing pigments, nail products), and cleaned the text. That gave me **2,836 reviews from 911 products**.

**Labeling.** I hand-labeled **647 reviews** with a small terminal tool: 97 for development, 400 for the main test, and 150 for a rare-complaint supplement. Ambiguous cases turned into **12 written labeling rules** (for example, "describing your own skin isn't a shade judgment"). A consistency check later caught **126 labels** I'd applied inconsistently, which I fixed and documented.

**Rare complaints.** My first test set had only 4 ashy and 7 too-cool reviews. To find more, I streamed another 12.8 million reviews. Candidate pink, cool or ashy complaints showed up in only about **1 of every 8,500** beauty reviews.

**Fair evaluation.**
- Split data **by product**, so a model can't score well by recognizing a specific foundation.
- Wrote my rules, metric and target in [`CONTRACT.md`](CONTRACT.md) before running any model, and logged every later change.
- Tuned only on the development set. The test set can only be scored with a `--final` flag, and every final run is logged.
- Committed each model to Git **before** testing it.
- Used **macro F1** so rare complaints count as much as common ones, with 95% bootstrap confidence intervals.

## The three approaches

**1. Keyword rules** (`baseline.py`). Phrases like "too orange" and "pulls pink," plus guards that skip negations ("not too pink") and other products ("some makeup looks orange").

**2. Zero-shot model** (`zeroshot.py`). A pretrained [DeBERTa model](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) that scores statements like "This text complains that the foundation looks ashy or gray," with no training on my labels. I scored each sentence separately so complaints buried in long reviews still counted.

**3. Fine-tuned model** (`finetuned.py`, `train_finetune.py`). The same DeBERTa encoder with four output heads, trained on 570 reviews and weighted toward rare classes.

**Problems I solved along the way:**
- **Out of memory on my M1 MacBook Air:** fixed with smaller batches, shorter inputs, and gradient checkpointing.
- **Training loss became NaN after one step:** I wrote a diagnostic script and found the model was loading in half precision, where the optimizer's tiny safety constant rounds to zero. Loading it in full precision fixed it.

## What I learned

- **Each approach fails differently.** Keywords miss varied phrasing. The zero-shot model recognized shade talk well but was too cautious about complaints. Fine-tuning fixed the most common complaint but couldn't learn classes it had barely seen.
- **Training data mattered more than clever tuning.** 570 examples did more than all my zero-shot prompt and threshold changes.
- **Class weighting can't replace data.** With only 10 ashy examples, the model never learned that class.
- **Small dev sets mislead.** The zero-shot model had the *best* development score (0.565) and the *worst* test score (0.394).
- **"Too warm" was the most common complaint:** 38 of 49 undertone complaints in the main test set.

## Limitations

- **I built the fine-tuned model after seeing the first two models' test results.** I still trained it on separate data, tuned it on dev, and tested it once, but that decision was influenced by the earlier results.
- **Training labels were AI-generated.** Claude labeled the 570 training reviews using my rules, so some may be wrong. Every evaluation label is mine.
- **One labeler.** I labeled everything myself, and a planned 50-review consistency recheck isn't done yet.
- **Few rare examples.** Even combined, the test sets have only 21 too-cool and 28 ashy reviews.
- **English Amazon reviews only.**
- The repository is private until I confirm whether the review text can be redistributed.

## Q&A

**Why not just use ChatGPT?**
My goal was to learn how different NLP approaches compare, from simple rules to a model I trained myself. Small models also run free on a laptop. Comparing against a large language model on the same test set would be a good next step.

**Did building the third model after seeing test results affect the experiment?**
Yes, and that's why it's listed as a limitation. I didn't train or tune on the test set, though: the model was trained on separate data, tuned on dev, committed to Git, and tested once.

**Isn't using AI labels circular?**
It would be if AI labeled the *test* set, because I'd be grading one AI against another. That's why every development and evaluation label is mine. The AI labels were only used for training.

**Why macro F1 instead of accuracy?**
Most reviews are "good match" or "not mentioned." A model could get high accuracy by predicting only those and catching zero complaints. Macro F1 weights every class equally.

**What was the hardest part?**
Writing labeling rules I could apply consistently across 647 reviews. Deciding whether things like "looks natural" or "I had trouble picking a shade" count as shade judgments took more thought than the code.

## Next steps

- Label 100 to 200 more too-cool and ashy reviews and retrain.
- Combine the zero-shot model's relevance detection with the fine-tuned model's complaint detection.
- Compare against a large language model on the same test set.
- Build a small demo: paste a review, get the four labels.

**Full details** (data pipeline, all 12 labeling rules, every experiment and the complete results) are in [`REPORT.md`](REPORT.md).

## Run it

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install datasets pandas torch transformers sentencepiece protobuf huggingface_hub

python evaluate.py baseline dev              # score a model on the dev set
caffeinate -i python train_finetune.py       # train the fine-tuned model (~1 hour on an M1)
python evaluate.py finetuned test --final    # final test run (logged)
```

The fine-tuned weights (~0.75 GB) aren't in the repo. Running `train_finetune.py` recreates them.

## Credits

- **Data:** Hou et al. (2024), *Bridging Language and Items for Retrieval and Recommendation*, arXiv:2403.03952 ([Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)).
- **Model:** [MoritzLaurer/deberta-v3-base-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0) (MIT license).
- **AI assistance:** Claude (Anthropic) helped generate training labels from my written rules. All evaluation labels are mine.

**Author:** Samira Sindha · [LinkedIn](https://www.linkedin.com/in/samirasindha/)

## Data

The review text isn't in this repo. The reviews come from Amazon Reviews 2023 (McAuley Lab), and I don't have the rights to redistribute them. `data/release/` has every label plus a fingerprint (SHA-256 hash) of each review's text instead. To get the full text back:

```
python rebuild_data.py --out data/rebuilt
```

This streams the Beauty_and_Personal_Care reviews from Hugging Face and matches each one by its fingerprint. It takes about 20 minutes and recovers all 2,986 reviews exactly.
