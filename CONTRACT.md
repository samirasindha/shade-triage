# Shade Triage: Experiment Contract

Written before any model is run. Changes after this point are logged at the bottom with a date and reason.

## Problem
Foundation shoppers often get the wrong shade, and reviews describe how it went wrong ("too orange", "too dark", "turned orange after an hour"). This project classifies foundation reviews by shade problem type so the patterns can be measured.

## Data
- Source: Amazon Reviews 2023 (McAuley Lab, UCSD), Beauty and Personal Care category.
- Filter: product category is foundation (primers and brushes removed) AND review mentions a shade word.
- Size: 2,890 reviews from 933 products.
- Optional second test set: Sephora reviews (LehighMkt/sephora_reviews), 425 foundation shade reviews, used only to check whether results hold on a different store.

## Labels (four questions per review)
1. Relevant: is this review about the shade of a foundation? yes / no
2. Depth: too light / too dark / good / not mentioned
3. Undertone: too warm (orange, yellow) / too cool (pink, red) / ashy (gray) / good / not mentioned
4. Oxidizes: yes / no

Questions 2 to 4 are only labeled when Relevant = yes.

### Labeling rules
- Label the color the reviewer ends up complaining about. "Matched at first, turned orange later" = undertone too warm, oxidizes yes.
- A review can have both a depth and an undertone problem ("too dark and orange").
- "Needed a darker shade" means the shade bought was too light. "Wish I got a lighter one" means it was too dark.
- If the reviewer only says "wrong color" or "impossible to match" with no direction, depth and undertone are both "not mentioned".

Rules added from dev set labeling (2026-12-11):
1. A general "matches perfectly" or "fits" counts as good for BOTH depth and undertone, unless one of them is specifically criticized.
2. Colors described for other products or other shades do not count. Label only this product's shade.
3. If the reviewer says the shade suits them, even in one sentence, Relevant = yes, even if most of the review is about finish, texture or packaging. If the shade is only named with no judgment ("used shade 120"), Relevant = no.
4. Complaints about coverage or pigment ("no color", "too sheer", "didn't show up", "rubbed off") are not shade problems. Relevant = no.
5. "Muddy", "dull", "gray" and "chalky" count as ashy.
6. Comments about the shade range for other people ("only 2 shades, nothing for darker skin") do not change the labels. Label only how the shade worked on the reviewer.
7. (Revised 2026-12-13) Label the shade the reviewer actually used and kept. On Amazon all shades of a product share one review page, so the shade in the listing title is often not the reviewer's shade. If they swapped, label the shade they ended with.
8. Two-shade sets: if any listed shade has a problem, label that problem.
9. "Looks natural" or "flawless" alone describes finish, not shade match: Relevant = no unless the shade itself is judged.
10. Wrong shade shipped: if never fixed, treat as "wrong color" with no direction; if fixed, judge the shade they finally received.
11. Negated problems ("didn't oxidize", "doesn't look chalky") are not shade judgments on their own.
12. Describing one's own skin ("fair with warm undertones", "pinkish from rosacea") is not a shade judgment on its own.

## Splits (no leakage)
- Split by PRODUCT, not by review, so no product appears in more than one split.
- Test set: 400 reviews, labeled by hand, never looked at while building the baseline or prompts.
- Dev set: 100 reviews, labeled by hand, used to tune rules and prompts.
- Low-star reviews and the rare words (pink, ashy, gray) are oversampled into dev and test so every class has examples. True class balance is reported separately.

## Metrics (decided now)
- PRIMARY: macro F1 on Undertone, on the test set.
- Secondary: macro F1 on Depth, F1 on Oxidizes, precision and recall on Relevant.
- Per-class recall for every class, with special attention to "ashy" and "too cool".
- 95% confidence intervals by bootstrap resampling.
- Label consistency: 50 test reviews relabeled one week later, agreement reported.

## Methods
- Baseline: keyword rules (for example "orange" or "yellow" = too warm).
- Candidate: Hugging Face model, starting with zero-shot classification; fine-tuning is a stretch goal.

## Targets (planning goals, not results)
- Candidate beats baseline by at least 10 points of undertone macro F1.
- API p95 latency under 2 seconds under a stated load test.
- If the candidate does not beat the baseline, that result is reported honestly.

## Deliverables
Public GitHub repo, dataset card, evaluation script, confusion matrices, baseline comparison, tests, deployed demo, 2-minute demo video, three resume bullets using measured numbers only.

## Open questions
- Amazon review text licensing: publish labels with review IDs instead of full text if redistribution is restricted.

## Change log
- 2026-12-11: Labeled the 100-review dev set. Added labeling rules 1 to 7 from real edge cases.
- 2026-12-11: Decided to remove mixing products (shade drops, adjusters, color correctors) and nail products (gel "foundation" base coats) from the dataset. Mixers blur what a shade match means; nail products are off-topic. Applied before test set labeling.
- 2026-12-11: Decided to clean leftover web code (&#34;, <br />) from review text before modeling.
- Dev labels were made while the rules were still forming, so dev gets a consistency pass against rules 1 to 7 before tuning.
- 2026-12-11: Exclusion filter refined after the first version wrongly removed real foundations named "drop" and CC creams described as "color correcting". Final removal: 22 products (mixers, pigments, shade adjusters, mixing palettes, glow drops, white or costume foundations, nail products). Clean dataset: 2,836 reviews. Product split unchanged.
- 2026-12-13: Labeled all 400 test reviews.
- 2026-12-13: Consistency check found 126 labels (25 dev, 101 test) where a general match was labeled depth good but undertone not mentioned, against rule 1. Fixed in bulk to undertone good. Reviews mentioning undertone were checked by hand (id 2683 kept as not mentioned, direction unclear; id 2769 set to good). Backups kept as *_before_rule1_fix.csv.
- 2026-12-13: Non-foundation products found in test (primers, contour kit, freckle pen) are kept and labeled Relevant = no. They are real noise and removing labeled rows would be cherry-picking.
- 2026-12-13: Added rules 8 to 12 and revised rule 7 from test labeling. Test labels were made under the same intent; no test labels were changed except the rule 1 fix above.
- 2026-12-13: The main test set had only 4 ashy and 7 too cool. Built a rare-class supplement: streamed about 12.8 million more Amazon reviews for pink, cool, ashy and chalky words, kept only foundation products not in any split, max 3 reviews per product. Pink/cool/ashy complaint candidates appeared in about 1 of every 8,500 reviews.
- 2026-12-14: Labeled all 150 supplement reviews (140 new products, zero overlap). Undertone: ashy 24, too cool 14, too warm 12. Results are reported on the main test set and the supplement SEPARATELY, because the supplement was deliberately selected for rare classes.

- Metrics clarified: undertone macro F1 is the average over all 5 classes. Depth, undertone and oxidizes are scored only on reviews whose gold label is relevant; if a model says not relevant, that counts as not mentioned (or no for oxidizes). 95% confidence intervals use 1,000 bootstrap resamples (seed 0).
- Keyword baseline: tightened on dev only (narrower negation window, skin-description phrases removed, other-products guard added), then frozen before testing.
- Zero-shot: MoritzLaurer/deberta-v3-base-zeroshot-v2.0. Hypothesis wording was chosen on handmade example sentences, not on dev. Each review is scored on the whole text and on each sentence, taking the highest score. Cutoffs were tuned on dev, except the oxidizes cutoff: the tuner picked 0.1 based on a single dev example, so it was reset to 0.5 before testing. Frozen before testing.
- Fine-tuning added AFTER the first test run of the keyword and zero-shot models. Training data: 570 training-split reviews labeled by Claude (silver labels, used only for training and never for scoring). Model: shared DeBERTa encoder from the zero-shot checkpoint, 4 linear heads, mean pooling, class-weighted losses. Round 1 reached dev undertone 0.379. Round 2 (10 epochs, lr 3e-5, inverse-frequency class weights) was chosen on dev only, and the code was committed (3a12b43) before training and before the single final test run. The checkpoint is stored in fp16 and had to be loaded as fp32, because training in fp16 produced NaN losses.
- Result: no model reached the 0.529 target on the main test set.
- 2026-12-24: Repo made public. Review text removed from the repo and history; data/release/ holds labels and SHA-256 hashes of the review text instead.
- 2026-12-28: rebuild_data.py verified. It recovers all 2,986 reviews from Amazon Reviews 2023, and every split matches the original text exactly.

## Reporting plan
- Main test set (400, random within test products): primary metric and all secondary metrics.
- Rare supplement (150, keyword-selected): per-class precision and recall for ashy and too cool, plus how often the keywords that selected a review were false alarms.
- Dev set (97): only for building and tuning; never reported as a result.
