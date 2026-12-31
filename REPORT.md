# Shade Triage: Full Project Report
**A machine learning project that identifies foundation shade mismatches using real customer reviews.**

Shade Triage is a natural language processing (NLP) project I developed to identify and classify foundation shade complaints from customer reviews.

The project focuses on answering four questions:

- Is the review about the foundation's shade?
- Was the foundation too light, too dark, or a good match?
- Was the undertone too warm, too cool, ashy, or a good match?
- Did the foundation oxidize after application?

For this project, I developed and compared three approaches: a keyword-based model, a zero-shot classification model, and a fine-tuned machine learning model. I wanted to see how each approach performed, whether training a model specifically for this problem would improve its performance, and what limitations each approach had.

## Results Overview
The main test set consisted of 400 manually labeled reviews from 186 products that were not included in training or tuning.

| Metric                 | Keyword Rules | Zero-Shot | Fine-Tuned |
| ---------------------- | ------------- | --------- | ---------- |
| **Undertone Macro F1** | 0.429         | 0.394     | **0.462**  |
| Depth Macro F1         | 0.619         | 0.591     | **0.688**  |
| Too Warm Detection     | 21%           | 5%        | **71%**    |
| Good Match F1          | 0.631         | 0.793     | **0.802**  |
| Shade Relevance F1     | 0.746         | **0.922** | 0.865      |
| Too Cool Detection     | 2 of 7        | 0 of 7    | 0 of 7     |
| Ashy Detection         | 2 of 4        | 2 of 4    | 0 of 4     |
| Oxidation F1           | **0.636**     | 0.211     | 0.286      |

After fine-tuning the model using 570 labeled training examples, the detection rate for foundations that were too warm increased from 21% to 71% compared to the keyword baseline. The fine-tuned model also achieved the highest overall depth and undertone scores.

Although none of the models reached my original undertone macro F1 target of 0.529, the results helped me understand the strengths and weaknesses of each approach and the importance of having enough representative training data.

## 1. Why I Chose This Project
One of the challenges of buying foundation online is finding the correct shade without being able to try the product in person. Customers often rely on product descriptions, shade charts, and reviews to determine whether a foundation will match their skin tone.

While customer reviews contain useful information, it can be difficult to go through hundreds or thousands of reviews to find specific shade-related complaints.

I wanted to explore whether machine learning could help organize this information automatically.

What made this project particularly interesting to me was that identifying shade complaints is not as simple as searching for color-related keywords.

For example:

- "I have yellow undertones" describes the customer's skin.
- "This foundation is too yellow" describes a shade mismatch.
- "Other foundations usually look orange on me" describes other products.
- "This foundation didn't oxidize" describes the absence of a problem.
- "The packaging has a pink tint" is unrelated to the foundation shade.

Even though these reviews contain similar words, they have different meanings. I wanted to see whether a model could recognize these differences based on context.

I was also interested in identifying which types of shade complaints appeared most frequently in customer reviews.

## 2. What the Model Predicts
I divided the classification problem into four categories.

| Category  | Possible Labels                               |
| --------- | --------------------------------------------- |
| Relevance | Yes, No                                       |
| Depth     | Too light, Too dark, Good, Not mentioned      |
| Undertone | Too warm, Too cool, Ashy, Good, Not mentioned |
| Oxidation | Yes, No                                       |

Relevance determines whether the review discusses the foundation's shade.

Depth refers to how light or dark the foundation appears on the customer's skin.

Undertone refers to the underlying color of the foundation, such as whether it appears too orange, yellow, pink, red, or gray.

Oxidation refers to whether the customer reports that the foundation changes color after wearing it for some time.

Depth, undertone, and oxidation are only labeled when the review is considered relevant.

A review can also contain multiple shade complaints. For example, a customer might describe a foundation as both too dark and too orange.

## 3. Data Collection and Preparation
### Dataset
For this project, I used the [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/) provided by the McAuley Lab at UC San Diego.

I specifically worked with the Beauty and Personal Care category, which contains approximately 24 million reviews.

Because the dataset was too large to download and process entirely on my laptop, I used data streaming to retrieve only the information needed for the project.

### Data Processing
I completed the following steps to prepare the dataset:

**Step 1: Filter customer reviews**

I streamed the dataset and selected reviews containing the word "foundation" along with shade-related words such as orange, pink, ashy, match, and too light.

After scanning approximately 2.5 million reviews, I collected 5,000 potential matches.

**Step 2: Retrieve product information**

I streamed approximately one million product metadata records to identify the product categories associated with the selected reviews.

**Step 3: Filter product categories**

I kept reviews associated with foundation products, including CC creams and powder foundations. Products such as brushes and primers were removed.

**Step 4: Remove unrelated products**

Some unrelated products were still included because they contained foundation-related terminology. These included mixing pigments, shade adjusters, theatrical foundations, mixing palettes, and nail products.

My initial filtering approach also accidentally removed legitimate products containing phrases such as "drop foundation" and "color correcting."

To fix this, I updated the filtering rules to look for more specific phrases and manually reviewed the removed products.

A total of 22 products were removed during this step.

**Step 5: Clean the review text**

I cleaned leftover HTML formatting and encoded characters to make the reviews easier to process.

After completing these steps, my dataset contained **2,836 foundation reviews from 911 products.**

### Rare-Class Supplement
While reviewing my initial test dataset, I noticed that certain undertone complaints appeared much less frequently than others.

The main test set contained only four ashy complaints and seven too-cool complaints. This made it difficult to evaluate how well the models performed on these categories.

To collect additional examples, I streamed another 12.8 million reviews and searched for terms related to pink, cool, ashy, and chalky undertones.

I only included products that had not appeared in the other datasets and limited the number of reviews to three per product.

This resulted in an additional 150 reviews from 140 products.

One interesting finding was that potential pink, cool, or ashy complaints appeared in approximately one out of every 8,500 beauty reviews scanned. This helped explain why these categories were difficult to represent in the original dataset.

## 4. Data Labeling
### Manual Labeling
I created a terminal-based labeling tool that displayed one review at a time and saved my responses after each review.

Using this tool, I manually labeled 647 reviews.

| Dataset               | Reviews | Purpose                                  |
| --------------------- | ------- | ---------------------------------------- |
| Development           | 97      | Model development and tuning             |
| Main Test             | 400     | Final model evaluation                   |
| Rare-Class Supplement | 150     | Additional evaluation of rare complaints |
| **Total**             | **647** |                                          |

I started by labeling the development dataset because I wanted to identify ambiguous situations before labeling the test data.

As I worked through the reviews, I realized that I needed more specific labeling rules to remain consistent.

I eventually developed 12 labeling rules. Some examples include:

- A general statement such as "matches perfectly" is considered a good match for both depth and undertone.
- Complaints about other products or shades are not counted.
- Coverage complaints are not considered shade complaints.
- Terms such as muddy, dull, gray, and chalky are classified as ashy.
- Descriptions of the customer's natural skin tone are not considered shade judgments.
- Statements such as "didn't oxidize" are not considered shade judgments on their own.
- Labels are based on the shade the customer actually used rather than the shade listed in the product title.

The last rule was particularly important because Amazon combines reviews for multiple shades of the same product on one review page.

### Labeling Consistency
After completing the main test dataset, I noticed that the number of reviews labeled as a good depth match was significantly higher than the number labeled as a good undertone match.

This did not align with my labeling rule that general shade matches should count as good for both categories.

After reviewing the labels, I identified 126 cases where I had marked a general shade match as good for depth but not undertone.

I corrected these labels, manually reviewed the reviews that specifically mentioned undertone, and kept backups of the original files. I also documented the changes.

I performed the same consistency check on the rare-class supplement and corrected another 13 labels.

This experience taught me that data quality is just as important as model performance. Even if a model makes the correct prediction, inconsistent evaluation labels can affect its reported results.

### AI-Assisted Training Labels
To create additional training data for the fine-tuned model, I used Claude to label 570 reviews based on my written labeling rules.

The training dataset consisted of:

| Review Selection            | Count   |
| --------------------------- | ------- |
| Reviews rated 1 to 3 stars     | 300     |
| Reviews rated 4 to 5 stars     | 200     |
| Targeted rare-class reviews | 70      |
| **Total**                   | **570** |

These AI-generated labels were only used for training.

I manually labeled all development, main test, and rare-class supplement reviews so that the models would be evaluated against human-generated labels rather than another AI model's predictions.

## 5. Experimental Design
Before developing the models, I created an experiment contract, `CONTRACT.md`, to document my labeling rules, evaluation metrics, and performance target.

I wanted to make sure that I evaluated each approach consistently and avoided changing the evaluation criteria based on the results.

### Product-Based Data Splitting
Instead of randomly splitting individual reviews, I split the datasets by product.

This prevented reviews for the same foundation from appearing in multiple datasets.

Reviews for the same product may contain similar shade names, descriptions, and complaints. If a product appeared in both training and testing, the model could potentially learn product-specific patterns instead of learning how to identify shade complaints in general.

### Development and Test Sets
I used the development dataset to make changes to the models and tune their settings.

The final test dataset was reserved for evaluation. I also added a requirement to the evaluation script that prevented final test runs unless the `--final` argument was provided.

Each final evaluation was recorded in a log file with a timestamp.

Before evaluating each model, I committed its final version to Git to maintain a record of the settings used during testing.

### Evaluation Metric
I selected undertone macro F1 as my primary evaluation metric.

Accuracy would not have been the best metric for this project because some categories appeared much more frequently than others.

For example, a model could frequently predict "good" or "not mentioned" and achieve relatively high accuracy while failing to identify actual shade complaints.

Macro F1 calculates the F1 score for each class and gives each class equal importance. This allowed me to evaluate performance across both common and rare undertone categories.

I also calculated 95% bootstrap confidence intervals using 1,000 resamples and a fixed random seed.

### Performance Target
My original goal was for a machine learning approach to outperform the keyword baseline by at least 0.10 in undertone macro F1.

Based on the final keyword baseline score of 0.429, this resulted in a target score of 0.529.

### Scoring Rules
Depth, undertone, and oxidation were evaluated only on reviews that were manually labeled as relevant.

If a model incorrectly classified a relevant review as irrelevant, its depth and undertone predictions were counted as "not mentioned," and its oxidation prediction was counted as "no."

## 6. Model Development
### Approach 1: Keyword-Based Model
**File:** `baseline.py`

The first approach I developed was a rule-based classification model.

I wanted to establish a baseline before implementing more advanced machine learning approaches.

Instead of searching for individual color words, I used specific phrases such as "too orange," "pulls pink," and "orange tint."

This helped prevent product shade names such as "Warm Golden" or "Medium Rose" from being incorrectly classified as complaints.

I also implemented two additional rules.

**Negation detection:** This prevented phrases containing words such as "not," "didn't," and "never" from being incorrectly classified as complaints when the negation appeared before the phrase in the same clause.

**Other-product detection:** This helped prevent complaints about other foundations from being incorrectly associated with the product being reviewed.

I completed two rounds of improvements using errors from the development dataset.

The second round improved the development undertone macro F1 score from 0.421 to 0.536, mainly by improving how the model handled descriptions of the customer's natural undertone.

However, the final test score was lower at 0.429. This showed that some of the rules I developed for the smaller development dataset did not generalize as well to new reviews.

### Approach 2: Zero-Shot Classification
**File:** `zeroshot.py`

For my second approach, I used the pretrained [DeBERTa zero-shot classification model](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0), which contains approximately 184 million parameters.

I wanted to see whether a pretrained language model could understand foundation shade complaints without being specifically trained on my labeled dataset.

The model evaluates how strongly a review supports a given statement.

For example:

> This text complains that the foundation looks ashy or gray.

I experimented with different statement formats using manually written example sentences.

I found that statements beginning with "This text complains that..." worked better for undertone and oxidation, while more direct statements worked better for depth.

I also tested sentences containing negations and references to other products.

During development, I noticed that longer reviews sometimes received low shade relevance scores even when they contained a clear shade complaint.

To address this, I implemented sentence-level scoring. Each sentence was evaluated separately, and the highest score was retained.

I also updated the relevance logic so that a confident shade-related prediction could classify the review as relevant.

Finally, I used the development dataset to tune the classification thresholds through a coarse grid search.

One threshold was selected based on only one development example. I decided to return it to its default value before final testing because I was concerned that it would not generalize well. I documented this decision in the experiment log.

### Approach 3: Fine-Tuned Model
**Files:** `finetuned.py` and `train_finetune.py`

For my third approach, I fine-tuned the DeBERTa encoder using the 570 labeled training reviews.

Unlike the zero-shot approach, this model was trained specifically to recognize the categories used in my project.

I implemented a shared encoder with four classification heads, one for each prediction category. I used average pooling across the review's tokens to create the representation used by the classification heads.

The model was designed so that depth, undertone, and oxidation losses were only calculated for relevant reviews.

I also applied inverse-frequency class weighting to give more importance to categories that appeared less frequently in the training data.

For longer reviews, I preserved both the beginning and the end of the text because customers sometimes included their main complaint in the final sentence.

I selected the best-performing training epoch based on the development undertone macro F1 score.

### Training Experiments
| Training Round | Epochs | Development Undertone F1 |
| -------------- | ------ | ------------------------ |
| Round 1        | 5      | 0.379                    |
| Round 2        | 10     | 0.471                    |

During the first training round, I noticed that the training loss was still decreasing after five epochs. This suggested that the model might benefit from additional training.

For the second round, I increased the number of epochs, adjusted the learning rate, and increased the weights assigned to rare classes.

These changes improved the development score to 0.471.

### Technical Challenges
One of the biggest technical challenges I encountered was training the model on my M1 MacBook Air.

**Memory limitations**

The model initially exceeded the available memory on my laptop.

To address this, I reduced the batch size to one review, used gradient accumulation over eight steps, limited the input length to 256 tokens, and enabled gradient checkpointing.

These changes allowed me to train the model using my existing hardware.

**NaN training loss**

Another issue I encountered was that the training loss became NaN after the first training step.

At first, I thought the issue might be related to my Mac's GPU. However, after creating a diagnostic script and testing the model on both the CPU and GPU, I found that the problem occurred in both environments.

I eventually identified that the pretrained model was being loaded in half precision. The optimizer's small numerical stability constant was rounding to zero, which caused a division-by-zero error.

I resolved the issue by loading the model in full precision.

Working through these issues helped me gain a better understanding of model training, numerical precision, and hardware limitations.

## 7. Full Results
### Main Test Dataset
The following results were obtained using the 400 manually labeled test reviews.

| Metric                  | Keyword Rules | Zero-Shot   | Fine-Tuned  |
| ----------------------- | ------------- | ----------- | ----------- |
| Undertone Macro F1      | 0.429         | 0.394       | **0.462**   |
| 95% Confidence Interval | 0.323 to 0.524   | 0.299 to 0.470 | 0.429 to 0.494 |
| Depth Macro F1          | 0.619         | 0.591       | **0.688**   |
| 95% Confidence Interval | 0.557 to 0.667   | 0.524 to 0.652 | 0.631 to 0.738 |
| Relevance F1            | 0.746         | **0.922**   | 0.865       |
| Oxidation F1            | **0.636**     | 0.211       | 0.286       |

The fine-tuned model achieved the highest undertone and depth macro F1 scores. However, the zero-shot model performed best at identifying whether a review was shade-related, while the keyword-based model performed best at identifying oxidation.

This showed that a more advanced model does not necessarily perform better across every classification category.

### Undertone Performance by Class
| Class         | Examples | Keyword Rules | Zero-Shot | Fine-Tuned |
| ------------- | -------- | ------------- | --------- | ---------- |
| Too Warm      | 38       | 21%           | 5%        | **71%**    |
| Too Cool      | 7        | 2 of 7        | 0 of 7    | 0 of 7     |
| Ashy          | 4        | 2 of 4        | 2 of 4    | 0 of 4     |
| Good          | 168      | 53%           | 77%       | 77%        |
| Not Mentioned | 132      | 82%           | 80%       | 82%        |

The most noticeable improvement was in the too-warm category.

The fine-tuned model correctly identified 27 out of 38 too-warm complaints, compared to eight for the keyword-based model and two for the zero-shot model.

However, the fine-tuned model did not correctly identify any too-cool or ashy complaints in the main test dataset.

### Rare-Class Supplement Results
| Metric             | Keyword Rules | Zero-Shot    | Fine-Tuned |
| ------------------ | ------------- | ------------ | ---------- |
| Undertone Macro F1 | **0.407**     | **0.407**    | 0.369      |
| Ashy Detection     | 14 of 24      | **15 of 24** | 0 of 24    |
| Too Cool Detection | **7 of 14**   | 1 of 14      | 3 of 14    |
| Good Match F1      | 0.482         | 0.780        | **0.818**  |

The rare-class supplement provided additional insight into the limitations of the fine-tuned model.

Although fine-tuning improved performance on more common complaints, the keyword-based and zero-shot approaches performed better at identifying certain rare complaints.

This suggested that my fine-tuned model needed more representative training examples for those categories.

### Development vs. Test Performance
| Model         | Development F1 | Test F1 |
| ------------- | -------------- | ------- |
| Keyword Rules | 0.536          | 0.429   |
| Zero-Shot     | 0.565          | 0.394   |
| Fine-Tuned    | 0.471          | 0.462   |

One result that surprised me was the difference between development and test performance.

The zero-shot model performed the best on the development dataset but performed the worst on the main test dataset.

The fine-tuned model had the lowest development score but achieved the highest test score.

This helped me understand why it is important to evaluate models using separate test data rather than relying only on development results.

## 8. What I Learned
### Different approaches have different strengths
Before starting this project, I expected the machine learning approaches to consistently outperform the keyword-based model.

However, the results showed that each approach had its own strengths.

The keyword-based model performed well when customers used direct and recognizable complaint phrases. The zero-shot model was better at understanding whether a review was about shade, while the fine-tuned model was better at identifying common shade complaints.

### Training data plays an important role
I spent time adjusting the zero-shot model's statements and classification thresholds, but these changes did not improve its final performance as much as fine-tuning did.

Training the model on examples specific to my classification problem helped improve its ability to recognize too-warm complaints.

This showed me the value of having training data that is directly related to the problem being solved.

### Class imbalance is difficult to address
The fine-tuned model had only 21 too-cool training examples and 10 ashy training examples.

Even though I used class weighting, the model still failed to predict the ashy category in either test dataset.

I learned that class weighting can help address imbalanced datasets, but it cannot always compensate for a lack of representative training examples.

### Keywords do not always represent meaning
Of the 150 reviews selected for the rare-class supplement, only 38 were actual ashy or too-cool complaints.

Many of the remaining reviews used similar words to describe the customer's skin, other products, packaging, or the absence of a shade problem.

This reinforced the importance of understanding context when working with natural language.

### Small development datasets can be misleading
The development dataset contained only 97 reviews.

The differences between development and test performance showed me that tuning a model on a small dataset can lead to settings that do not generalize well.

In future projects, I would try to collect a larger development dataset before making model tuning decisions.

### Too-warm complaints were the most common
Of the 49 undertone complaints in my main test dataset:

| Complaint | Count | Share |
| --------- | ----- | ----- |
| Too warm  | 38    | 77.6% |
| Too cool  | 7     | 14.3% |
| Ashy      | 4     | 8.2%  |

This was an interesting finding because it showed that too-warm complaints were considerably more common than too-cool or ashy complaints within my selected dataset.

However, a larger and more representative dataset would be needed before applying this finding to the foundation industry as a whole.

## 9. Limitations
Although I was able to develop and evaluate all three approaches, there are several limitations to my project.

**Test result exposure**

I decided to develop the fine-tuned model after reviewing the final results of the keyword-based and zero-shot models.

Although I used separate training data, tuned the model using the development dataset, and committed its final version before testing, my decision to fine-tune was influenced by the earlier test results.

Because of this, the fine-tuned model's evaluation is not as independent as the evaluations of the first two approaches.

**AI-generated training labels**

The 570 training labels were generated using Claude.

Although I provided specific labeling rules, some labels may still contain errors. These errors could have affected the fine-tuned model's performance.

All evaluation labels were manually created by me.

**Single human labeler**

I was the only person responsible for manually labeling the evaluation datasets.

This means that some labels may reflect my own interpretation of ambiguous reviews.

I planned to relabel 50 test reviews to measure my own labeling consistency, but I have not completed this step yet.

**Limited rare-class examples**

Even after creating the rare-class supplement, the combined evaluation datasets contained only 21 too-cool complaints and 28 ashy complaints.

This limits how confidently I can evaluate model performance for these categories.

**Dataset representation**

The dataset only contains English-language Amazon reviews. The results may not represent customer reviews from other retailers, languages, or platforms.

**Data licensing**

The repository is currently private because I still need to confirm whether the original Amazon review text can be redistributed.

A future public version may include only the review IDs and my classification labels instead of the original review text.

## 10. Future Improvements
If I continue developing this project, I would like to focus on the following improvements.

**Collect more rare-class training examples**

I would manually label an additional 100 to 200 reviews containing too-cool and ashy complaints to improve the representation of these categories.

**Develop a hybrid model**

Since the zero-shot model performed best at identifying shade-related reviews and the fine-tuned model performed best at identifying common complaints, I would like to explore combining these approaches.

I would develop and validate this combination using the development dataset.

**Evaluate labeling consistency**

I would complete the planned relabeling of 50 test reviews to measure how consistently I apply my labeling rules.

**Perform additional error analysis**

Now that the final evaluations are complete, I would like to examine the incorrectly classified reviews to better understand the types of language that caused each model to fail.

**Compare against a large language model**

I would like to evaluate a large language model using the same test dataset to compare its performance against the three existing approaches.

**Develop an API and demonstration**

Eventually, I would like to create a small API and user interface where someone can enter a foundation review and receive the four classification results.

## 11. Frequently Asked Questions
### Why didn't I just use ChatGPT or another large language model?
I could have used a large language model to classify the reviews directly. However, my goal was to learn how different NLP approaches work and compare their performance.

Starting with keyword rules helped me understand the limitations of traditional text classification. Using a zero-shot model allowed me to experiment with pretrained language models, and fine-tuning gave me experience training a model for a specific task.

Smaller models can also run locally without requiring paid API requests.

I think comparing these approaches against a large language model would be a useful next step.

### Did developing the third model after seeing the test results affect the experiment?
Yes, it introduced a limitation into my experimental design.

After reviewing the first two models, I noticed that both struggled to identify too-warm complaints. This influenced my decision to develop a fine-tuned model.

However, I did not use the test dataset for training or hyperparameter tuning. The fine-tuned model was trained on separate data, tuned using the development dataset, committed to Git, and evaluated once on the final test dataset.

I included this limitation because I wanted to be transparent about how the project developed.

### Why did I use AI-generated training labels?
Manually labeling hundreds of reviews takes a significant amount of time.

Using Claude allowed me to create a larger training dataset based on the labeling rules I had already developed.

However, I wanted the evaluation to reflect human judgments rather than another AI model's predictions. This is why I manually labeled every review used for development and final evaluation.

### Why did I use macro F1 instead of accuracy?
The dataset contains an imbalance between common and rare classes.

A model could achieve high accuracy by frequently predicting common categories such as "good" and "not mentioned" without correctly identifying rare complaints.

Macro F1 gives each category equal importance, making it more appropriate for evaluating this classification problem.

### Why did I split the datasets by product?
Reviews for the same foundation may contain similar shade names, descriptions, and complaints.

If the same product appeared in both training and testing, the model could potentially recognize product-specific patterns rather than learning how to classify unfamiliar reviews.

Splitting by product helped reduce this risk.

### Was the project unsuccessful because I did not reach my target?
Although I did not reach my original undertone macro F1 target of 0.529, I still consider the project a valuable learning experience.

The fine-tuned model improved too-warm complaint detection from 21% to 71% and achieved the highest depth and undertone macro F1 scores.

The results also helped me identify specific areas where the models struggled and what I would need to improve in future versions.

### Why was the fine-tuned model's confidence interval narrower?
The fine-tuned model consistently failed to identify too-cool and ashy complaints.

Because these classes contributed an F1 score of zero in almost every bootstrap resample, there was less variation in the overall macro F1 score.

This means that the narrower confidence interval should not be interpreted as better performance on rare classes.

### Why did the zero-shot model perform better on development than testing?
The development dataset contained only eight too-warm complaints.

Some of the classification thresholds selected during tuning did not generalize well to the larger test dataset, which contained 38 too-warm complaints.

This helped me understand the risks of tuning models using small development datasets.

### What was the hardest part of the project?
Surprisingly, the hardest part was not implementing the machine learning models. It was developing consistent labeling rules.

Many reviews contained ambiguous statements that were difficult to classify.

I had to consider whether statements about natural appearance, skin undertones, packaging, or difficulty choosing a shade should count as shade judgments.

Creating rules that I could consistently apply across 647 reviews required more thought than I initially expected.

### What would I do differently if I started again?
I would collect more representative examples of rare complaints earlier in the project, create a larger development dataset, and plan all three model approaches before viewing any final test results.

I would also complete a labeling consistency check before evaluating the models.

## 12. How to Reproduce
**Requirements:** Python 3.12

**Development environment:** M1 MacBook Air

### Environment Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate

pip install datasets pandas torch transformers \
sentencepiece protobuf huggingface_hub
```

### Data Collection and Preparation
```bash
python find_amazon.py
python filter_foundation.py
python clean_categories.py
python clean_and_resplit.py
python find_rare.py
```

The data collection scripts stream the dataset from Hugging Face rather than downloading the entire dataset.

### Data Labeling
```bash
python label.py data/dev_labeled.csv
```

The labeling tool displays one review at a time and saves each response automatically.

### Model Development and Training
```bash
python evaluate.py baseline dev

python evaluate.py zeroshot dev
python tune_zeroshot.py

caffeinate -i python train_finetune.py
```

### Final Evaluation
```bash
python evaluate.py finetuned test --final
python evaluate.py finetuned rare --final
```

The fine-tuned model weights are approximately 0.75 GB and are not included in the repository. They can be recreated by running the training script.

## 13. Repository Structure
```
CONTRACT.md
baseline.py
zeroshot.py
tune_zeroshot.py
finetuned.py
train_finetune.py
evaluate.py
label.py
diagnose_nan.py
find_amazon.py
filter_foundation.py
clean_categories.py
clean_and_resplit.py
find_rare.py
data/
results/
```

| File                    | Purpose                                   |
| ----------------------- | ----------------------------------------- |
| CONTRACT.md             | Experiment rules, metrics, and change log |
| baseline.py             | Keyword-based classification              |
| zeroshot.py             | Zero-shot classification                  |
| tune_zeroshot.py        | Classification threshold tuning           |
| finetuned.py            | Fine-tuned model architecture             |
| train_finetune.py       | Model training                            |
| evaluate.py             | Model evaluation and confidence intervals |
| label.py                | Manual labeling tool                      |
| diagnose_nan.py         | Training error diagnostic script          |
| Data collection scripts | Data collection, filtering, and cleaning  |
| data/                   | Labeled datasets and training data        |
| results/                | Evaluation results and experiment logs    |

## 14. Acknowledgments
**Dataset**

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation.* arXiv:2403.03952.

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/)

**Pretrained Model**

[MoritzLaurer/deberta-v3-base-zeroshot-v2.0](https://huggingface.co/MoritzLaurer/deberta-v3-base-zeroshot-v2.0), MIT License.

**AI Assistance**

Claude (Anthropic) was used to assist with generating training labels based on my written labeling rules. All development and evaluation labels were manually created by me.

**Author:** Samira Sindha · [LinkedIn](https://www.linkedin.com/in/samirasindha/)

## Label consistency check

To see how reliable my own labels are, I relabeled 50 random test reviews (seed 2026) on Dec 31 without looking at my original answers, about two and a half weeks after the first pass. Relevance, depth and oxidizes agreed on 48, 49 and 50 of 50 (Cohen's kappa 0.83, 0.97 and 1.00).

Undertone looked worse at first: 37 of 50 (kappa 0.47). But all 13 disagreements were the same thing. Each was a review that says the color matches in general, which rule 1 counts as undertone good, and this time I labeled it not mentioned. After applying rule 1 the same way it was applied to the originals, undertone agreed on 50 of 50. Compared with my original labels from before the rule 1 fix, it agreed on 49 of 50. So my instinct is consistent, and rule 1 is a convention I have to apply on purpose rather than one I follow naturally.

The other two disagreements were relevance calls. On one (a review that only says "I mix two shades"), the original "not relevant" follows rule 3 and the new label was my mistake. On the other, the original label was wrong: the reviewer says the kit's foundation is too light and she would need it three shades darker, so it should be relevant and too light. I left the official test labels unchanged, because they were frozen before the models were scored, but this gives a rough idea of the label noise: about 1 clear error in 50 reviews.

The numbers are in `results/recheck.json`.
