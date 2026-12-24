# D683 Advanced AI and ML: Online Shopper Purchase Prediction

This project predicts whether an online shopping session ends in a purchase, using the UCI Online Shoppers Purchasing Intention dataset. It compares Logistic Regression, Random Forest, and Gradient Boosting against an always-"no purchase" baseline, using purchase-class F1 as the main metric.

## Requirements

**Software**
- Python 3.8.10 (Python 3.8 or later)
- Git
- Libraries and exact versions listed in `requirements.txt` (pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn, joblib)
- Developed in Visual Studio Code with its integrated terminal

**Hardware**
- Developed on a MacBook Air, Apple M1 chip, 8 GB RAM, macOS
- No GPU required. The full pipeline runs in about 10 to 15 minutes, most of it hyperparameter tuning.

## Instructions to run the application

### 1. Clone the repository and switch to the dev branch

```
git clone https://gitlab.com/wgu-gitlab-environment/student-repos/samirasindha/d683-advanced-ai-and-ml.git
cd d683-advanced-ai-and-ml
git checkout dev
```

### 2. Create a virtual environment and install the requirements

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

### 3. Check the dataset

The dataset is included at `data/raw/online_shoppers_intention.csv`. If it is missing, download it from the UCI Machine Learning Repository (CC BY 4.0) and place it in `data/raw/`:
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

### 4. Run the application

All commands are run from the `src` folder:

```
cd src
python3 main.py
```

`main.py` runs every step in order. Each step can also be run on its own, in this order:

| Step | Command | What it does |
| --- | --- | --- |
| Data check | `python3 preprocessing.py` | Loads the data and prints row count, missing values, duplicates, and purchase rate |
| 1. Preprocess | `python3 export_preprocessed.py` | Imputes missing values, scales numeric features, one-hot encodes categorical features, and saves the processed training and test sets to `data/processed/` |
| 2. Train | `python3 train_models.py` | Trains Logistic Regression, Random Forest, and Gradient Boosting and saves them to `outputs/models/` |
| 3. Evaluate | `python3 evaluate.py` | Scores all models on the held-out test set with accuracy, precision, recall, and F1 |
| 4. Cross-validate | `python3 baseline_cv.py` | Stratified 5-fold cross-validation on the training set, with and without PageValues |
| 5. Tune | `python3 tune_model.py` | Tunes Random Forest and Gradient Boosting with RandomizedSearchCV and saves the best as the final model |
| 6. Evaluate again | `python3 evaluate.py` | Adds the tuned final model to the test set results |

## Project structure

```
data/raw/                      original dataset
data/processed/                preprocessed training and test sets
src/
  config.py                    paths, column groups, and settings
  preprocessing.py             loading, cleaning, stratified split, preprocessing pipeline
  export_preprocessed.py       saves the preprocessed dataset
  models.py                    model definitions and scoring
  train_models.py              trains and saves the three models
  evaluate.py                  test set evaluation and charts
  baseline_cv.py               cross-validation comparison
  tune_model.py                hyperparameter tuning
  main.py                      runs all steps in order
outputs/                       results, saved models, and figures
```

## Outputs

- `data/processed/train_preprocessed.csv`, `data/processed/test_preprocessed.csv`
- `outputs/models/*.joblib`
- `outputs/test_results.csv`, `outputs/classification_report.txt`
- `outputs/baseline_cv_results.csv`, `outputs/tuning_results.csv`
- `outputs/figures/confusion_matrix_<model>.png`, `outputs/figures/test_metrics_comparison.png`, `outputs/figures/cv_f1_comparison.png`

## Results

**Cross-validation (training set, 5 folds, purchase-class F1):** With PageValues, Logistic Regression scored 0.617, Random Forest 0.612, and Gradient Boosting 0.658. Without PageValues, scores dropped to 0.397, 0.135, and 0.112, showing the models depend heavily on this feature. PageValues was kept in the final model.

**Hyperparameter tuning (RandomizedSearchCV, 25 iterations):** Random Forest improved from 0.612 to 0.687 cross-validated F1. Gradient Boosting improved slightly, from 0.658 to 0.660. The tuned Random Forest was selected as the final model based on cross-validation, before the test set was used.

**Final test set evaluation:** The tuned Random Forest reached an F1 score of 0.662 on the purchase class (precision 0.636, recall 0.691, accuracy 0.891), meeting the project goal of at least 0.60. The always-"no purchase" baseline scored 0.845 accuracy but 0.000 F1, which shows why accuracy alone is misleading on this imbalanced dataset.

## Limitations

PageValues is derived from page values tied to e-commerce transactions, so it may not be fully available early in a live visit. Because performance drops sharply without it, these results describe how well purchases can be predicted from full-session summaries. Using the model during a live visit would require testing with only the information available at that point.
