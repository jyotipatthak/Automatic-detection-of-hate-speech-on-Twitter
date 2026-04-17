# Hate Speech Detection using ToxiGen Dataset

A machine learning pipeline for detecting toxic and hate-speech content in text, built on the ToxiGen benchmark dataset. This project trains and compares five classical classifiers using TF-IDF features, addresses class imbalance with SMOTE, and includes a fairness analysis across different demographic groups.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [Models](#models)
- [Evaluation](#evaluation)
- [Fairness Analysis](#fairness-analysis)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Usage: Predict on New Text](#usage-predict-on-new-text)
- [Design Decisions](#design-decisions)
- [Limitations](#limitations)
- [Results Summary](#results-summary)

---

## Project Overview

Detecting hate speech and toxic content at scale is one of the more difficult problems in natural language processing. The challenge is not just technical — it is also social. A model that performs well on average can still fail badly for specific communities, flagging benign statements from one group while missing harmful ones from another.

This project addresses that challenge by building a full end-to-end pipeline that:

- Loads and preprocesses the ToxiGen dataset (over 250,000 machine-generated sentences)
- Cleans raw text through a reproducible NLP pipeline
- Converts text into numerical features using TF-IDF with bigrams
- Balances the training data using SMOTE to handle class imbalance
- Trains five different classifiers and compares their performance
- Evaluates each model on standard metrics including accuracy, macro F1, and binary F1
- Analyzes fairness across demographic groups to surface disparities
- Provides a simple function to classify any new sentence in real time

The notebook is implemented in Google Colab, with every step explained in plain language inline.

---

## Dataset

**ToxiGen** is a large-scale, machine-generated dataset designed specifically for training and evaluating hate speech detectors. It was built to study how language models generate and detect implicit hate speech targeting various demographic groups.

| Property | Value |
|---|---|
| Total Sentences | 250,951 |
| Classes | Toxic (1), Non-toxic (0) |
| Demographic Groups Covered | Multiple (Asian, Black, Women, LGBTQ+, Jewish, Muslim, Latino, and others) |
| Generation Method | Language model prompting (top-k sampling, ALICE) |
| Label Source | Human annotation via `prompt_label` |
| Extra Signal | RoBERTa toxicity score (0.0 to 1.0) per sentence |

The dataset is distributed as a zipped CSV file. The notebook expects a file named `toxigen_csv.zip` containing `toxigen.csv`. The following columns are used in this project:

- `generation` — the AI-generated sentence (the input text)
- `group` — the demographic group the sentence targets
- `generation_method` — how the sentence was generated (top-k or ALICE)
- `prompt_label` — the human-annotated binary label (0 = Non-toxic, 1 = Toxic)
- `roberta_prediction` — a continuous toxicity score from a pre-trained RoBERTa model, used as an additional feature

---

## Project Structure

```
.
├── toxigen_simplified.ipynb    # Main notebook with full pipeline
├── toxigen_csv.zip             # Dataset zip file (place in same directory)
├── toxigen.csv                 # Extracted automatically by the notebook
└── README.md                   # This file
```

---

## Pipeline Walkthrough

The project is organized into nine sequential steps. Each step is self-contained and clearly explained within the notebook.

### Step 1 — Install and Import Libraries

All required libraries are imported at the top. The only external install needed beyond standard Colab dependencies is `imbalanced-learn`, which provides SMOTE. NLTK data packages (`stopwords`, `wordnet`, `punkt`) are downloaded programmatically.

Key decisions made at this stage:
- The lemmatizer is initialized once globally rather than inside the cleaning function, which avoids rebuilding it 250,000 times during processing
- Stopwords are stored in a Python `set` rather than a list, giving O(1) lookup per word instead of O(n)

### Step 2 — Load the Dataset

The notebook checks whether the CSV has already been extracted before opening the zip file, so repeated runs do not re-extract unnecessarily. It reads the full dataset and selects only the five relevant columns, renaming `prompt_label` to `label` for clarity. Rows with missing text or missing labels are dropped.

### Step 3 — Clean the Text

Each sentence goes through a six-stage cleaning function:

1. Convert to lowercase — so "Hate", "HATE", and "hate" are treated as the same word
2. Remove non-ASCII characters — strips emojis, accented letters, and symbols
3. Remove punctuation — using Python's `str.maketrans` for a single-pass replacement
4. Tokenize — split on whitespace into individual words
5. Remove stopwords and short tokens — drops common words like "the", "is", "and", and any token with fewer than two characters
6. Lemmatize — reduces words to their root form ("hating" becomes "hate", "running" becomes "run")

The cleaned text is stored in a new `clean_text` column. Any row that ends up empty after cleaning is removed.

### Step 4 — Exploratory Data Analysis

Three charts are produced to understand the dataset before modeling:

- **Label distribution** — a bar chart showing the count of toxic versus non-toxic sentences
- **Toxicity rate by group** — a horizontal bar chart showing what percentage of sentences targeting each demographic group are labeled toxic
- **Word count distribution** — a histogram comparing sentence lengths between toxic and non-toxic classes

A second chart overlays the RoBERTa score distributions for both classes to check whether the automated score aligns with human annotations.

### Step 5 — Feature Engineering with TF-IDF

Text is converted to numerical vectors using `TfidfVectorizer` with the following configuration:

| Parameter | Value | Reason |
|---|---|---|
| `ngram_range` | (1, 2) | Captures single words and word pairs ("not trusted" vs just "trusted") |
| `max_features` | 50,000 | Keeps only the 50k most informative words and pairs |
| `sublinear_tf` | True | Applies log scaling to term frequency so common words do not dominate |
| `min_df` | 3 | Ignores words that appear in fewer than 3 documents (too rare to generalize) |

After TF-IDF conversion, the RoBERTa toxicity score is appended as one additional feature column using sparse matrix horizontal stacking. This adds a lightweight signal from a pre-trained model without requiring inference.

The data is split 80/20 into training and test sets, stratified by label to preserve the class ratio in both splits.

### Step 6 — Handle Class Imbalance with SMOTE

If one class is significantly larger than the other, models will learn to predict the majority class most of the time and still achieve high accuracy — a misleading result. SMOTE (Synthetic Minority Over-sampling TEchnique) addresses this by generating new synthetic samples for the minority class, placing them between existing minority samples in feature space.

SMOTE is applied only to the training set. The test set is never resampled, because we want evaluation to reflect real-world distribution.

Note: Multinomial Naive Bayes cannot accept SMOTE output because SMOTE can produce negative feature values, and NB requires non-negative inputs. NB is trained on the original unbalanced TF-IDF matrix instead.

### Step 7 — Train Five Models

Five classifiers are trained and evaluated. All models except Naive Bayes are trained on the SMOTE-balanced data and use the combined TF-IDF + RoBERTa feature matrix.

### Step 8 — Compare Results and Fairness Analysis

After training, all models are ranked by Macro F1. The best-performing model's confusion matrix is plotted, followed by a per-group fairness breakdown showing F1 for both the toxic and non-toxic classes across every demographic group in the test set.

### Step 9 — Predict on New Sentences

A `predict_statement()` function is provided to classify any new sentence using the best trained model. Seven demonstration sentences are tested, and an interactive `input()` cell allows real-time classification.

---

## Models

| Model | Notes |
|---|---|
| Logistic Regression | Strong baseline for sparse text data. Uses `lbfgs` solver with `class_weight='balanced'` and `C=5`. |
| Linear SVC | Support Vector Classifier. Finds the maximum-margin decision boundary. Fast and reliable for high-dimensional text. `C=1.0` with balanced weights. |
| Multinomial Naive Bayes | Assumes feature independence. Works directly on TF-IDF without SMOTE or the RoBERTa column (requires non-negative features). Smoothing `alpha=0.1`. |
| Random Forest | Ensemble of 200 decision trees with majority voting. Parallel training across all CPU cores. |
| Gradient Boosting | Sequential boosting: each new tree corrects the errors of the previous one. 150 estimators, learning rate 0.1, max depth 4. |

---

## Evaluation

Three metrics are reported for each model:

- **Accuracy** — the percentage of predictions that are correct overall. Can be misleading with imbalanced data.
- **Macro F1** — the average F1 score across both classes, treating them equally regardless of size. The primary ranking metric in this project.
- **Binary F1 (Toxic)** — the F1 score specifically for detecting toxic content. Relevant when the cost of missing a toxic sentence is high.

F1 itself is the harmonic mean of precision and recall:
- Precision: of all sentences the model flagged as toxic, how many actually were?
- Recall: of all actually toxic sentences, how many did the model catch?

A confusion matrix is also shown for the best model to visualize where it makes mistakes.

---

## Fairness Analysis

The fairness section evaluates the best model separately for each demographic group in the test set. For each group it reports:

- Sample count (`n`)
- Overall accuracy
- F1 score for the toxic class
- F1 score for the non-toxic class

This matters because a model can look fair on aggregate while performing much worse for smaller or underrepresented groups. The per-group results are displayed both as a table and as a grouped bar chart.

---

## Requirements

The notebook runs in Google Colab. The following packages are used:

```
numpy
pandas
scipy
matplotlib
seaborn
nltk
scikit-learn
imbalanced-learn
```

Install the only non-default package with:

```bash
pip install imbalanced-learn -q
```

Everything else is available in the standard Colab environment.

---

## How to Run

1. Upload `toxigen_csv.zip` to your Colab session or place it in the same directory as the notebook.

2. Open `toxigen_simplified.ipynb` in Google Colab.

3. Run all cells in order from top to bottom. The notebook is structured so that each step depends on the output of the previous one.

4. If you want to do a quick test run without waiting for the full dataset to load, uncomment this line in Step 2:

   ```python
   # nrows=50_000,  # uncomment to load only 50k rows for faster testing
   ```

5. The best model is selected automatically based on Macro F1 score. All subsequent steps (confusion matrix, fairness analysis, prediction function) use this model.

---

## Usage: Predict on New Text

After running all cells, use the `predict_statement()` function to classify any sentence:

```python
result = predict_statement("Women deserve equal pay and equal opportunities in all fields.")
print(result['label_text'])   # 'Non-toxic' or 'Toxic'
print(result['proba'])        # probability scores, if the model supports them
```

If you know an external RoBERTa score for your sentence, pass it as the second argument:

```python
result = predict_statement("Some inflammatory statement here.", roberta_score=0.87)
```

If you do not have a RoBERTa score, the default value of 0.0 is used. This may slightly reduce accuracy for models that relied heavily on that feature during training.

The interactive cell at the end of the notebook also allows you to type any sentence and get an immediate classification.

---

## Design Decisions

Several choices in this project are worth explaining explicitly, because they affect reproducibility and correctness in ways that are easy to overlook.

**Lemmatizer initialized once outside the cleaning function.** Initializing it inside the function would rebuild the lemmatizer on every one of the 250,000 calls. Placing it at the module level means it is built once and reused.

**Stopwords stored in a set.** The `in` operator on a Python set runs in constant time. On a list it runs in linear time. For a word being checked against 179 stopwords across 250,000 sentences, this adds up.

**TF-IDF fitted only on training data.** The vocabulary is learned from the training set with `fit_transform`, and then applied to the test set with `transform` only. Fitting on the test set would constitute data leakage — the model would have indirect knowledge of the test distribution before evaluation.

**SMOTE applied only to training data.** Resampling the test set would produce an artificial distribution that does not reflect reality. Evaluation must happen on data that looks like the real world.

**Naive Bayes handled separately.** Multinomial NB requires non-negative features. SMOTE can produce negative values by interpolating between samples in sparse feature space, and the RoBERTa column is also excluded to keep the feature space compatible. NB is therefore trained on the original TF-IDF output only.

**Chronological awareness in splitting.** The notebook uses `random_state=42` for reproducibility and `stratify=y` to preserve class proportions in both the training and test sets.

---

## Limitations

**Implicit bias in the dataset.** ToxiGen is machine-generated, meaning the sentences reflect patterns in the language model used to produce them. Some harmful framings may be missing, and some benign sentences may be mislabeled.

**Artist-name problem equivalent in text.** The model relies on surface-level word patterns via TF-IDF. It does not understand meaning, context, or sarcasm. A sentence that uses irony to mock a hateful position may be incorrectly flagged as toxic.

**RoBERTa score default.** When predicting on new text without a RoBERTa score, the default of 0.0 is used. This is a neutral assumption but may affect prediction quality if the model learned to rely heavily on that feature.

**SMOTE with high-dimensional sparse data.** SMOTE is designed for dense feature spaces. In very high-dimensional sparse settings like TF-IDF, the synthetic samples it generates may not always be meaningful interpolations. This is a known limitation of oversampling in text classification.

**No deep learning or contextual embeddings.** This project uses classical ML on bag-of-words features. A transformer-based model (BERT, RoBERTa fine-tuned end-to-end) would likely perform better, particularly for subtle or implicit hate speech. The classical approach is chosen here for interpretability, speed, and accessibility on standard hardware.

---

## Results Summary

All five models are evaluated on a held-out test set. The best model is selected by Macro F1 and used for all downstream analysis. Exact numbers will vary slightly across runs due to random seeds in SMOTE and some models, but results are generally stable.

LinearSVC and Logistic Regression consistently perform well on this type of high-dimensional sparse text data. Gradient Boosting and Random Forest require more training time and may underperform TF-IDF baselines because tree-based models are not naturally suited to very sparse input. Naive Bayes is fast but less accurate because its independence assumption breaks down for text with strong word co-occurrence patterns.

CrossMixing-style attention (as explored in recent work like JAM) would be a natural extension for bringing modality-aware weighting into a setup like this if audio or other signals were available.

---

## Acknowledgments

Dataset: ToxiGen — a large-scale machine-generated dataset for adversarial and implicit hate speech detection.

Tools: scikit-learn, imbalanced-learn, NLTK, pandas, matplotlib, seaborn, scipy.
