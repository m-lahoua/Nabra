
# NABRA — Sentiment Analysis

## Overview

This module classifies Moroccan Darija text into three sentiments:
Positive, Negative and Neutral.

It receives transcribed text from the ASR module.

## Dataset — AfriSenti

- Source: [AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti)
- Language: Moroccan Darija (`ary`)
- Features: `tweet`, `label`
- Published size: 9,762 samples
- Predefined training, validation and test splits

## 1. Exploratory Data Analysis

**Notebook:** `experiments/afrisenti/01_data_exploration.ipynb`

### Data Quality

| Check | Result |
|---|---:|
| Loaded training samples | 5,583 |
| Missing values | 0 |
| Duplicate training rows | 20 |
| Conflicting labels | 0 |
| Train/Validation overlap | 2 |
| Train/Test overlap | 0 |
| Validation/Test overlap | 0 |

The dataset is generally clean. Duplicate training samples and
overlapping validation texts will be removed from the training set.

The loaded training size differs from the published count by one.

### Writing Script Distribution

| Script | Samples | Percentage |
|---|---:|---:|
| Arabic | 3,261 | 58.41% |
| Latin | 2,276 | 40.77% |
| Mixed | 46 | 0.82% |

Arabic and mixed-script tweets are selected for the initial model
to align with the expected Arabic-script ASR output.

### Sentiment Distribution

| Sentiment | Original | After Script Filtering |
|---|---:|---:|
| Negative | 1,664 | 1,150 |
| Neutral | 2,161 | 971 |
| Positive | 1,758 | 1,186 |
| Total | 5,583 | 3,307 |

Filtering improves class balance while reducing dataset size.
No artificial class balancing is planned at this stage.

### Text Length Analysis

- Average tweet length: 13 words.
- Median length: 12 words.
- 99% of Arabic and mixed-script tweets contain 36 words or fewer.
- Maximum length: 119 words.

Short tweets can express meaningful sentiment, so no samples
are excluded solely based on length.

### Text Noise Analysis

| Artifact | Percentage |
|---|---:|
| Trailing apostrophes | 55.07% |
| Numbers | 8.04% |
| Repeated quotation marks | 1.39% |
| Hashtags and underscores | 0.64% each |
| URLs | 0.03% |
| User mentions | 0% |

Manual inspection also revealed inconsistent Arabic Unicode
representations, requiring Unicode normalization.

### Conclusion

The dataset is suitable for sentiment classification. Preprocessing
will focus on script filtering, deduplication, Unicode normalization
and text cleaning while preserving sentiment-bearing information.

**Limitation:** Social media text differs from spoken Darija.
The impact of this domain gap and ASR transcription errors
will be evaluated during pipeline integration.

---

## 2. Data Preprocessing

**Notebook:** `experiments/afrisenti/02_data_preprocessing.ipynb`

### Text Cleaning and Normalization

A reusable preprocessing pipeline was implemented to ensure
consistent processing of dataset samples and ASR transcriptions.

| Operation | Purpose |
|---|---|
| Unicode normalization (NFKC) | Standardize character representations |
| URL and mention removal | Remove social media noise |
| Hashtag processing | Preserve words while removing symbols |
| Underscore replacement | Restore word separation |
| Trailing apostrophe removal | Remove formatting artifacts |
| Repeated quotation normalization | Reduce formatting noise |
| Diacritic and Tatweel removal | Reduce Arabic spelling variations |
| Whitespace normalization | Ensure consistent text formatting |

Numbers, emojis, negation words and repeated letters were preserved
to avoid losing sentiment information.

The pipeline was tested for idempotence to ensure consistent
preprocessing.

### Script Filtering

Latin-only samples were excluded from training and validation
to align with the expected Arabic-script ASR output.

| Split | Original | After Filtering | Removed |
|---|---:|---:|---:|
| Training | 5,583 | 3,307 | 2,276 |
| Validation | 494 | 281 | 213 |

The full test dataset was preserved for final evaluation.

Both filtered splits have similar sentiment class distributions,
so additional class balancing was not considered necessary.

### Dataset Integrity

The downloaded files contain fewer samples than the published
dataset statistics. Direct file inspection confirmed that this
discrepancy was not caused by pandas parsing.

| Check After Normalization | Result |
|---|---:|
| Empty training or validation texts | 0 |
| Duplicate training texts | 23 |
| Duplicate validation texts | 0 |
| Conflicting training or validation labels | 0 |
| Training/Validation overlap | 3 |
| Training/Test overlap | 0 |
| Validation/Test overlap | 0 |

Duplicate training texts and overlapping training samples were
removed to prevent redundancy and data leakage.

### Label Encoding

| Sentiment | Label ID |
|---|---:|
| Negative | 0 |
| Neutral | 1 |
| Positive | 2 |

### Final Dataset

| Split | Final Samples |
|---|---:|
| Training | 3,281 |
| Validation | 281 |
| Test | 2,961 |

The processed datasets were exported in TSV format to
`data/processed/afrisenti/`, containing four columns:

- `text`: Preprocessed text.
- `label`: Original sentiment category.
- `label_id`: Numerical class identifier.
- `script`: Detected writing script.

### Conclusion

The preprocessing pipeline produced clean, consistently formatted
and numerically labeled datasets ready for model training.

The original files remain unchanged, and the full test set is
reserved for final evaluation.

---

## 3. Baseline Model

**Notebook:** `experiments/afrisenti/03_baseline_model.ipynb`

### Model and Methodology

TF-IDF combined with Logistic Regression was selected as a
traditional machine learning baseline for comparison with
future deep learning models.

TF-IDF was fitted exclusively on training data to prevent
data leakage.

| Parameter | Value |
|---|---|
| N-gram range | (1, 2) |
| Minimum document frequency | 2 |
| Sublinear TF | True |
| Vocabulary size | 6,901 |
| Logistic Regression C | 1.0 |
| Maximum iterations | 1,000 |
| Solver | lbfgs |

### Performance

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 95.73% | 83.63% |
| Macro F1 | 95.84% | 84.37% |

### Per-Class Evaluation

| Sentiment | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 79.25% | 80.77% | 80.00% |
| Neutral | 92.31% | 93.51% | 92.90% |
| Positive | 81.44% | 79.00% | 80.20% |

### Error Analysis

- 235 correct predictions out of 281 validation samples.
- 46 incorrect predictions.
- 35 errors involve confusion between positive and negative.
- Neutral is the best-performing class.
- The training-validation Macro F1 gap of 11.47 percentage
  points suggests some overfitting.

Manual testing also revealed difficulties with negation,
sarcasm, figurative language and unseen vocabulary.

For example, "هاد المنتوج زوين بزاف" was incorrectly classified
as negative. Feature analysis revealed that the positive
contribution of "زوين" was outweighed by other word associations,
while important contextual bigrams were unrecognized.

### Model Export

The fitted TF-IDF vectorizer and Logistic Regression classifier
were saved together as a reusable pipeline:

`models/afrisenti/baseline_model.joblib`

### Conclusion

The baseline achieves a promising validation Macro F1 of 84.37%.
However, its contextual limitations motivate the evaluation of
deep learning models.

The test set remains reserved for final evaluation.

---

## 4. Deep Learning Model — MARBERT

**Notebook:** `experiments/afrisenti/04_marbert_model.ipynb`

### Model Selection

MARBERT (`UBC-NLP/MARBERT`) was selected because it is a
pretrained Transformer designed for dialectal and standard Arabic,
with contextual understanding and subword tokenization.

### Tokenization

| Parameter | Value |
|---|---:|
| Vocabulary size | 100,000 |
| Average sequence length | 20.12 tokens |
| 99th percentile | 50 tokens |
| Maximum sequence length | 64 tokens |
| Padding | Dynamic |

### Partial Fine-Tuning

To accommodate the RTX 3050's 4 GB VRAM, the embedding layer
and first eight Transformer layers were frozen.

| Parameters | Count |
|---|---:|
| Total | 162,843,651 |
| Frozen | 133,899,264 |
| Trainable | 28,944,387 |

Only 17.77% of the model parameters were trained.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Epochs | 4 |
| Learning rate | 3e-5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Batch size | 4 |
| Gradient accumulation | 8 |
| Effective batch size | 32 |
| Mixed precision | FP16 |
| Peak allocated GPU memory | 1.16 GB |

### Training Results

| Epoch | Training Loss | Validation Loss | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| 1 | 2.2429 | 0.2743 | 90.75% | 91.23% |
| 2 | 1.8795 | 0.2569 | 91.10% | 91.46% |
| 3 | 1.3888 | 0.2561 | 91.46% | 91.92% |
| 4 | 0.9826 | 0.2568 | 92.53% | 92.94% |

Epoch 4 was selected based on the highest validation Macro F1.

### Per-Class Evaluation

| Sentiment | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 91.26% | 90.38% | 90.82% |
| Neutral | 98.67% | 96.10% | 97.37% |
| Positive | 89.32% | 92.00% | 90.64% |

### Baseline Comparison

| Metric | Logistic Regression | MARBERT |
|---|---:|---:|
| Validation Accuracy | 83.63% | 92.53% |
| Validation Macro F1 | 84.37% | 92.94% |
| Incorrect predictions | 46 | 21 |

MARBERT improved Macro F1 by 8.57 percentage points
and reduced classification errors by 54.35%.

### Error Analysis

- 33 baseline errors corrected.
- 8 new errors introduced.
- 13 samples misclassified by both models.

MARBERT correctly classified "هاد المنتوج زوين بزاف" as positive,
unlike the baseline. However, difficulties with sarcasm,
mixed sentiments and ambiguous neutral statements remain.

### Model Export

The fine-tuned model and tokenizer were saved to:

`models/afrisenti/marbert_final/`

### Conclusion

Partial fine-tuning of MARBERT significantly improved validation
performance while maintaining low GPU memory consumption.

MARBERT is the selected candidate for pipeline integration,
pending final test-set evaluation.

---

## 5. Final Evaluation

**Notebook:** `experiments/afrisenti/05_final_evaluation.ipynb`

### Evaluation Strategy

Both trained models were evaluated without further training on:

- Full test dataset: 2,961 samples.
- Arabic and mixed-script subset: 1,442 samples.

The second scenario is more relevant to the expected ASR output.

### Test Results

| Dataset | Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Full Test | Logistic Regression | 51.10% | 48.35% | 49.50% |
| Full Test | MARBERT | 42.11% | 41.87% | 42.75% |
| Arabic + Mixed | Logistic Regression | 67.34% | 66.94% | 68.62% |
| Arabic + Mixed | MARBERT | 53.05% | 48.98% | 50.14% |

### Per-Class F1 — Arabic and Mixed Scripts

| Sentiment | Logistic Regression | MARBERT |
|---|---:|---:|
| Negative | 54.20% | 49.95% |
| Neutral | 79.65% | 28.03% |
| Positive | 66.96% | 68.95% |

Despite outperforming Logistic Regression during validation,
MARBERT demonstrated significantly weaker test generalization.

### Generalization Analysis

| Model | Validation Macro F1 | Target Test Macro F1 | Drop |
|---|---:|---:|---:|
| Logistic Regression | 84.37% | 66.94% | 17.43 pp |
| MARBERT | 92.94% | 48.98% | 43.96 pp |

The following diagnostic checks were performed:

- Label mappings were verified for both models.
- The exported MARBERT model reproduced its original validation
  Macro F1 of 92.94%.
- Near-duplicate analysis found no strong evidence of widespread
  similarity-based data leakage.

### Prediction Distribution

| Sentiment | Actual | Logistic Regression | MARBERT |
|---|---:|---:|---:|
| Negative | 22.40% | 35.44% | 51.18% |
| Neutral | 35.58% | 28.50% | 7.98% |
| Positive | 42.02% | 36.06% | 40.85% |

MARBERT overpredicts negative sentiment and struggles with neutral
sentiment, achieving only 17.15% neutral recall on the target test set.

### Distribution Shift

| Neutral Text Length | Training | Validation | Test |
|---|---:|---:|---:|
| Average words | 15.57 | 16.39 | 11.16 |
| Median words | 15 | 16 | 11 |

Manual inspection suggested differences in topics, vocabulary,
and writing style between dataset splits.

MARBERT also appears to confuse objective descriptions of negative
events with negative personal opinions.

These observations suggest possible contributing factors to the
generalization failure, but do not establish a definitive cause.

### Results Export

Evaluation metrics were saved to:

`results/afrisenti/final_test_metrics.csv`

### Conclusion and Future Experiments

Logistic Regression currently achieves stronger held-out test
performance, despite MARBERT's superior validation results.

Further experiments will investigate:

- Fine-tuning MARBERT using Arabic, Arabizi and mixed-script data.
- Improved regularization and early stopping.
- Alternative Darija-specific pretrained models.
- Independent evaluation on labeled Darija transcriptions.

Existing models and experimental results will be preserved.
Future improvements should be confirmed on fresh evaluation data
rather than through repeated optimization against the original test set.

---

## 6. MDMD — Exploratory Data Analysis

**Notebook:** `experiments/mdmd/01_data_exploration.ipynb`

### Dataset Selection

MDMD was selected to investigate whether a larger labeled dataset
could improve generalization compared to AfriSenti.

- Source: https://github.com/otman-gi/MDMD
- Total records: 42,000 manually labeled Facebook comments.
- Sentiment labels: Positive (1), Negative (2), Neutral (3).

### Language Filtering

| Selection | Samples |
|---|---:|
| All languages | 42,000 |
| Arabic and Latin Darija | 31,393 |
| Arabic-script Darija | 13,209 |
| Strictly Arabic-script Darija | 13,080 |

Latin and mixed-script comments were excluded to match the
expected ASR output.

### Data Quality

No missing values, empty comments, exact duplicates or conflicting
labels were detected within the Darija subset.

### Sentiment Distribution

| Sentiment | Samples | Percentage |
|---|---:|---:|
| Negative | 4,726 | 36.13% |
| Neutral | 6,022 | 46.04% |
| Positive | 2,332 | 17.83% |

The dataset exhibits class imbalance, particularly for positive
sentiment. Class-weighted training will be considered.

### Text Characteristics

- Average Arabic-script comment length: 5.44 words.
- Maximum comment length: 10 words.
- Minimal social media formatting artifacts were detected.

The short comment length may limit generalization to longer
ASR transcriptions.

### Conclusion

MDMD provides substantially more Arabic-script Darija data than
AfriSenti. Preprocessing will include normalization, deduplication
and stratified training, validation and test splitting.

---

## 7. MDMD — Data Preprocessing

**Notebook:** `experiments/mdmd/02_data_preprocessing.ipynb`

### Text Filtering and Normalization

Only Arabic-script Darija comments were retained to ensure
compatibility with the expected ASR output.

The preprocessing pipeline includes:

- Unicode normalization (NFKC).
- Arabic diacritic and Tatweel removal.
- Whitespace normalization.

Numbers, punctuation, emojis and negation words were preserved.

### Data Quality

| Operation | Samples |
|---|---:|
| Arabic-only samples | 13,080 |
| Texts modified by normalization | 273 |
| Empty texts | 0 |
| Removed conflicting samples | 2 |
| Removed remaining duplicates | 1 |
| Final samples | 13,077 |

Deduplication was performed before splitting to prevent exact-text
data leakage.

### Label Encoding

The original MDMD labels were mapped to the same identifiers
used in the AfriSenti experiment.

| Sentiment | MDMD Label | Label ID |
|---|---:|---:|
| Negative | 2 | 0 |
| Neutral | 3 | 1 |
| Positive | 1 | 2 |

### Stratified Dataset Splitting

An 80/10/10 stratified split was performed using random seed 42.

| Sentiment | Training | Validation | Test |
|---|---:|---:|---:|
| Negative | 3,781 | 473 | 472 |
| Neutral | 4,816 | 602 | 603 |
| Positive | 1,864 | 233 | 233 |
| Total | 10,461 | 1,308 | 1,308 |

Class proportions remain approximately identical across all splits.
No exact-text overlap was detected between them.

### Dataset Export

The processed datasets were exported to `data/processed/mdmd/`
in TSV format, containing `text`, `label`, `label_id` and `script`.

### Conclusion

MDMD preprocessing produced 13,077 unique, normalized and
consistently labeled Arabic-script Darija samples.

The positive class remains underrepresented. Class-weighted
training will be considered to address this imbalance.

The test set is reserved for final evaluation.

---

## 8. MDMD — Baseline Model

**Notebook:** `experiments/mdmd/03_baseline_model.ipynb`

### Methodology

TF-IDF and Logistic Regression were trained using the same
configuration as the AfriSenti baseline for methodological consistency.

Two configurations were evaluated:

- Standard Logistic Regression.
- Class-weighted Logistic Regression (`class_weight="balanced"`).

### Original Baseline Performance

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 83.70% | 66.21% |
| Macro F1 | 82.36% | 64.02% |

The training-validation Macro F1 gap of 18.34 percentage
points suggests overfitting.

### Class Weighting Experiment

| Metric | Original | Class Weighted |
|---|---:|---:|
| Validation Accuracy | 66.21% | 65.98% |
| Validation Macro F1 | 64.02% | 66.15% |
| Negative F1 | 63.22% | 66.60% |
| Neutral F1 | 70.14% | 65.19% |
| Positive F1 | 58.70% | 66.67% |
| Positive Recall | 48.50% | 73.39% |

Class weighting improved Macro F1 by 2.13 percentage points
and positive sentiment recall by 24.89 percentage points,
at the cost of slightly lower overall accuracy.

### Selected Baseline

The class-weighted model was selected based on its higher
validation Macro F1 and more balanced per-class performance.

### Model Export

Both fitted pipelines were saved for comparison:

- `models/mdmd/baseline_unweighted.joblib`
- `models/mdmd/baseline_weighted.joblib`

### Conclusion

The selected MDMD baseline achieves a validation Macro F1 of
66.15%, establishing a reference for deep learning experiments.

The results demonstrate the importance of addressing class
imbalance during training.

The test dataset remains reserved for final evaluation.

---

## 9. MDMD — Deep Learning Model: DarijaBERT

**Notebook:** `experiments/mdmd/04_darijabert_model.ipynb`

### Model Selection

DarijaBERT (`SI2M-Lab/DarijaBERT`) was selected because it is
specifically pretrained on Moroccan Darija, aligning with our
Arabic-script MDMD dataset.

### Tokenization

| Parameter | Value |
|---|---:|
| Vocabulary size | 80,000 |
| Average sequence length | 8.99 tokens |
| 99th percentile | 16 tokens |
| Maximum sequence length | 64 tokens |
| Padding | Dynamic |

### Partial Fine-Tuning

The embedding layer and first six Transformer layers were frozen
to reduce GPU memory requirements.

| Parameters | Count |
|---|---:|
| Total | 147,483,651 |
| Frozen | 104,363,520 |
| Trainable | 43,120,131 |

Only 29.24% of the parameters were trained.

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Maximum epochs | 6 |
| Learning rate | 2e-5 |
| Optimizer | AdamW |
| Weight decay | 0.01 |
| Warmup steps | 100 |
| Batch size | 8 |
| Gradient accumulation | 4 |
| Effective batch size | 32 |
| Loss | Weighted cross-entropy |
| Mixed precision | FP16 |
| Early stopping patience | 2 |
| Peak allocated GPU memory | 1.21 GB |

Class weights were calculated from training class frequencies
to address sentiment imbalance.

### Training Results

| Epoch | Validation Loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| 1 | 0.6409 | 67.28% | 67.86% |
| 2 | 0.6564 | 67.66% | 68.02% |
| 3 | 0.6367 | 69.95% | 70.30% |
| 4 | 0.6526 | 72.48% | 72.42% |
| 5 | 0.6788 | 71.33% | 71.60% |
| 6 | 0.6907 | 71.94% | 72.29% |

Epoch 4 was selected based on the highest validation Macro F1.
Increasing validation loss in later epochs suggests potential
overfitting.

### Per-Class Evaluation

| Sentiment | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 74.77% | 67.65% | 71.03% |
| Neutral | 71.93% | 74.92% | 73.39% |
| Positive | 69.96% | 75.97% | 72.84% |

### Baseline Comparison

| Metric | Weighted Baseline | DarijaBERT |
|---|---:|---:|
| Validation Accuracy | 65.98% | 72.48% |
| Validation Macro F1 | 66.15% | 72.42% |
| Negative F1 | 66.60% | 71.03% |
| Neutral F1 | 65.19% | 73.39% |
| Positive F1 | 66.67% | 72.84% |

DarijaBERT improved Macro F1 by 6.27 percentage points
and achieved better performance across all three classes.

### Error Analysis

- 224 baseline errors corrected.
- 139 new errors introduced.
- 221 samples misclassified by both models.
- 85 additional correct predictions overall.

Manual testing revealed remaining difficulties with negation,
ambiguous expressions and potentially inconsistent annotations.

### Model Export

The fine-tuned model and tokenizer were saved to:

`models/mdmd/darijabert_final/`

### Conclusion

DarijaBERT outperformed the weighted MDMD baseline while
maintaining low GPU memory consumption.

Its generalization performance will be assessed on the
held-out test dataset.

---

## 10. MDMD — Final Evaluation

**Notebook:** `experiments/mdmd/05_final_evaluation.ipynb`

### Evaluation Strategy

All three trained models were evaluated on the same held-out
test dataset containing 1,308 Arabic-script Darija samples.

No further training or hyperparameter tuning was performed
using the test set.

### Test Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 67.13% | 65.17% | 66.72% |
| Weighted Logistic Regression | 66.21% | 65.65% | 66.25% |
| DarijaBERT | 73.62% | 73.16% | 73.66% |

DarijaBERT outperformed the weighted baseline by 7.51 percentage
points in test Macro F1.

### Per-Class F1 Comparison

| Sentiment | Standard Baseline | Weighted Baseline | DarijaBERT |
|---|---:|---:|---:|
| Negative | 65.98% | 68.08% | 74.68% |
| Neutral | 70.13% | 66.21% | 73.95% |
| Positive | 59.39% | 62.65% | 70.85% |

DarijaBERT achieved the highest F1-score across all three classes.

### Generalization Analysis

| Model | Validation Macro F1 | Test Macro F1 | Gap (pp) |
|---|---:|---:|---:|
| Logistic Regression | 64.02% | 65.17% | -1.15 |
| Weighted Logistic Regression | 66.15% | 65.65% | 0.50 |
| DarijaBERT | 72.42% | 73.16% | -0.74 |

Unlike the AfriSenti experiment, all three models demonstrated
consistent validation and test performance within MDMD.

### Error Analysis

- 963 correct predictions out of 1,308 test samples.
- 345 incorrect predictions.
- 221 weighted baseline errors corrected.
- 124 new errors introduced.
- 97 additional correct predictions overall.

Remaining challenges include sarcasm, negation, implicit
sentiment and potentially ambiguous annotations.

### Results Export

Evaluation metrics were saved to:

- `results/mdmd/final_test_metrics.csv`
- `results/mdmd/per_class_test_metrics.csv`

### Conclusion

DarijaBERT was selected as the final sentiment classification
model based on its superior performance and consistent
in-domain generalization.

The model achieves 73.62% test accuracy and 73.16% Macro F1,
despite the linguistic challenges of Moroccan Darija and
limited computational resources.

Further model training is not planned at this stage.
The next phase focuses on ASR integration and independent
end-to-end evaluation.


## Pipeline Integration

The fine-tuned DarijaBERT model was selected for the final NABRA pipeline, achieving **73.62% accuracy** and **73.16% macro F1** on the MDMD test set.

### Setup

Install the inference dependencies from the project root:

```bash
python -m pip install -r sentiment/requirements-inference.txt
```

Download the trained model separately and place it in:

```text
sentiment/models/mdmd/darijabert_final/
├── config.json
├── model.safetensors
├── tokenizer.json
└── tokenizer_config.json
```

Model weights are excluded from Git due to their size.

### Usage

```python
from sentiment.inference import SentimentClassifier

# Initialize the classifier once
classifier = SentimentClassifier()

# Classify the transcription returned by ASR
result = classifier.predict(transcription)

print(result["sentiment"])
print(result["confidence"])
print(result["probabilities"])
```

The inference module automatically handles text normalization, tokenization, device selection and sentiment prediction.

### Input and Output

- **Input:** Moroccan Darija text in Arabic script.
- **Output:** Predicted sentiment, confidence score and class probabilities.
- **Classes:** Negative, Neutral, Positive.
- **Maximum sequence length:** 64 tokens.

### Limitations

The model may struggle with negation, sarcasm and implicit sentiment. Longer transcriptions are truncated, and ASR errors may affect classification performance. End-to-end performance must be evaluated after pipeline integration.

## MDMD — Negation Analysis

### Objective

Investigate DarijaBERT's difficulty interpreting negated expressions and
identify potential limitations in the MDMD training dataset.

### Dataset Analysis

Regular expressions were used to detect common Moroccan Darija negation
patterns in the training dataset.

- 1,205 training samples (11.52%) contained potential negation patterns.
- Several common negated expressions were absent from the training data.
- No unknown tokens were detected among the investigated expressions.

| Expression | Training Occurrences |
|---|---:|
| عجبني | 22 |
| معجبنيش | 0 |
| ماعجبنيش | 0 |
| ما عجبنيش | 0 |
| مزيان | 54 |
| ماشي مزيان | 0 |
| زوين | 87 |
| ماشي زوين | 0 |

### Model Evaluation

A diagnostic set of 21 manually constructed sentences was used to
evaluate sensitivity to negation and spelling variations.

| Category | Correct | Accuracy |
|---|---:|---:|
| Affirmative sentiment | 5/5 | 100% |
| Negated sentiment | 0/13 | 0% |
| Neutral negation | 3/3 | 100% |

Additional evaluation was conducted on 143 validation comments
containing potential negation patterns.

| Metric | Full Validation | Negation Candidates |
|---|---:|---:|
| Accuracy | 72.48% | 65.03% |
| Macro F1 | 72.42% | 58.13% |

### Interpretation

DarijaBERT frequently relied on sentiment-bearing words while failing
to interpret their negation correctly. Spelling variations alone did
not resolve these errors.

The limited coverage of explicit sentiment negation in MDMD suggests
a potential training data limitation. The regex-based analysis also
included false positives, so its results remain indicative.

These findings motivated a third experiment using Darija Reviews,
a dataset more closely aligned with product and service opinions,
combined with ensemble classification and inference preprocessing.

## Experiment 3 — Darija Reviews

### Exploratory Data Analysis

Following the limitations identified in MDMD's negation analysis,
Darija Reviews was investigated as an alternative dataset focused
on Moroccan product and service opinions.

The dataset contains 851 reviews across 11 topics, annotated with
sentiment, topic and writing style.

### Data Quality

- No missing or empty reviews.
- Four inconsistent labels caused by trailing whitespace.
- Five duplicate reviews with no conflicting sentiment labels.
- 573 Arabic-script, 60 mixed-script and 218 Arabizi reviews.

Arabic and mixed-script reviews were retained to preserve natural
code-switching and brand names. After removing exact duplicates,
628 reviews remained.

| Sentiment | Count | Percentage |
|---|---:|---:|
| Positive | 342 | 54.46% |
| Negative | 207 | 32.96% |
| Neutral | 79 | 12.58% |

### Textual Characteristics

- Arabic-labeled reviews averaged 10.48 words before deduplication.
- 11.94% of retained reviews contained elongated letters.
- 16.08% contained common emojis.
- No URLs, hashtags or user mentions were detected.

### Negation Analysis

| Dataset | Negation Candidates | Coverage |
|---|---:|---:|
| MDMD Training | 1,205 | 11.52% |
| Darija Reviews | 147 | 23.41% |

Negative sentiment represented 61.22% of reviews containing
potential negation patterns. However, explicit negated adjective
constructions remained underrepresented.

### Interpretation

Darija Reviews provides greater relative negation coverage and
longer textual context than MDMD. However, its limited size,
class imbalance and topic-dependent sentiment distributions
introduce generalization risks.

These findings motivate stratified evaluation, ensemble
classification and inference preprocessing experiments.

## Darija Reviews — Data Preprocessing

### Data Cleaning

Sentiment labels were standardized by removing trailing whitespace
and normalizing capitalization. Arabic and mixed-script reviews
were retained to preserve natural code-switching.

| Stage | Samples |
|---|---:|
| Original dataset | 851 |
| Arabic and mixed-script reviews | 633 |
| After exact deduplication | 628 |
| After normalization and deduplication | 626 |

### Text Normalization

The preprocessing pipeline applied:

- Unicode normalization (NFKC).
- Arabic diacritics and Tatweel removal.
- Common emoji and standalone laughter removal.
- Character elongation and repeated punctuation reduction.
- Whitespace normalization.

Numbers, Latin vocabulary and negation expressions were preserved.
Normalization modified 225 reviews (35.83%) and introduced two
additional duplicates. No empty texts or conflicting labels remained.

### Label Encoding

| Sentiment | Label ID | Count | Percentage |
|---|---:|---:|---:|
| Negative | 0 | 207 | 33.07% |
| Neutral | 1 | 79 | 12.62% |
| Positive | 2 | 340 | 54.31% |

### Dataset Splitting

Given the limited dataset size, an 80/20 stratified split was
combined with five-fold stratified cross-validation (seed 42).

| Subset | Samples |
|---|---:|
| Development | 500 |
| Test | 126 |
| Training per fold | 400 |
| Validation per fold | 100 |

Fold assignments and unique review identifiers were preserved
to ensure consistent evaluation across models and enable
out-of-fold ensemble optimization.

No exact text overlap was detected between development and test
sets. Both datasets were exported to `data/processed/darija_reviews/`.

## Darija Reviews — Baseline Model

### Methodology

Four Logistic Regression configurations were evaluated using
stratified five-fold cross-validation on 500 development samples.

Word-level TF-IDF (unigrams and bigrams) was combined with
character-level TF-IDF (3–5 character n-grams) to capture spelling
variations and morphological patterns in Moroccan Darija.

Class weighting was investigated to address sentiment imbalance.

### Cross-Validation Results

| Configuration | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Word | 64.20% | 41.59% | 57.62% |
| Word + Balanced | 70.60% | 61.21% | 70.16% |
| Word + Character | 67.80% | 46.34% | 62.04% |
| Word + Character + Balanced | 74.00% | 65.97% | 73.81% |

Results were calculated using pooled out-of-fold predictions.

### Regularization Optimization

Ten regularization values ranging from C=0.01 to C=20 were
evaluated. The original C=1.0 achieved the highest mean validation
Macro F1 (65.92%) and was retained.

### Error Analysis

The selected baseline misclassified 130 of 500 development reviews.

| Sentiment | F1 Score |
|---|---:|
| Negative | 69.44% |
| Neutral | 45.45% |
| Positive | 83.02% |

Neutral sentiment remained the most challenging class. Performance
also varied considerably across review topics.

The model achieved 23.81% accuracy on the 21-sentence negation
diagnostic set, correctly identifying only 2 of 13 negated
sentiment expressions.

### Conclusion

Combining character-level features and class weighting improved
Macro F1 by 24.38 percentage points over the original baseline.
However, overfitting and negation handling remain limitations.

The selected pipeline was trained on all 500 development samples
and saved as `models/darija_reviews/baseline_model.joblib`.

Out-of-fold probabilities were exported for subsequent ensemble
optimization with DarijaBERT. The independent test set remained
untouched.

### DarijaBERT Model

The pretrained `SI2M-Lab/DarijaBERT` model was fine-tuned using stratified 5-fold cross-validation on 500 development reviews.

#### Training Configuration

- Maximum sequence length: 96 tokens (100% coverage).
- Frozen embeddings and first 8 Transformer layers.
- Trainable parameters: 28,944,387 (19.63%).
- Weighted Cross-Entropy loss to address class imbalance.
- Learning rate: 2e-5, effective batch size: 16, epochs: 5.
- Mixed-precision training (FP16).

#### Out-of-Fold Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 74.00% | 65.97% | 73.81% |
| DarijaBERT | 71.80% | 64.12% | 71.65% |

DarijaBERT corrected 43 baseline errors while introducing 54 new errors. The models disagreed on 23.60% of reviews, motivating further investigation of ensemble learning.

#### Negation Diagnostic

| Category | MDMD DarijaBERT | Reviews DarijaBERT |
|---|---:|---:|
| Affirmative | 100.00% | 80.00% |
| Negated sentiment | 0.00% | 46.15% |
| Neutral negation | 100.00% | 0.00% |
| Overall | 38.10% | 47.62% |

The 21-sentence diagnostic showed improved handling of negated positive adjectives. Negated verbs and neutral negation remained challenging.

The final model was trained on all 500 development reviews and saved alongside its tokenizer. Out-of-fold probabilities were preserved for ensemble optimization.

### Ensemble Model

DarijaBERT and Logistic Regression were combined using weighted soft voting. Ensemble weights were optimized using out-of-fold predictions across 21 configurations, with Macro F1 as the selection metric.

#### Out-of-Fold Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | 74.00% | 65.97% | 73.81% |
| DarijaBERT | 71.80% | 64.12% | 71.65% |
| Ensemble (60/40) | 74.40% | 66.66% | 74.13% |
| Ensemble (50/50) | **75.40%** | **67.48%** | **75.10%** |

The selected configuration assigns equal weights to both models, improving Macro F1 by 1.51 percentage points over Logistic Regression and 3.36 percentage points over DarijaBERT.

The ensemble configuration was saved as `ensemble_config.json` for inference and final evaluation.

### Inference Optimization

An experimental inference layer was developed to address spelling variations and sentiment negation in Moroccan Darija.

- Targeted spelling normalization for common Darija variations.
- Rule-based detection of explicitly negated sentiment expressions.
- Context and sentence-length restrictions to limit unintended corrections.

#### Negation Diagnostic Results

| Approach | Correct Predictions | Accuracy |
|---|---:|---:|
| Original Ensemble | 9/21 | 42.86% |
| Spelling Normalization | 11/21 | 52.38% |
| Normalization + Semantic Rules | 18/21 | 85.71% |

The inference layer correctly handled all 13 negated sentiment examples. Neutral negation remained challenging.

Semantic rules triggered on none of the 500 development reviews, leaving their generalization unverified. The configuration was saved as `inference_config.json` with both enhancements disabled by default pending independent evaluation.

### Final Evaluation

All four approaches were evaluated on an independent test set of 126 reviews using the configurations established during development.

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Logistic Regression | **79.37%** | **69.38%** | **78.88%** |
| DarijaBERT | 69.84% | 61.14% | 70.35% |
| Ensemble (50/50) | 73.81% | 63.23% | 73.41% |
| Ensemble + Inference | 74.60% | 63.92% | 74.24% |

Logistic Regression achieved the highest test performance despite the ensemble's superior cross-validation results.

The inference layer corrected one negation-related error, improving ensemble accuracy by 0.79 percentage points. Its limited coverage prevented broader conclusions about its effectiveness.

Neutral sentiment remained the most challenging class. All four approaches shared 23 misclassified reviews, including potentially ambiguous or incorrectly annotated samples.

Final metrics, predictions, classification reports and shared errors were exported to `results/darija_reviews/`.

## Final Model Selection

Following three experimental approaches, MDMD DarijaBERT combined with a rule-based negation inference layer was selected for integration into Nabra.

The selection was motivated by its performance on conversational Darija, neutral sentiment recognition, targeted negation handling and deployment simplicity.

### Functional Comparison

An additional diagnostic evaluation was conducted using 30 manually selected Darija sentences covering affirmative sentiment, neutral statements and negated expressions.

| Model | Correct Predictions | Diagnostic Accuracy |
|---|---:|---:|
| MDMD DarijaBERT | 17/30 | 56.67% |
| MDMD DarijaBERT + Inference | 25/30 | 83.33% |
| Darija Reviews Logistic Regression | 11/30 | 36.67% |
| Darija Reviews Ensemble | 8/30 | 26.67% |
| Darija Reviews Ensemble + Inference | 17/30 | 56.67% |

The selected inference layer combines spelling normalization with targeted semantic negation rules while preserving the original model prediction when no rule applies.

All 11 final functional tests passed.

These diagnostic results are supplementary to the independent dataset evaluations. Remaining limitations include sarcasm, implicit dissatisfaction, mixed sentiment and contextual ambiguity.

## Integration

The sentiment module accepts Arabic-script Moroccan Darija text generated by the ASR component and returns a sentiment classification.

### Installation

From the project root, install the inference dependencies:

```bash
pip install -r sentiment/requirements-inference.txt
```

Ensure Git LFS model weights are available:

```bash
git lfs pull
```

### Usage

```python
from sentiment.inference import SentimentClassifier

# Initialize the classifier once
classifier = SentimentClassifier()

# Predict sentiment from an ASR transcription
result = classifier.predict("معجبنيش المطعم")

print(result)
```

### Output Example

```python
{
    "sentiment": "negative",
    "confidence": None,
    "source": "rule",
    "model_sentiment": "positive",
    "probabilities": {
        "negative": 0.0733,
        "neutral": 0.2974,
        "positive": 0.6293
    }
}
```

### Output Fields

| Field | Description |
|---|---|
| `sentiment` | Final sentiment classification |
| `confidence` | Model confidence or `None` for rule-based decisions |
| `source` | Decision source (`model` or `rule`) |
| `model_sentiment` | Original DarijaBERT prediction |
| `probabilities` | Original model probabilities for all three classes |

### Functional Testing

```bash
python -m sentiment.inference.test_inference
```

The module automatically uses CUDA when available and falls back to CPU otherwise.