# Explainable SMS Spam Detection: TF-IDF vs Sentence Embeddings

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PandhereAadu19/explainable-sms-spam-detection/blob/main/explainable_sms_spam_detection.ipynb)

A small experiment comparing three text classifiers on the SMS Spam Collection, with a focus on **fair evaluation** and **explaining model behaviour**, including its mistakes.

**Research question:** Does a pretrained sentence-embedding model perform better than a simple TF-IDF baseline for spam detection, and can we trust and explain what each model has learned?

## Summary of findings

- The embedding model (Model C) had the best recall, F1 and PR-AUC. It caught 129 of 149 spam messages, compared with 116 for the TF-IDF models.
- The trade-off is that Model C wrongly flagged 6 real messages, while the TF-IDF models flagged none.
- Accuracy hid the real difference. All models scored 97-98%, while a model that always predicts "ham" already scores 86.6%. The gap was in recall (0.78 vs 0.87).
- The differences are small. This is a single train/test split with 149 spam messages in the test set, so the results show a trend and are not statistically proven.

## Dataset

**SMS Spam Collection** (UCI Machine Learning Repository): 5,572 English SMS messages, labelled spam or ham.

| Class | Count | Share |
|---|---|---|
| ham | 4,825 | 86.6% |
| spam | 747 | 13.4% |

I chose it because it is a well-known benchmark, small enough to run on a CPU in minutes, readable enough that explanations make sense to a human, and imbalanced, which makes it a good case for showing why accuracy alone is misleading.

## Models

| Model | Text representation | Classifier |
|---|---|---|
| A | TF-IDF (unigrams + bigrams) | Logistic Regression |
| B | TF-IDF (unigrams + bigrams) | Multinomial Naive Bayes |
| C | Sentence embeddings (`all-MiniLM-L6-v2`, frozen) | Logistic Regression |

Models A and C use the same classifier, so the A vs C comparison mainly isolates the effect of the text representation.

## Method

1. Explore the data and check the class imbalance
2. Stratified 80/20 split (4,457 train / 1,115 test), random seed 42
3. Train all three models on the same training data
4. Evaluate on the same unseen test set
5. Analyse errors (false positives and false negatives)
6. Explain predictions with Logistic Regression coefficients (global) and LIME (local), and sanity-check LIME

## Results

Test set: 1,115 messages (966 ham, 149 spam). Precision, recall and F1 are for the spam class at the default 0.5 threshold.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| A: TF-IDF + LogReg | 0.9704 | 1.0000 | 0.7785 | 0.8755 | 0.9857 | 0.9649 |
| B: TF-IDF + NaiveBayes | 0.9704 | 1.0000 | 0.7785 | 0.8755 | 0.9876 | 0.9653 |
| C: MiniLM + LogReg | 0.9767 | 0.9556 | 0.8658 | 0.9085 | 0.9901 | 0.9707 |

| Model | Ham correct | False positives | Spam missed | Spam caught |
|---|---|---|---|---|
| A | 966 | 0 | 33 | 116 |
| B | 966 | 0 | 33 | 116 |
| C | 960 | 6 | 20 | 129 |

![Confusion matrices](images/confusion_matrices.png)

![Metric comparison](images/metrics_comparison.png)

*The y-axis starts at 0.70 to make differences visible, which exaggerates small gaps.*

![Precision-recall curves](images/pr_curves.png)

The precision-recall curves are very close. The TF-IDF models keep precision near 1.0 up to a recall of about 0.8, so a lower decision threshold could raise their recall. I did not tune the threshold.

## Explainability

### Global: top words in Model A

![Top words](images/top_words.png)

Spam is driven by words such as *txt, claim, prize, free, reply, www, 150p*. Ham is driven by everyday words such as *ok, come, home, later*. Some top features are data artefacts. For example, "lt" and "gt" probably come from HTML-encoded text, and words like "uk", "150p", "lor" and "da" suggest the model may partly learn regional style. I did not test this.

### Local: LIME on individual messages

| Correct spam (A) | Missed spam (A) | Same message (C) |
|---|---|---|
| ![](images/lime_A_correct_spam.png) | ![](images/lime_A_missed_spam.png) | ![](images/lime_C_same_message.png) |

- Model A missed a spam message written like a personal chat ("FreeMsg Hey there darling...") because casual words ("ok", "Hey", "like") outweighed weak spam cues.
- Model C recognised the same message as spam, relying more on "FreeMsg", "send", "word" and "fun".
- **LIME sanity checks:** LIME's word weights agreed with the model's global coefficients for most words, but one word ("000") disagreed. Rerunning LIME with two different seeds gave the same four strongest words. So LIME is a useful approximation, not ground truth.

## Error analysis (short)

- TF-IDF models miss spam that is short, misspelled or obfuscated, or that sounds like a normal personal message.
- The embedding model recovers some of these, but it flags a few real messages that look formal or like an unknown sender.
- A and C disagree on 41 test messages, so they make partly different mistakes.
- A few messages labelled spam look like ordinary text, so some labels may be noisy.

## Limitations

- Single train/test split and a small test set. No cross-validation or significance tests.
- No hyperparameter or threshold tuning.
- One small, English-only dataset from around 2005, with UK and Singapore-style messages. Results may not transfer to modern spam.
- Frozen embeddings (no fine-tuning), so Model C is not the strongest possible model.
- LIME is random and approximate, and I explained only four messages.
- Text only: no sender, time or URL features.

## Future work

Cross-validation with confidence intervals, threshold tuning from the precision-recall curve, text cleaning (HTML entities, apostrophes), testing on a second dataset, fine-tuning a small transformer such as DistilBERT, an ensemble of A and C, comparing SHAP with LIME, and class weighting or resampling.

## How to run

Click the **Open in Colab** badge above and choose **Runtime → Run all**. A GPU is not needed. The notebook runs on CPU in a few minutes, and the embedding step takes about 1.5 minutes.

Libraries: pandas, NumPy, scikit-learn, sentence-transformers, LIME, matplotlib, seaborn.

## Repository contents

| File | Description |
|---|---|
| `explainable_sms_spam_detection.ipynb` | Full notebook with code, outputs and explanations |
| `results.csv` | Evaluation metrics for the three models |
| `images/` | Graphs used in this README |
