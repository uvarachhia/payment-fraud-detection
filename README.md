# Payment Fraud Detection
**ITM 618 – Business Intelligence & Analytics | Toronto Metropolitan University**

A machine learning project analyzing 1,000,000 payment transactions to compare classification models for fraud detection. Built, trained, and evaluated four models — Logistic Regression, Decision Tree, k-Nearest Neighbors, and Support Vector Machine — with a focus on real-world applicability and cost-sensitive analysis.

---

## Project Overview

Payment fraud results in significant financial losses for institutions globally. This project applies supervised machine learning to a large-scale transaction dataset to identify the most effective fraud detection model, comparing performance across accuracy, precision, recall, F1-score, and ROC AUC metrics.

---

## Dataset

- **File:** `dataset_payment_fraud.csv`
- **Size:** 1,000,000 rows x 8 columns
- **Features:** `distance_from_home`, `distance_from_last_transaction`, `ratio_to_median_purchase_price`, `repeat_retailer`, `used_chip`, `used_pin_number`, `online_order`
- **Target:** `fraud` (binary: 0 = legitimate, 1 = fraudulent)
- **Class distribution:** ~8.7% fraudulent transactions

---

## Tools & Libraries

| Category | Tools |
|---|---|
| Data manipulation | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Environment | Google Colab |

---

## Project Pipeline

### 1. Data Exploration
- Loaded and inspected dataset shape, dtypes, and summary statistics
- Confirmed no null values or duplicate rows
- Visualized outliers using boxplots across key features
- Identified class distribution: 8.7% of transactions are fraudulent

### 2. Data Preprocessing
- Validated data completeness using `isnull().sum()` and `duplicated()`
- Engineered a new feature: `TotalDistance = distance_from_home + distance_from_last_transaction`
- Exported cleaned dataset to `preprocessed_dataset.csv` for reproducibility

### 3. Model Building

Four classification models were built and trained:

| Model | Description |
|---|---|
| Logistic Regression | Linear model using sigmoid function to compute fraud probability per feature |
| Decision Tree | Rule-based splits across features; interpretable and audit-friendly |
| k-Nearest Neighbors | Euclidean distance-based classification comparing transaction behaviors |
| Support Vector Machine | Margin-maximizing hyperplane with RBF kernel for complex pattern separation |

All models used an 80/20 train-test split (70/30 for Decision Tree).

### 4. Model Evaluation

Models were evaluated using:
- Accuracy, Precision, Recall, F1-Score, ROC AUC
- Confusion matrix analysis (true/false positives and negatives)
- 10-fold cross-validation to assess robustness across data splits

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|---|---|---|---|---|---|
| Decision Tree | 85% | 0.84 | 0.83 | 0.835 | 0.85 |
| k-Nearest Neighbors | 96% | 0.94 | 0.97 | 0.955 | 0.96 |
| Logistic Regression | 95.8% | 0.96 | 0.95 | 0.96 | 0.95 |
| Support Vector Machine | 97% | 0.99 | 0.98 | 0.985 | 0.98 |

**Best performing model:** SVM (97% accuracy, 0.985 F1-Score)

The SVM model demonstrated the strongest performance across all metrics. However, for real-world deployment, model selection depends on computational constraints and business priorities — SVM's processing demands make it less suitable for real-time analytics compared to Logistic Regression, which offers strong performance with significantly lower computational cost.

---

## Key Takeaways

- No single model is universally optimal — the best choice depends on organizational resources and risk tolerance
- Logistic Regression offers the best balance of performance and computational efficiency for real-time fraud detection
- SVM is best suited for batch processing of complex, high-value transaction subsets
- 10-fold cross-validation confirmed Decision Tree's tendency to overfit on this dataset
- Cost-sensitive evaluation (prioritizing false negatives by financial impact) is more meaningful than accuracy alone for fraud detection

---

## File Structure

```
payment-fraud-detection/
├── Final Group Project.ipynb   # Full project notebook
├── dataset_payment_fraud.csv   # Raw dataset
├── preprocessed_dataset.csv    # Cleaned dataset after preprocessing
└── README.md
```

---

## Contributors

- Umar Varachhia (501129114)
- Xavier Rattray (501271574)
- Arwa Khowaja (501035268)
- Rahaf Alafghani (501189145)
