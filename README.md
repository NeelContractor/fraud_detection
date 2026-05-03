# 🔐 Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using Random Forest with SMOTE oversampling to handle extreme class imbalance (0.17% fraud rate), deployed as an interactive Streamlit web app.

---

## 📊 Results

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|-----------|--------|----|---------|--------|
| Logistic Regression | 0.4803 | 0.8133 | 0.6040 | 0.9814 | 0.7248 |
| **Random Forest** | **0.9649** | 0.7333 | **0.8333** | 0.9783 | **0.8148** |
| Gradient Boosting | 0.5938 | 0.7600 | 0.6667 | 0.9853 | 0.7712 |

**Best model: Random Forest** — only 2 false alarms out of 56,887 legitimate transactions

---

## 🛠️ Tech Stack

- **Python** — pandas, numpy, matplotlib, seaborn
- **Scikit-learn** — Random Forest, Logistic Regression, Gradient Boosting
- **imbalanced-learn** — SMOTE oversampling
- **Streamlit** — Interactive web app with transaction risk analysis

---

## 📁 Project Structure

```
fraud_detection/
├── creditcard.csv          # Raw transaction dataset (144MB)
├── main.ipynb              # EDA + modeling walkthrough
├── app.py                  # Streamlit web app
├── fraud_model.pkl         # Trained Random Forest model
├── amount_scaler.pkl       # StandardScaler for Amount feature
├── time_scaler.pkl         # StandardScaler for Time feature
├── fraud_columns.json      # Feature column names
├── fraud_metrics.json      # Model comparison metrics
├── v_stats.json            # V feature statistics for profiles
├── requirements.txt        # Dependencies
└── README.md
```

---

## 🚀 Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/NeelContractor/fraud_detection.git
cd fraud_detection
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download the dataset**

Get `creditcard.csv` from [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project folder.

**4. Run the notebook**

Open `main.ipynb` in Jupyter and run all cells to train the models and generate the required `.pkl` and `.json` files.

**5. Launch the web app**
```bash
streamlit run app.py
```

---

## 🔍 Approach

1. **EDA** — Class distribution analysis, amount and time patterns, PCA feature separation between fraud and legitimate
2. **Preprocessing** — StandardScaler on Amount and Time (V1-V28 already PCA-scaled), time-based train/test split to prevent data leakage
3. **SMOTE** — Applied to training data only. Created 22,325 synthetic fraud examples, reducing ratio from 545:1 to 10:1
4. **Modeling** — Compared Logistic Regression, Random Forest, Gradient Boosting
5. **Evaluation** — PR-AUC as primary metric (ROC-AUC is misleading on extreme imbalance)
6. **Deployment** — Streamlit app with Normal, Fraud, and Borderline transaction profiles

---

## 💡 Key Findings

- 🚨 **0.17% fraud rate** — naive model predicting "not fraud" always scores 99.83% accuracy but catches zero fraud
- 🌙 **Fraud spikes at hours 0-2** — late night transactions are significantly riskier
- 💰 **Fraud median amount: €9.25** vs legitimate €22 — fraudsters test with tiny amounts first
- 🤖 **SMOTE created 22,325 synthetic fraud examples** — from 417 real cases to 22,742 training examples
- ⚖️ **Precision vs Recall tradeoff**: Random Forest (precision=0.96) almost never blocks real transactions. Logistic Regression (recall=0.81) catches more fraud but generates 66 false alarms
- 📊 **PR-AUC of 0.815** = 815x better than random guessing (baseline = 0.001)
- 🔑 **V17, V14, V12** are the strongest fraud signals — dramatically different distributions between fraud and legitimate transactions

---

## ⚠️ Important Notes

- V1-V28 features are PCA-transformed and anonymized by the bank for privacy
- SMOTE was applied **only to training data** — test set reflects real-world 0.17% fraud distribution

---

## 📌 Dataset

[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
284,807 real European credit card transactions over 48 hours. 492 fraud cases (0.17%).