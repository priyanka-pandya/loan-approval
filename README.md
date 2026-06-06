# loan-approval


# 🏦 Loan Approval Prediction System

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=flat&logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=flat&logo=streamlit)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)

An end-to-end machine learning web application that predicts loan approval status in real time. The app takes applicant financial and demographic data as input and returns an approval probability score with a full risk factor breakdown.

---

## 📸 App Preview

> Interactive Streamlit UI — enter applicant details and get instant prediction with confidence scores.

*(Add a screenshot here: drag your app screenshot into the GitHub README editor)*

---

## 🎯 Problem Statement

Banks and financial institutions receive thousands of loan applications. Manually reviewing each one is slow and inconsistent. This system automates the decision using machine learning — providing not just a yes/no answer but a probability score and risk factor summary to support human decision-making.

---

## ✨ Features

- ✅ Real-time loan approval prediction with confidence scores
- 📊 Approval & rejection probability breakdown (e.g. 39.7% approve / 60.3% reject)
- ⚠️ Risk factor summary — highlights positive and negative factors per applicant
- 📋 Full input summary table for audit trail
- 🧠 Trained on real-world financial features: credit score, income, loan-to-income ratio, employment history

---

## 🗂️ Project Structure

```
loan-approval/
├── app.py                  # Streamlit web application
├── train.py                # Model training pipeline
├── predict.py              # Prediction logic
├── preprocess.py           # Data preprocessing & feature engineering
├── eda.py                  # Exploratory data analysis
├── loan_model.pkl          # Trained model (serialized)
├── Loan Approval Prediction.csv   # Dataset
├── requirements.txt        # Dependencies
└── *.png                   # EDA and model evaluation charts
```

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Model | Random Forest / Gradient Boosting |
| Key Features | Credit Score, Loan-to-Income Ratio, Employment History |
| Output | Approval Probability (0–100%) + Risk Factors |

> Model comparison, ROC curve, confusion matrix, and feature importance charts are included in the repo.

---

## 🔍 EDA Highlights

The following analyses are included (`eda.py` + chart PNGs):
- Target distribution (approved vs rejected)
- Numerical feature distributions
- Box plots for outlier detection
- Correlation heatmap
- Credit score analysis
- Loan amount vs income scatter

---

## 🚀 How to Run Locally

```bash
# 1. Clone the repo
git clone https://github.com/priyanka-pandya/loan-approval.git
cd loan-approval

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

App will open at `http://localhost:8501`

---

## 📦 Tech Stack

| Layer | Tool |
|-------|------|
| Language | Python 3.12 |
| ML | Scikit-Learn |
| App | Streamlit |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |

---

## 👩‍💻 Author

**Priyanka Pandya**
M.Sc. Data Science, Marwadi University
[LinkedIn](https://linkedin.com/in/priyanka--pandya)

---

*First-author researcher with a paper under review at Springer LNCS on CNN-Transformer hybrid models for industrial fault diagnosis.*
    
