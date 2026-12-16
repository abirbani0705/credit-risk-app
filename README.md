\# Credit Risk Scoring (German Credit)



Academic ML project following the CRISP-DM methodology: predict whether a loan applicant will repay (good) or not (bad).



\*\*Live demo:\*\* https://colab.research.google.com/drive/12frITv\_xBX6AFTYpgMbzBJHtppgUzSCJ#scrollTo=N3xFpCKC6TTr



\## What it does

\- Data understanding and preparation on the German Credit dataset (1,000 customers, 70% good / 30% bad).

\- Leakage-free preprocessing pipeline (log transform, scaling, one-hot encoding) and stratified train/test split.

\- Comparison of Logistic Regression, Random Forest and SVM with 5-fold cross-validation and hyperparameter tuning.

\- Model selected on a business-cost metric (a missed bad borrower costs 5x a refused good one, assumed).

\- Streamlit app to score a customer profile.



\## Results (held-out test set, 200 customers, SVM)

| Metric | Value |

|---|---|

| ROC-AUC | 0.785 |

| Recall (bad borrowers) | 0.783 (47 of 60 detected) |

| Precision (bad borrowers) | 0.528 |

| F1 (bad borrowers) | 0.631 |

| Accuracy | 0.725 (baseline "always good": 0.70) |



\## Limitations

Small dataset; the test set contains only 60 bad borrowers, so metrics are imprecise; the 5:1 cost ratio is an assumption; about 45% of applications are refused; the model uses the Sex variable, which raises a fairness question. This is not a real credit decision tool.



\## Run locally

&#x20;   python -m venv venv

&#x20;   .\\venv\\Scripts\\Activate.ps1

&#x20;   python -m pip install -r requirements.txt

&#x20;   python -m streamlit run app.py



\## Files

\- `credit\_risk\_notebook.ipynb`: full analysis (business understanding to modeling)

\- `app.py`: Streamlit app

\- `meilleur\_modele.joblib`: trained SVM pipeline

