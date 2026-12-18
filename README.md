# Loan Eligibility Prediction Demo

**More Clarity at :** https://siddhubn.github.io/Loan-Eligibility-Prediction-Model/

A Flask demo showing how a scikit-learn classifier can sit behind a form. It accepts example income, loan amount and term, credit history, and property-area inputs and displays an illustrative approval or rejection.

## Run locally

From the repository root, in a Python virtual environment:

```sh
python -m pip install Flask numpy pandas scikit-learn
python loan_model.py
python app.py
```

Open [the form](http://127.0.0.1:5000/). The training script fits a random forest on `loan_data.csv` and writes `loan_model.pkl`. Rebuild it locally instead of relying on the checked-in pickle. The script makes a train/test split but does not report model evaluation metrics.

Use fictional inputs. This prototype is not suitable for actual lending decisions.
