# CreditWise AI – Creditworthiness Prediction

A beginner-friendly credit risk screening app built with Python, pandas, scikit-learn, Random Forest, Joblib, and Streamlit. It uses the supplied `train.csv` dataset to estimate the chance of serious loan delinquency within two years.

## Dataset

The project reads `train.csv` from this folder. The target column is `SeriousDlqin2yrs`:

- `0`: no serious delinquency within two years
- `1`: serious delinquency within two years

`Id` is a row identifier and is excluded from model features. All other numeric columns are used as predictors. Duplicate rows are removed, rows without a target are excluded, and missing predictor values are filled with training-set medians by the saved model pipeline.

The training data includes these predictors:

| Column | Meaning |
| --- | --- |
| `RevolvingUtilizationOfUnsecuredLines` | Utilization of unsecured revolving credit |
| `age` | Age in years |
| `NumberOfTime30-59DaysPastDueNotWorse` | Times 30–59 days past due |
| `DebtRatio` | Dataset debt ratio measure |
| `MonthlyIncome` | Reported monthly income |
| `NumberOfOpenCreditLinesAndLoans` | Number of open credit lines and loans |
| `NumberOfTimes90DaysLate` | Times 90 or more days late |
| `NumberRealEstateLoansOrLines` | Number of real estate loans or lines |
| `NumberOfTime60-89DaysPastDueNotWorse` | Times 60–89 days past due |
| `NumberOfDependents` | Number of dependents |

## Project files

- `app.py` – Streamlit user interface and prediction output
- `train_model.py` – Loads the CSV, splits data 80:20, trains/evaluates Random Forest, and saves the fitted model
- `feature_engineering.py` – Shared feature selection and financial indicator calculations
- `train.csv` – Supplied training data
- `credit_model.pkl` – Trained model pipeline saved with Joblib
- `requirements.txt` – Python package versions used by this project

## Setup (Windows PowerShell)

Open PowerShell in this project folder, then create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install project dependencies:

```powershell
python -m pip install -r requirements.txt
```

If PowerShell reports that script execution is disabled, activate the environment from Command Prompt instead:

```bat
venv\Scripts\activate.bat
```

## Train the model

Train and evaluate using the supplied CSV:

```powershell
python train_model.py
```

Training prints accuracy, precision, recall, F1-score, and the confusion matrix, then writes `credit_model.pkl`. The dashboard does not retrain the model when it opens. Retrain after changing `train.csv` or the training code.

## Run the dashboard

```powershell
python -m streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open it in a browser, enter the applicant details, and select **Estimate risk**. The app displays the estimated probability, a Low/Medium/High category, and derived financial indicators.

## Evaluation and limitations

The script reports metrics on a stratified 20% holdout split. Results depend on the dataset and may differ if the data or code changes. The target is historical serious delinquency within two years, so the output is a screening estimate rather than a guaranteed outcome or lending decision. Review precision and recall alongside accuracy, especially because the target classes are imbalanced.

The saved scikit-learn model should be loaded using the package versions in `requirements.txt`. If dependencies change, reinstall them and retrain the model in the same environment:

```powershell
python -m pip install -r requirements.txt
python train_model.py
```
