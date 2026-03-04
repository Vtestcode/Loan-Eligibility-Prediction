# Loan Eligibility Prediction

A machine learning project to predict whether a loan application is approved (`Y`) or rejected (`N`) based on applicant profile and financial attributes.

## Project Structure
- `loan.ipynb` - Main notebook with data preparation, model training, and evaluation.
- `loan_data.csv` - Source dataset used in the notebook.

## Dataset Overview
The dataset contains 614 records and 13 columns, including:
- Applicant and co-applicant income
- Loan amount and loan term
- Credit history
- Demographic and profile fields (gender, married status, dependents, education, self-employed)
- Property area
- Target label: `Loan_Status`

## Problem Statement
Given applicant information, build a binary classification model to predict `Loan_Status`.

## ML Workflow
1. Load dataset and inspect schema
2. Split features and target
3. Handle missing values
4. Encode categorical columns
5. Train/validation split
6. Train model (SVC used in notebook)
7. Evaluate model using:
   - Classification report
   - Confusion matrix
   - ROC-AUC

## Important Implementation Notes
### 1) Handle missing values before training and prediction
`SVC` cannot handle `NaN` directly. You must impute both training and validation features using the same fitted imputer.

### 2) Use a pipeline to avoid preprocessing mismatches
A pipeline ensures identical preprocessing is applied in both `fit` and `predict` calls.

### 3) Use probability or decision scores for ROC-AUC
For ROC-AUC, prefer `predict_proba(... )[:, 1]` (or `decision_function`) instead of hard labels from `predict`.

## Recommended Baseline (Notebook Snippet)
```python
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# If target is 'Y'/'N', convert to binary
y_train = (Y == 'Y').astype(int) if getattr(Y, "dtype", None) == 'O' else Y
y_val_bin = (Y_val == 'Y').astype(int) if getattr(Y_val, "dtype", None) == 'O' else Y_val

model = make_pipeline(
    SimpleImputer(strategy='median'),
    SVC(kernel='rbf', probability=True, random_state=42)
)

model.fit(X, y_train)

y_pred = model.predict(X_val)
print(classification_report(Y_val, y_pred))
print(confusion_matrix(Y_val, y_pred))

train_auc = roc_auc_score(y_train, model.predict_proba(X)[:, 1])
val_auc = roc_auc_score(y_val_bin, model.predict_proba(X_val)[:, 1])
print("Train ROC-AUC:", train_auc)
print("Validation ROC-AUC:", val_auc)
```

## Common Errors and Fixes
- `ValueError: Input X contains NaN`
  - Cause: model receives raw data with missing values.
  - Fix: impute features (or use a pipeline with `SimpleImputer`).

- `NameError: name 'confusion_matrix' is not defined`
  - Cause: missing import.
  - Fix: `from sklearn.metrics import confusion_matrix`

## Requirements
Install dependencies:

```bash
pip install pandas numpy scikit-learn jupyter
```

## How to Run
1. Open Jupyter Notebook in project folder.
2. Open `loan.ipynb`.
3. Run cells in order from top to bottom.
4. Verify final metrics on the validation set.

## Suggested Next Improvements
- Add `ColumnTransformer` with separate numeric/categorical preprocessing.
- Compare SVC with Logistic Regression, Random Forest, and XGBoost.
- Add cross-validation and hyperparameter tuning.
- Track experiments and best validation ROC-AUC.
