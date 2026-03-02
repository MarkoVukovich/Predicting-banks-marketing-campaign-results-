# Predicting Bank Marketing Campaign Results

## Overview

This notebook builds a **binary classification pipeline** to predict whether a bank client will open a deposit account following a marketing campaign. It covers the full ML workflow: data cleaning, exploratory data analysis, feature engineering, and comparison of multiple classification models.

**Best result: F1-score = 0.82** (GradientBoostingClassifier / RandomForestClassifier)

---

## Dataset

- **File:** [`data/bank_fin.csv` (semicolon-delimited CSV](https://drive.google.com/drive/folders/1I7qpC0qPxUe16iYrekjHUrLl6BdeVMs1?usp=sharing))
- **Target variable:** `deposit` — whether the client opened a deposit account (`yes` / `no`)

### Key Columns

| Column | Description |
|---|---|
| `age` | Client age |
| `job` | Job category |
| `marital` | Marital status |
| `education` | Education level |
| `default` | Has credit in default? |
| `balance` | Account balance (string with `$` and `,` formatting) |
| `housing` | Has housing loan? |
| `loan` | Has personal loan? |
| `contact` | Contact communication type |
| `month` | Month of last contact |
| `duration` | Duration of last call (seconds) |
| `campaign` | Number of contacts during this campaign |
| `pdays` | Days since last contact from previous campaign |
| `previous` | Number of contacts before this campaign |
| `poutcome` | Outcome of the previous marketing campaign |
| `deposit` | **Target** — did client subscribe to a deposit? |

---

## Notebook Structure

### Part 1: Data Cleaning & Outlier Handling
- Loading and inspecting the dataset.
- Detecting hidden missing values: `job` and `education` use `"unknown"` instead of NaN — replaced with mode values.
- Cleaning the `balance` column: removing `$`, spaces, and commas, then casting to float.
- Filling missing `balance` values with the median.
- Outlier detection on `balance` using a custom **IQR method** with configurable left/right multipliers.

### Part 2: Exploratory Data Analysis
- **Deposit rate** — pie chart showing the class split (yes vs. no).
- **Distribution plots** — boxplots for `age` and `duration`; histograms for `month` and `job`.
- **Campaign timing** — most contacts were made in summer; the previous campaign outcome has a strong effect on acceptance.
- **Age categorization** — clients grouped into `<30`, `30–40`, `40–50`, `50–60`, `60+`; acceptance rates analyzed per group.
- **Cross-category analysis** — pivot tables and heatmaps comparing `education × marital` for accepted vs. rejected clients.

**Key EDA findings:**
- Clients under 30 and over 60 (students and retirees) have the best acceptance rates.
- A successful previous campaign outcome is a strong positive predictor.
- Most potential clients are married with secondary education.
- The bank should avoid re-targeting clients who already opened a deposit.

### Part 3: Feature Engineering
- **LabelEncoder** applied to `education` and `age_cat`.
- Binary columns (`deposit`, `default`, `housing`, `loan`) mapped to 0/1.
- **One-hot encoding** (`pd.get_dummies`) for `job`, `marital`, `poutcome`, `contact`, `month`.
- **Multicollinearity analysis** — correlation matrix and heatmap; correlation of all features with the target.
- **Train/test split:** 67% / 33%, stratified on `deposit` (`random_state=42`).
- **Feature selection:** `SelectKBest` with ANOVA F-test, selecting the top 15 features:
  `balance`, `housing`, `duration`, `campaign`, `pdays`, `previous`, `age_cat`, `poutcome_success`, `poutcome_unknown`, `contact_cellular`, `contact_unknown`, `month_mar`, `month_may`, `month_oct`, `month_sep`
- **Scaling:** `MinMaxScaler` applied to selected features.

### Part 4: Logistic Regression & Decision Tree
| Model | Notes |
|---|---|
| `LogisticRegression` | `solver='sag'`, `max_iter=1000` |
| `DecisionTreeClassifier` | `criterion='entropy'`, `max_depth=7` |
| `DecisionTreeClassifier` + `GridSearchCV` | Grid over `max_depth` ∈ {3,5,7} and `min_samples_split` ∈ {2,5,7,10} |

### Part 5: Ensemble Methods & Hyperparameter Tuning
| Model | Configuration |
|---|---|
| `RandomForestClassifier` | 100 estimators, `max_depth=10`, `min_samples_leaf=5` |
| `GradientBoostingClassifier` | 300 estimators, `learning_rate=0.05`, `max_depth=5` |
| `StackingClassifier` | Base: Decision Tree + Logistic Regression + Gradient Boosting; meta: Logistic Regression |
| `RandomForestClassifier` + **Optuna** | 20 trials, tuning `n_estimators`, `max_depth`, `min_samples_leaf` |

**Conclusion:** The best F1-score of **0.82** was achieved by both `GradientBoostingClassifier` and `RandomForestClassifier`. `GridSearchCV` and Optuna hyperparameter search did not yield meaningful improvement over the manually configured baselines.

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
optuna
```

Install with:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn optuna
```

---

## How to Run

1. Place the dataset at `data/bank_fin.csv`.
2. Open the notebook:
   ```bash
   jupyter notebook class_dwposit.ipynb
   ```
3. Run all cells top to bottom (`Kernel → Restart & Run All`).

---

## Environment

- **Python:** 3.x
- **Jupyter Notebook / JupyterLab**
