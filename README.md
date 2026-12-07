# CMPE 188 Project – Group 13

## Project Overview

This project uses the **Pima Indians Diabetes** dataset to build and evaluate machine learning models for diabetes prediction.

The goal is to predict whether a patient tests positive or negative for diabetes using eight health measurements. Since this is treated as a screening problem, we focus on **recall** to reduce the number of missed diabetes cases.

## Dataset

**Training file:** `pima_diabetes_train.csv`

The dataset contains:

- **652 patients**
- **8 input features**
- **1 target variable**
- About **65% negative** and **35% positive** cases

### Features

- `pregnancies`
- `glucose`
- `blood_pressure`
- `skin_thickness`
- `insulin`
- `bmi`
- `diabetes_pedigree`
- `age`

### Target

`outcome`

Possible values:

- `tested_negative`
- `tested_positive`

## Data Preparation

Several medical features used `0` to represent missing measurements.

Our preprocessing pipeline:

1. Converts invalid zeros to `NaN`
2. Uses median imputation
3. Adds missing-value indicators
4. Scales numeric features
5. Performs preprocessing inside each cross-validation fold to avoid data leakage

## Models

We compared:

- Logistic Regression
- Random Forest
- Gradient Boosting

Models were evaluated using **5-fold stratified cross-validation** with metrics including accuracy, precision, recall, F1, and ROC-AUC.

### Initial Recall

| Model | Recall |
|---|---:|
| Logistic Regression | 0.710 |
| Random Forest | 0.583 |
| Gradient Boosting | 0.618 |

Logistic Regression had the best initial recall.

## Model Tuning

We used `GridSearchCV` to tune the models.

| Model | Best Tuned Recall |
|---|---:|
| Logistic Regression | 0.719 |
| Random Forest | **0.763** |
| Gradient Boosting | 0.649 |

After tuning, **Random Forest achieved the highest recall**.

## Fairness Analysis

Because the dataset does not include gender or race, age was used for the fairness analysis.

We compared patients:

- Under 30
- Age 30 and older

Different prediction thresholds were tested to reduce differences in recall and false-positive rates between the groups.

## Final Evaluation

The tuned Random Forest achieved approximately:

- **Accuracy:** 0.773
- **Precision:** 0.656
- **Recall:** 0.750
- **F1:** 0.698

At a threshold of **0.45**, it reached a recall of about **0.816**.

## Repository Structure

```text
CMPE188_Project_Group13/
│
├── README.md
├── pima_diabetes_train.csv
├── EDA_Data.ipynb
└── EDA_Prediction.ipynb
```

### `EDA_Data.ipynb`

Contains data-quality analysis, missing-value analysis, outlier analysis, and feature distributions.

### `EDA_Prediction.ipynb`

Contains preprocessing, model comparison, cross-validation, fairness analysis, model tuning, threshold tuning, and final evaluation.

## Team Members

- **Mita Yang** – Data Engineer
- **Tanay Allaparti** – ML Engineer
