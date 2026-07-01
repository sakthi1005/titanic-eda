# Titanic EDA & Survival Predictor

## Project Overview

This project performs Exploratory Data Analysis (EDA) on the Titanic dataset using Pandas, NumPy, Matplotlib, and Seaborn. It analyzes survival patterns, handles missing values, performs feature engineering, visualizes important insights, and builds a simple rule-based survival predictor.

---

## Project Structure

```text
titanic-eda/
│
├── eda.py
├── predict.py
├── README.md
│
├── data/
│   └── Titanic-Dataset.csv
│
└── plots/
    ├── survival_by_gender.png
    ├── survival_by_class.png
    ├── age_distribution.png
    └── fare_vs_age.png
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn

---

## Exploratory Data Analysis

The following analyses were performed:

* Loaded the Titanic dataset
* Displayed the first five rows
* Examined dataset information
* Generated descriptive statistics
* Identified missing values
* Cleaned missing data
* Created a new `AgeGroup` feature
* Computed the correlation matrix using NumPy
* Visualized important survival patterns

---

## Data Cleaning

* Filled missing **Age** values using the median age within each passenger class.
* Filled missing **Embarked** values using the most frequent embarkation port.
* Removed the **Cabin** column because more than 75% of its values were missing.

---

## Feature Engineering

Created a new feature called **AgeGroup** with three categories:

* Child
* Adult
* Senior

---

## Visualizations

The project generates the following visualizations:

1. Survival Rate by Gender
2. Survival Rate by Passenger Class
3. Age Distribution of Survivors vs Non-Survivors
4. Fare vs Age Scatter Plot

All visualizations are automatically saved inside the `plots/` directory.

---

## Rule-Based Survival Predictor

Prediction Rules:

* If the passenger is female → Predict Survived
* If the passenger is male, travelling in First Class, and younger than 15 years → Predict Survived
* Otherwise → Predict Did Not Survive

---

## Model Evaluation

The following evaluation metrics are calculated manually:

* True Positive (TP)
* True Negative (TN)
* False Positive (FP)
* False Negative (FN)
* Accuracy
* Precision
* Recall

---

## How to Run

### Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn
```

### Run Exploratory Data Analysis

```bash
python eda.py
```

### Run the Rule-Based Predictor

```bash
python predict.py
```

---

## Key Findings

* Female passengers had a significantly higher survival rate than male passengers.
* First-class passengers survived more frequently than third-class passengers.
* Children generally had a higher survival rate.
* Passengers who paid higher fares tended to have better survival chances.

---

## Future Improvements

* Implement Logistic Regression
* Train Decision Tree and Random Forest models
* Compare multiple machine learning algorithms
* Apply feature scaling and encoding
* Evaluate using F1-Score and ROC-AUC
* Deploy the model using Flask or Streamlit
