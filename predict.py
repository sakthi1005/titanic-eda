import pandas as pd

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("data/Titanic-Dataset.csv")

# =====================================================
# Data Cleaning
# =====================================================

# Fill missing Age with median of each passenger class
df["Age"] = df.groupby("Pclass")["Age"].transform(
    lambda x: x.fillna(x.median())
)

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Drop Cabin column
df.drop(columns=["Cabin"], inplace=True)

# =====================================================
# Rule-Based Prediction
# =====================================================

predictions = []

for _, row in df.iterrows():

    # Rule 1: All females survive
    if row["Sex"] == "female":
        predictions.append(1)

    # Rule 2: Male + First Class + Age < 15
    elif (
        row["Sex"] == "male"
        and row["Pclass"] == 1
        and row["Age"] < 15
    ):
        predictions.append(1)

    # Rule 3: Everyone else
    else:
        predictions.append(0)

# Add prediction column
df["Predicted"] = predictions

# =====================================================
# Display Sample Predictions
# =====================================================

print("=" * 60)
print("FIRST 10 PREDICTIONS")
print("=" * 60)

print(df[[
    "PassengerId",
    "Sex",
    "Age",
    "Pclass",
    "Survived",
    "Predicted"
]].head(10))

# =====================================================
# Confusion Matrix
# =====================================================

TP = (
    (df["Survived"] == 1) &
    (df["Predicted"] == 1)
).sum()

TN = (
    (df["Survived"] == 0) &
    (df["Predicted"] == 0)
).sum()

FP = (
    (df["Survived"] == 0) &
    (df["Predicted"] == 1)
).sum()

FN = (
    (df["Survived"] == 1) &
    (df["Predicted"] == 0)
).sum()

# =====================================================
# Evaluation Metrics
# =====================================================

accuracy = (TP + TN) / len(df)

precision = TP / (TP + FP) if (TP + FP) != 0 else 0

recall = TP / (TP + FN) if (TP + FN) != 0 else 0

# =====================================================
# Display Results
# =====================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print(f"True Positive  (TP): {TP}")
print(f"True Negative  (TN): {TN}")
print(f"False Positive (FP): {FP}")
print(f"False Negative (FN): {FN}")

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Accuracy : {accuracy:.2%}")
print(f"Precision: {precision:.2%}")
print(f"Recall   : {recall:.2%}")

print("\nPrediction completed successfully!")