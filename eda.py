import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================================
# Load Dataset
# =====================================================

df = pd.read_csv("data/Titanic-Dataset.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)
df.info()

print("\n" + "=" * 60)
print("STATISTICAL SUMMARY")
print("=" * 60)
print(df.describe())

print("\n" + "=" * 60)
print("MISSING VALUES BEFORE CLEANING")
print("=" * 60)
print(df.isnull().sum())

# =====================================================
# Data Cleaning
# =====================================================

# Fill missing Age using median of each Passenger Class
df["Age"] = df.groupby("Pclass")["Age"].transform(
    lambda x: x.fillna(x.median())
)

# Fill missing Embarked with mode
df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# Drop Cabin because too many missing values
df.drop(columns=["Cabin"], inplace=True)

print("\n" + "=" * 60)
print("MISSING VALUES AFTER CLEANING")
print("=" * 60)
print(df.isnull().sum())

# =====================================================
# Feature Engineering
# =====================================================

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 15, 60, 100],
    labels=["Child", "Adult", "Senior"]
)

print("\nAge Groups")
print(df["AgeGroup"].value_counts())

# =====================================================
# Create plots folder
# =====================================================

os.makedirs("plots", exist_ok=True)

# =====================================================
# Visualization 1
# Survival Rate by Sex
# =====================================================

plt.figure(figsize=(6, 4))

sns.barplot(
    data=df,
    x="Sex",
    y="Survived"
)

plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Survival")

plt.savefig("plots/survival_by_gender.png")
plt.close()

# =====================================================
# Visualization 2
# Survival Rate by Passenger Class
# =====================================================

plt.figure(figsize=(6, 4))

sns.barplot(
    data=df,
    x="Pclass",
    y="Survived"
)

plt.title("Survival Rate by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Average Survival")

plt.savefig("plots/survival_by_class.png")
plt.close()

# =====================================================
# Visualization 3
# Age Distribution
# =====================================================

plt.figure(figsize=(8,5))

plt.hist(
    df[df["Survived"]==1]["Age"],
    bins=20,
    alpha=0.6,
    label="Survived"
)

plt.hist(
    df[df["Survived"]==0]["Age"],
    bins=20,
    alpha=0.6,
    label="Not Survived"
)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")

plt.legend()

plt.savefig("plots/age_distribution.png")
plt.close()

# =====================================================
# Visualization 4
# Fare vs Age
# =====================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=df,
    x="Age",
    y="Fare",
    hue="Survived"
)

plt.title("Fare vs Age")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.savefig("plots/fare_vs_age.png")
plt.close()

# =====================================================
# Correlation Matrix using NumPy
# =====================================================

numeric_df = df.select_dtypes(include=np.number)

correlation = np.corrcoef(numeric_df.T)

print("\n" + "=" * 60)
print("CORRELATION MATRIX")
print("=" * 60)
print(correlation)

print("\nEDA COMPLETED SUCCESSFULLY")
print("Plots saved inside plots folder.")