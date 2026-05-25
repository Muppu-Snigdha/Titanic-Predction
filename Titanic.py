import os
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("Titanic-Dataset.csv")

# =========================================================
# PROJECT TITLE
# =========================================================

print("\n===================================================")
print(" TITANIC SURVIVAL PREDICTION PROJECT ")
print("===================================================\n")

# =========================================================
# FIRST 5 ROWS
# =========================================================

print("FIRST 5 ROWS:\n")

print(df.head())

# =========================================================
# DATASET SHAPE
# =========================================================

print("\n===================================================")

print("\nDATASET SHAPE:")

print(df.shape)

# =========================================================
# COLUMN NAMES
# =========================================================

print("\n===================================================")

print("\nCOLUMN NAMES:\n")

print(df.columns)

# =========================================================
# MISSING VALUES
# =========================================================

print("\n===================================================")

print("\nMISSING VALUES:\n")

print(df.isnull().sum())

# =========================================================
# DATA CLEANING
# =========================================================

# FILL MISSING AGE VALUES

df["Age"] = df["Age"].fillna(
    df["Age"].median()
)

# FILL EMBARKED VALUES

df["Embarked"] = df["Embarked"].fillna(
    df["Embarked"].mode()[0]
)

# DROP CABIN COLUMN

df.drop(
    "Cabin",
    axis=1,
    inplace=True
)

# DROP DUPLICATES

df.drop_duplicates(inplace=True)

print("\n===================================================")

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")

# =========================================================
# CONVERT CATEGORICAL VALUES
# =========================================================

df["Sex"] = df["Sex"].map({

    "male": 0,

    "female": 1
})

df["Embarked"] = df["Embarked"].map({

    "S": 0,

    "C": 1,

    "Q": 2
})

# =========================================================
# GRAPH STYLE
# =========================================================

sns.set_style("darkgrid")

# =========================================================
# GRAPH 1 - SURVIVAL COUNT
# =========================================================

plt.figure(figsize=(6,4))

sns.countplot(

    x="Survived",

    data=df,

    hue="Survived",

    palette="Set2",

    legend=False
)

plt.title("Survival Count")

plt.xlabel("Survived")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("survival_count.png")

plt.show()

# =========================================================
# GRAPH 2 - GENDER VS SURVIVAL
# =========================================================

plt.figure(figsize=(6,4))

sns.countplot(

    x="Sex",

    hue="Survived",

    data=df,

    palette="coolwarm"
)

plt.title("Gender vs Survival")

plt.xlabel("Sex")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("gender_survival.png")

plt.show()

# =========================================================
# GRAPH 3 - PASSENGER CLASS VS SURVIVAL
# =========================================================

plt.figure(figsize=(6,4))

sns.countplot(

    x="Pclass",

    hue="Survived",

    data=df,

    palette="Set1"
)

plt.title("Passenger Class vs Survival")

plt.xlabel("Passenger Class")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("pclass_survival.png")

plt.show()

# =========================================================
# GRAPH 4 - AGE DISTRIBUTION
# =========================================================

plt.figure(figsize=(8,5))

sns.histplot(

    df["Age"],

    bins=30,

    kde=True,

    color="blue"
)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("age_distribution.png")

plt.show()

# =========================================================
# GRAPH 5 - FARE DISTRIBUTION
# =========================================================

plt.figure(figsize=(8,5))

sns.histplot(

    df["Fare"],

    bins=30,

    kde=True,

    color="green"
)

plt.title("Fare Distribution")

plt.xlabel("Fare")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("fare_distribution.png")

plt.show()

# =========================================================
# GRAPH 6 - HEATMAP
# =========================================================

plt.figure(figsize=(10,6))

sns.heatmap(

    df.corr(numeric_only=True),

    annot=True,

    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("heatmap.png")

plt.show()

# =========================================================
# FEATURE SELECTION
# =========================================================

X = df[[

    "Pclass",

    "Sex",

    "Age",

    "SibSp",

    "Parch",

    "Fare",

    "Embarked"
]]

y = df["Survived"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42
)

# =========================================================
# MODEL TRAINING
# =========================================================

model = LogisticRegression(

    max_iter=1000
)

model.fit(

    X_train,

    y_train
)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# MODEL ACCURACY
# =========================================================

accuracy = accuracy_score(

    y_test,

    y_pred
)

print("\n===================================================")

print("\nMODEL ACCURACY:\n")

print("Accuracy Score:", accuracy)

# =========================================================
# CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(

    y_test,

    y_pred
)

print("\n===================================================")

print("\nCONFUSION MATRIX:\n")

print(cm)

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\n===================================================")

print("\nCLASSIFICATION REPORT:\n")

print(classification_report(

    y_test,

    y_pred
))

# =========================================================
# GRAPH 7 - CONFUSION MATRIX HEATMAP
# =========================================================

plt.figure(figsize=(6,4))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues"
)

plt.title("Confusion Matrix Heatmap")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n===================================================")
print(" PROJECT SUMMARY ")
print("===================================================\n")

print("1. Dataset Loaded Successfully")

print("2. Data Cleaning Completed")

print("3. Exploratory Data Analysis Completed")

print("4. Data Visualization Completed")

print("5. Logistic Regression Applied")

print("6. Titanic Survival Prediction Completed")

print("7. Model Evaluation Completed")

print("8. Graphs Generated Successfully")

print("\nPROJECT COMPLETED SUCCESSFULLY!")