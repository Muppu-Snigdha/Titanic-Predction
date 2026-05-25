🚢 Project Overview

This project focuses on predicting whether a passenger survived the Titanic disaster using Machine Learning techniques.

The project includes:

Data Cleaning

Exploratory Data Analysis (EDA)

Data Visualization

Logistic Regression Model

Survival Prediction

Accuracy Evaluation


This project was developed using Python, Pandas, Seaborn, Matplotlib, and Scikit-learn

📂 Dataset Information

Dataset Name:

Titanic-Dataset.csv

Dataset contains passenger details such as:

Passenger Class

Gender

Age

Fare

Embarked Location

Survival Status

🛠️ Technologies Used

Python

Pandas

NumPy

Matplotlib

Seaborn

Scikit-learn

📦 Required Libraries

Install dependencies using:

pip install pandas numpy matplotlib seaborn scikit-learn


▶️ How to Run the Project

Open terminal inside project folder and run:

python Titanic.py


📊 Project Workflow

1. Dataset Loading

The Titanic dataset is loaded using Pandas.


2. Data Cleaning

Performed:

Missing value handling

Cabin column removal

Duplicate removal

Categorical data conversion


3. Exploratory Data Analysis

Different graphs were generated to analyze:

Survival count

Gender vs survival

Passenger class vs survival

Age distribution

Fare distribution

Correlation heatmap


📈 Generated Graphs

The following graphs are automatically saved in the project folder:

survival_count.png
gender_survival.png
pclass_survival.png
age_distribution.png
fare_distribution.png
heatmap.png
confusion_matrix.png



🤖 Machine Learning Model

Algorithm Used:

Logistic Regression


📉 Model Evaluation

Evaluation Metrics Used:

Accuracy Score

Confusion Matrix

Classification Report


✅ Project Output

The model predicts whether a passenger survived or not based on passenger information.

Approximate Accuracy Achieved:

79% - 80%
