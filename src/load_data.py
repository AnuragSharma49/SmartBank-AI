import os
from dotenv import load_dotenv
import mysql.connector

load_dotenv()

conn = mysql.connector.connect(
    host=os.getenv("DB_HOST"),
    user=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    database=os.getenv("DB_NAME"),
)


query = """
SELECT
    customers.customer_id,
    customers.age,
    customers.annual_income,
    customers.credit_score,
    customers.employment_years,
    loans.loan_amount,
    loans.loan_term_months,
    loans.interest_rate,
    loans.defaulted
FROM customers
INNER JOIN loans
ON customers.customer_id = loans.customer_id
"""

df = pd.read_sql(query, conn)
print(df)

print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# 0 = Non-Default = Loan repayment on time
# 1 = Default = Loan repayment over due  
# Machine Learning Class Distribution ----------------------------------------------------------------------------------->

print("\nLoan Default Distribution:")    
print(df["defaulted"].value_counts())

print("\nDefault Percentage:")
print(df["defaulted"].value_counts(normalize=True) * 100)

print("\nAverage Financial Details by Default Status:")

print(
    df.groupby("defaulted")[
        ["age", "annual_income", "credit_score", "loan_amount"]
    ].mean()
)


# DATA VISUALIZATION ----------------------------------------------------------------------------------->

import matplotlib.pyplot as plt
import seaborn as sns

#A.Countplot
sns.countplot(data=df, x="defaulted")
plt.title("Loan Default Distribution")
plt.xlabel("Default Status (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.show()

#B.Credit Score Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="defaulted", y="credit_score")
plt.title("Credit Score vs Loan Default")
plt.xlabel("Default Status (0 = No, 1 = Yes)")
plt.ylabel("Credit Score")
plt.show()

#C.Annual Income Boxplot
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="defaulted", y="annual_income")
plt.title("Annual Income vs Loan Default")
plt.xlabel("Default Status (0 = No, 1 = Yes)")
plt.ylabel("Annual Income (₹)")
plt.show()

#D.Correlation Matrix
plt.figure(figsize=(10, 7))
correlation = df.corr(numeric_only=True)
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("SmartBank AI - Correlation Matrix")
plt.show()



#Data Cleaning  ----------------------------------------------------------------------------------->

print("Before Cleaning:")
print("Shape:", df.shape)

df = df.drop_duplicates()
df = df.dropna()

print("\nAfter Cleaning:")
print("Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())



# FEATURE ENGINEERING  (LOAN/INCOME) RATIO----------------------------------------------------------------------------------->

df["loan_to_income_ratio"] = (
    df["loan_amount"] / df["annual_income"]
)
print(df[["annual_income", "loan_amount", "loan_to_income_ratio"]])



# SEPARATING FEATURES AND TARGET  ----------------------------------------------------------------------------------->
# X : input   Y: Output
X = df.drop("defaulted", axis=1)
y = df["defaulted"]

print("\nIndependent Variables (X):")
print(X.head())

print("\nDependent Variable (y):")
print(y.head())


# Training & Testing Split ----------------------------------------------------------------------------------->
from sklearn.model_selection import train_test_split

X = df.drop(columns=["defaulted", "customer_id"])
y = df["defaulted"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)


# Train Your First ML Mode ----------------------------------------------------------------------------------->
# Logistic Regression --> Logistic Regression ek supervised ML algorithm hai jo input data ke basis par kisi category ki probability predict karta hai.

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# Make Predictions using Your Trained Model ----------------------------------------------------------------------------------->
y_pred = model.predict(X_test)
print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(y_pred)

# accuracy ----------------------------------------------------------------------------------->
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

#Confusion Matrix (TP/TN/FP/FN) ----------------------------------------------------------------------------------->
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-Default", "Default"]
)

display.plot()
plt.title("SmartBank AI - Confusion Matrix")
plt.show()

#Precision/recall/F1 score ----------------------------------------------------------------------------------->
from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Non-Default", "Default"],
    zero_division=0
))


#Predict Default Probability ----------------------------------------------------------------------------------->
probabilities = model.predict_proba(X_test)
print("\nDefault Probabilities:")
for i, probability in enumerate(probabilities):
    print("Customer", i + 1)
    print("Non-Default Probability:", probability[0] * 100, "%")
    print("Default Probability:", probability[1] * 100, "%")



#Customer Risk Classification ----------------------------------------------------------------------------------->
print("\nCustomer Risk Classification:")
for i, probability in enumerate(probabilities):
    default_probability = probability[1] * 100

    if default_probability < 30:
        risk = "Low Risk"
    elif default_probability <= 60:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    print("Customer", i + 1)
    print("Default Probability:", round(default_probability, 2), "%")
    print("Risk Category:", risk)
    print("----------------------")


#Create Customer Risk Report using Pandas ----------------------------------------------------------------------------------->
risk_report = pd.DataFrame({
    "Actual Status": y_test.values,
    "Predicted Status": y_pred,
    "Default Probability": (probabilities[:, 1] * 100).round(2)
})

risk_report["Risk Category"] = risk_report["Default Probability"].apply(
    lambda x: "Low Risk" if x < 30
    else "Medium Risk" if x <= 60
    else "High Risk"
)

print("\nSmartBank AI - Customer Risk Report")
print(risk_report)



#Export Customer Risk Report to CSV ----------------------------------------------------------------------------------->
risk_report.to_csv(
    "customer_risk_report.csv",
    index=False
)

# Save the model -- model folder ----------------------------------------------------------------------------------->
from pathlib import Path
import joblib
project_dir = Path(__file__).resolve().parent.parent

model_dir = project_dir / "models"

model_dir.mkdir(exist_ok=True)

model_path = model_dir / "logistic_regression.pkl"

joblib.dump(model, model_path)

print("\nModel Saved Successfully!")
print("Model Location:", model_path)





print("\nRisk Report Exported Successfully!")

print("\nModel Training Completed!")

conn.close()