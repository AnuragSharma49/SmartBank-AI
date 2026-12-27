# Load the Saved Model and Predict a New Customer

import joblib
import pandas as pd
from pathlib import Path

model_path = Path(__file__).resolve().parent.parent / "models" / "logistic_regression.pkl"

model = joblib.load(model_path)

customer = pd.DataFrame([{
    "age": 29,
    "annual_income": 460000,
    "credit_score": 630,
    "employment_years": 2,
    "loan_amount": 450000,
    "loan_term_months": 42,
    "interest_rate": 14.25,
    "loan_to_income_ratio":460000 / 450000
}])

prediction = model.predict(customer)

probability = model.predict_proba(customer)[0][1] * 100

print("Predicted Default Status:", prediction[0])
print("Default Probability:", round(probability, 2), "%")

# Save new customer prediction to history CSV
report_path = Path(__file__).resolve().parent.parent / "dataset" / "new_customer_predictions.csv"

new_row = customer.copy()
new_row["predicted_status"] = int(prediction[0])
new_row["default_probability_pct"] = round(probability, 2)

new_row.to_csv(
    report_path,
    mode="a",                         # 'a' = purani rows delete na karke neeche add karo
    header=not report_path.exists(),  # header sirf pehli baar likho
    index=False
)

print("Saved to:", report_path)