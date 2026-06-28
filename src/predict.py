import joblib
import pandas as pd


model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")

customer_data = {
    "gender": ["Female"],
    "SeniorCitizen":1,
    "Partner": ["Yes"],
    "Dependents": ["No"],
    "tenure":12,
    "PhoneService": ["No"],
    "MultipleLines": ["No phone service"],
    "InternetService": ["DSL"],
    "OnlineSecurity": ["No"],
    "OnlineBackup": ["Yes"],
    "DeviceProtection": ["No"],
    "TechSupport": ["No"],
    "StreamingTV": ["No"],
    "StreamingMovies": ["No"],
    "Contract": ["Month-to-month"],
    "PaperlessBilling": ["Yes"],
    "PaymentMethod": ["Electronic check"],
    "MonthlyCharges": [29.85],
    "TotalCharges": [29.85],
}

customer = pd.DataFrame(customer_data)


customer = pd.get_dummies(customer, drop_first=True, dtype=int)


training_features = scaler.feature_names_in_


customer = customer.reindex(columns=training_features, fill_value=0)


customer_scaled = scaler.transform(customer)
prediction = model.predict(customer_scaled)
probability = model.predict_proba(customer_scaled)

print(f"Prediction (1=Churn, 0=Stay): {prediction[0]}")
print(f"Churn Probability: {probability[0][1]:.2%}")
