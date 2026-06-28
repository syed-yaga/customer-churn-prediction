import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler  # Added import
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib


df = pd.read_csv("data/Telco-Customer-Churn.csv")


df = df.drop(columns=["customerID"])

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()


df = pd.get_dummies(df, drop_first=True, dtype=int)


X = df.drop(columns=["Churn_Yes"])
y = df["Churn_Yes"]


feature_names = X.columns


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



model = LogisticRegression(random_state=42, max_iter=10000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)


coefficients = pd.DataFrame(
    {"Feature": feature_names, "Coefficient": model.coef_[0]}
)
print("Feature Coefficients:")
print(coefficients.sort_values(by="Coefficient", ascending=False))

print("\nFirst 10 Predictions:")
print(
    pd.DataFrame(
        {"Actual": y_test.iloc[:10].values, "Predicted": y_pred[:10]}
    )
)


accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


joblib.dump(model, "models/churn_model.pkl")
joblib.dump(
    scaler,
    "models/scaler.pkl"
)
