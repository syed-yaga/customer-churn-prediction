import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print(df["Churn"].value_counts())
df["Churn"].value_counts().plot(kind="bar")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

# plt.show()


print(df.describe())

plt.hist(df[df["Churn"] == "No"]["tenure"], bins=20)

plt.title("Tenure of Customers Who Stayed")
plt.xlabel("Months")
plt.ylabel("Customers")

# plt.show()


plt.hist(df[df["Churn"] == "Yes"]["tenure"], bins=20)

plt.title("Tenure of Customers Who Churned")
plt.xlabel("Months")
plt.ylabel("Customers")

# plt.show()

plt.hist(df[df['Churn'] == 'Yes']['MonthlyCharges'], bins=20)


plt.title('Monthly Charges of Churned Customers')


# plt.show()

print(pd.crosstab(df["Contract"], df["Churn"]))

print(pd.crosstab(df["gender"], df["Churn"]))

print(pd.crosstab(df["SeniorCitizen"], df["Churn"]))

print(pd.crosstab(df["InternetService"], df["Churn"]))

print(pd.crosstab(df["PaymentMethod"], df["Churn"]))
