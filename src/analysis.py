import pandas as pd


df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("=" * 50)
print("First 5 Rows")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("Dataset Shape")
print("=" * 50)
print(df.shape)

print("\n" + "=" * 50)
print("Columns")
print("=" * 50)
print(df.columns)

print("\n" + "=" * 50)
print("Dataset Info")
print("=" * 50)
print(df.info())

print("\n" + "=" * 50)
print("Statistics")
print("=" * 50)
print(df.describe())

print("\n" + "=" * 50)
print("Missing Values")
print("=" * 50)
print(df.isnull().sum())

print("\n" + "=" * 50)
print("Target Variable")
print("=" * 50)
print(df["Churn"].value_counts())