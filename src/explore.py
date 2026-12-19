import pandas as pd

df = pd.read_csv("data/ai4i2020.csv")

print(df.shape)
print(df.head())
print(df.isnull().sum())
print(df["Machine failure"].value_counts())                                                        
print("Duplicates:", df.duplicated().sum())