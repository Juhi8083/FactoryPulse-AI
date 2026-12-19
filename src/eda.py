import os
import matplotlib.pyplot as plt
from preprocessing import load_data, FEATURES

df = load_data()
os.makedirs("reports", exist_ok=True)

print("Duplicates:", df.duplicated().sum())
print(df[FEATURES].describe().round(1))                        # min, max, average
print(df.groupby("failure")[FEATURES].mean().round(1).T)       # normal vs failure

for col in FEATURES:
    df.boxplot(column=col, by="failure")   # 0 = normal, 1 = failure
    plt.savefig(f"reports/{col}.png")
    plt.close()

print("Charts reports folder mein save ho gaye")