import pandas as pd
from sklearn.model_selection import train_test_split

# CSV ke lambe naam -> chhote naam (XGBoost [ ] wale naam nahi leta)
COLUMNS = {
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "failure",
}
FEATURES = ["air_temp", "process_temp", "speed", "torque", "tool_wear"]


def load_data():
    df = pd.read_csv("data/ai4i2020.csv")
    return df.rename(columns=COLUMNS)


def split_data(df):
    X = df[FEATURES]      # input: sensor readings
    y = df["failure"]     # output: jo predict karna hai

    # 60% train, baaki 40% ko aadha-aadha
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
    print("Train:", X_train.shape, "failures:", y_train.sum())
    print("Val  :", X_val.shape, "failures:", y_val.sum())
    print("Test :", X_test.shape, "failures:", y_test.sum())