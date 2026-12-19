import time
import joblib

from preprocessing import load_data, split_data

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
model = joblib.load("models/failure_model.joblib")
anomaly = joblib.load("models/anomaly_model.joblib")

for i in range(20):
    reading = X_test.sample(1)                       # ek random reading
    risk = model.predict_proba(reading)[0, 1]
    unusual = -anomaly["model"].score_samples(reading)[0] > anomaly["threshold"]

    status = "ALERT" if risk >= 0.3 else "OK"
    note = "(unusual reading)" if unusual else ""
    print(f"Machine M-{101 + i % 5} | torque={reading['torque'].iloc[0]} | "
          f"wear={reading['tool_wear'].iloc[0]} | risk={risk:.1%} | {status} {note}")
    time.sleep(1)