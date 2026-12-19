import joblib
from sklearn.metrics import precision_score, recall_score, f1_score

from preprocessing import load_data, split_data

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
model = joblib.load("models/failure_model.joblib")

prob = model.predict_proba(X_val)[:, 1]   # failure ki probability

for t in [0.5, 0.4, 0.3, 0.2, 0.1]:
    pred = (prob >= t).astype(int)
    caught = ((pred == 1) & (y_val == 1)).sum()
    false_alarm = ((pred == 1) & (y_val == 0)).sum()
    print(f"threshold={t}  precision={precision_score(y_val, pred):.3f}  "
          f"recall={recall_score(y_val, pred):.3f}  f1={f1_score(y_val, pred):.3f}  "
          f"pakde={caught}  false_alarm={false_alarm}")