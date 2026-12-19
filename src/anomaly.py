import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import load_data, split_data

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())

model = IsolationForest(n_estimators=300, random_state=42)
model.fit(X_train[y_train == 0])          # sirf normal data

# score jitna bada, reading utni ajeeb
val_score = -model.score_samples(X_val)
threshold = float(__import__("numpy").quantile(val_score[y_val == 0], 0.95))

pred = (-model.score_samples(X_test) > threshold).astype(int)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))

joblib.dump({"model": model, "threshold": threshold}, "models/anomaly_model.joblib")
print("Anomaly model saved")