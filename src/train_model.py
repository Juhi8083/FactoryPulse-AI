import os
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import load_data, split_data

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())

model = XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_val)
print(confusion_matrix(y_val, pred))
print(classification_report(y_val, pred, digits=3))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/failure_model.joblib")
print("Model saved")