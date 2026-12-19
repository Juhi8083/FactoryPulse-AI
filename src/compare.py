from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from preprocessing import load_data, split_data

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_val)[:, 1]
    print(name, "PR-AUC =", round(average_precision_score(y_val, prob), 3))