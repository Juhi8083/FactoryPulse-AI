import joblib
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix

from preprocessing import load_data, split_data

THRESHOLD = 0.3

X_train, X_val, X_test, y_train, y_val, y_test = split_data(load_data())
model = joblib.load("models/failure_model.joblib")

prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= THRESHOLD).astype(int)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))
print("PR-AUC:", round(average_precision_score(y_test, prob), 3))

# SHAP: model ne ye decision kyun liya
values = shap.TreeExplainer(model)(X_test)

shap.plots.beeswarm(values, show=False)      # sab readings ka overview
plt.savefig("reports/shap_summary.png", bbox_inches="tight")
plt.close()

shap.plots.waterfall(values[prob.argmax()], show=False)   # sabse risky reading
plt.savefig("reports/shap_one_machine.png", bbox_inches="tight")
plt.close()
print("SHAP charts reports folder mein hain")