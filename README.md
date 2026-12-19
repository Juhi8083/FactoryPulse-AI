# FactoryPulse AI

Predictive maintenance demo: failure-risk model, unusual-reading detector, a RAG copilot over sample SOPs, and a LangGraph agent that drafts maintenance reports that **a technician must approve**.

> **Important:** the data is synthetic (AI4I 2020), the SOPs are samples written for this demo (not manufacturer manuals), and the dashboard replays test data. Nothing here is real machine telemetry.

![Dashboard](docs/dashboard.png)

## How it works

```mermaid
flowchart LR
  A[Simulated sensor readings] --> B[XGBoost failure risk]
  A --> C[Isolation Forest unusual reading]
  B -->|risk >= 0.3 = ALERT| D[LangGraph agent]
  D --> E[Analyze sensor findings]
  E --> F[Search sample SOPs]
  F --> G[Local LLM via Ollama]
  G --> H[Draft report]
  H --> I{Technician approval}
  I -->|approve| J[reports/approved]
  I -->|reject| K[reports/rejected]
```

- **Failure prediction:** XGBoost on 5 sensor features (air temperature, process temperature, rotational speed, torque, tool wear).
- **Unusual readings:** Isolation Forest trained on normal data only. Shown as a separate signal, not as a failure alarm.
- **Explainability:** SHAP summary and per-machine charts.
- **Copilot (RAG):** TF-IDF search over sample SOPs, answers written by `llama3.2:3b` running locally in Ollama, with the source file shown.
- **Agent:** LangGraph workflow (analyze, retrieve, draft, approval, save). The graph pauses at the approval step until a technician approves or rejects.

## Results (held-out test set: 2000 readings, 68 failures)

| Model | Failures caught | False alarms | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|---|
| XGBoost (threshold 0.3) | 46 / 68 | 19 | 0.708 | 0.676 | 0.692 | 0.727 |
| Isolation Forest | 13 / 68 | 107 | 0.108 | 0.191 | 0.138 | n/a |

Failures are only 3.4% of the data, so accuracy is misleading (always predicting "no failure" gives 96.6%). The model was chosen on a validation set (PR-AUC 0.811 vs 0.717 for Random Forest), the 0.3 threshold was also chosen on validation, and the test set was used once for these numbers.

![SHAP summary](reports/shap_summary.png)

## Design decisions

- `TWF`, `HDF`, `PWF`, `OSF`, `RNF` are **not** used as features. They describe the failure type, so using them would leak the answer.
- Sensor findings in reports (for example "high tool wear") come from simple rules in code, not from the LLM, because the small model misjudged numbers.
- No maintenance action runs automatically. Human approval is part of the workflow.

## Limitations

- AI4I is synthetic and has no real time series, so no remaining-useful-life claim is made.
- Demo mode draws about 1 in 5 readings from real failure rows so alerts appear often. Real alert frequency would be much lower.
- A 3B local model can still write imperfect answers. Always check the cited source.
- The failure model's recall (about 68%) means roughly a third of failures are missed.

## Run it

1. Download the AI4I 2020 CSV from [UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and save it as `data/ai4i2020.csv`.
2. Install [Ollama](https://ollama.com/download) and run `ollama pull llama3.2:3b`.
3. Then:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train_model.py
python src/anomaly.py
python src/final_eval.py
streamlit run dashboard/app.py
```

## Project structure

```
src/        preprocessing, training, anomaly, evaluation, rag, copilot, agent
dashboard/  Streamlit app
sops/       sample SOPs (demo only)
reports/    charts (approved/rejected reports are generated at runtime)
```

## Data and credit

AI4I 2020 Predictive Maintenance Dataset, S. Matzka, UCI Machine Learning Repository, DOI 10.24432/C5HS5C, CC BY 4.0.

