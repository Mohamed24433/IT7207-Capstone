# Workshop failure model card

| Field | Verified setting |
|---|---|
| Model version | `ai4i-xgb-4bd8fcba7c77` |
| Runtime | SageMaker XGBoost `1.7-1` with binary logistic objective |
| Training | One CPU `ml.m4.xlarge` SageMaker job with 7,000 training and 1,500 validation rows |
| Threshold | `0.35`, selected on validation by failure-class F1 with recall as the tie-breaker |
| Inference | SageMaker Batch Transform, followed by recreation from the same artifact |
| Held-out results | 1,500 AWS predictions, 98.67% accuracy, 74.51% failure recall, F1 0.792 |
| Artifact | `models/run01/model.tar.gz`, 55,064 bytes, SHA-256 `4bd8fcba7c776a7a78e29f75baeeff2916fcef155ec203b88418007379202fc7` |

The prototype uses six synthetic equipment fields and saved feature order, as defined by `preprocessing/feature_schema.json`. It supports a workshop demonstration. Real equipment and future operating periods require independent validation. The score is a logistic model output with no calibration evidence. The deployed classifier missed 13 failures and flagged 7 non-failure readings in the held-out evaluation.
