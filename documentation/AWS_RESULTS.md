# Verified AWS run01 results

Student review checkpoint recorded 18:05 Bahrain time, 30 December 2026.

## Training and model selection

- `it7207-run01-train` completed on one `ml.m4.xlarge` with SageMaker XGBoost `1.7-1`. The notebook used `conda_python3`, Python 3.10.20 and XGBoost 1.7.4 for scoring validation.
- The job reported 129 training seconds and 129 billable seconds. Elapsed time from creation through completion was 177.1 s.
- `models/run01/model.tar.gz` contains 55,064 bytes. SHA-256 `4bd8fcba7c776a7a78e29f75baeeff2916fcef155ec203b88418007379202fc7`. The matching frozen version is `ai4i-xgb-4bd8fcba7c77`.
- The same 1,500 validation scores were used for both thresholds. At 0.50, the classifier found 26 failures with 8 false alarms and F1 0.612. At 0.35, it found 33 failures with 11 false alarms and F1 0.695. The lower threshold was frozen before evaluating held-out data.
- The notebook role returned `AccessDeniedException` for CloudWatch log export. The SageMaker job record preserves final metrics and phase timestamps in `results/training/run01/aws_job_history.json`.

- `validation:aucpr` 0.723330
- `train:aucpr` 0.973010

## Deployed evaluation

| Held-out result | XGBoost at 0.35 | Majority baseline |
|---|---:|---:|
| Records | 1,500 | 1,500 |
| Accuracy | 98.67% | 96.60% |
| Failure precision | 84.44% | 0.00% |
| Failure recall | 74.51% | 0.00% |
| Failure F1 | 0.792 | 0.000 |
| True negatives | 1,442 | 1,449 |
| False positives | 7 | 0 |
| False negatives | 13 | 51 |
| True positives | 38 | 0 |

The six demonstration readings were chosen before prediction. The eligible records were sorted by original identifier and the first three from each class were used. All six returned a binary class and the same model version. Held-out performance includes every test record, including misclassifications.

| Record ID | Type | Actual class | AWS predicted class | AWS score |
|---:|---|---:|---:|---:|
| 4 | L | 0 | 0 | 0.000702 |
| 12 | H | 0 | 0 | 0.001441 |
| 15 | L | 0 | 0 | 0.001230 |
| 328 | L | 1 | 1 | 0.857570 |
| 848 | L | 1 | 1 | 0.793617 |
| 1163 | L | 1 | 1 | 0.770580 |

All six cases were submitted again under `it7207-run01-model-2`, which loaded the original saved artifact. Their scores and classes agreed with the first AWS job at the recorded `1e-6` tolerance. Both complete AWS score files are in `results/predictions/run01/`. The independent verification reconciled 1,500 unique IDs, actual labels, raw scores, classes, the confusion matrix and failure metrics.

### Client-side input tests

- `missing_field` returned Missing required field: Torque [Nm].
- `unsupported_type` returned Unsupported Type: expected L, M, or H.
- `non_numeric` returned Non-numeric value for Rotational speed [rpm].
- `non_finite` returned Non-finite value for Air temperature [K].

## Resources and handover

| SageMaker job | Records | Elapsed job duration | Active runtime when reported |
|---|---:|---:|---:|
| `it7207-run01-train` | 7,000 training and 1,500 validation | 177.1 s | 129 s reported training |
| `it7207-run01-holdout` | 1,506 | 365.6 s | 148.7 s |
| `it7207-run01-recreation` | 6 | 512.7 s | 147.7 s |

The workflow used one training job and two Batch Transform jobs. It created two SageMaker Model registrations and no real-time endpoint. The financial budget was unavailable. Job timings, bytes and counts are measured usage. AWS Academy accepted End Lab and displayed 00:00:00. The sandbox denied manual deletion of the first model registration. Individual resource termination after lab shutdown was not independently verified. The project created no real-time endpoint.

