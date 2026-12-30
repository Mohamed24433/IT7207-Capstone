# Workshop machine failure classifier

This IT7207 prototype classifies the failure status of equipment readings from the UCI AI4I 2020 dataset. It accepts equipment type, air and process temperature, rotational speed, torque and tool wear. The verified SageMaker run includes managed CPU training, Batch Transform predictions on 1,500 held-out rows, four invalid-input tests and six repeated predictions after model recreation.

![Workflow from the UCI CSV to deployment and evaluation](diagrams/architecture.png)

## Data and decisions

The original AI4I CSV is in `data/raw/`. It is synthetic and licensed CC BY 4.0 under DOI `10.24432/C5HS5C`. `SOURCE.md` records its checksum. `documentation/DATA_DICTIONARY.md` defines inputs, units and the fields reserved for tracking or excluded from the model. [UCI dataset record](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

Seed `7207` defines two stratified splits of 7,000 training, 1,500 validation and 1,500 test records. The `Type` encoding is fitted on training categories and saved in `preprocessing/feature_schema.json`, together with feature order and units. The five numeric sensor features keep their original units. Training and validation channel CSVs place the target first. Inference feature CSVs contain only the eight encoded feature columns, with labels and original IDs in separate files. [SageMaker XGBoost input formats](https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost-how-to-use.html)

The baseline chooses the training majority class. On validation it predicted no failure for every row and achieved **96.6% accuracy and 0% failure recall**. The main model is a CPU XGBoost model with the binary logistic objective, trained with one SageMaker job. A single controlled change compares thresholds `0.50` and `0.35` on saved-model validation scores. Failure-class F1 determines the winner, with recall breaking ties. Held-out scores are evaluated after the threshold and artifact are frozen.

## Reproduce the local results

Use Python 3.10–3.12 and the pinned requirements. The Windows checkpoint used Python 3.12.16. Run from the repository root.

```console
python -m venv .venv
```

Activate `.venv` with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a Linux shell. Install packages in the active interpreter.

```console
python -m pip install -r requirements.txt
python -m pip check
python -m src.prepare
python -m src.inference invalid
python -m unittest discover -s tests -v
```

The Linux runtime installs native XGBoost 1.7.4 to match the selected SageMaker `1.7-1` container. Windows preparation and client tests do not need that runtime. The archived Windows wheel has older internal compatibility metadata, so run saved-model selection in the Linux notebook with the matching native version. Use the approved sandbox kernel setup for AWS execution.

Data inspection, labelled plots, split digests and baseline metrics are saved under `results/data/`. `results/invalid_cases.json` contains the four results from the actual client. The automated cloud transport tests use a mock and write to temporary directories.

## Run the AWS workflow

Copy `configuration/aws.example.json` to `configuration/private/aws.json` and enter the supplied region, assigned bucket, supplied role, approved training and inference instance types, and the matching CPU XGBoost image URI resolved in that region. The `configuration/private/` folder is excluded from version control. The SageMaker notebook uses its assigned role through the AWS SDK. [SageMaker XGBoost container versions](https://docs.aws.amazon.com/sagemaker/latest/dg/xgboost.html)

Use one new run name for a new training attempt. When resuming a submitted job, reuse its original run name and unchanged input files. The following sequence uses `run01` as an example.

```console
python -m src.cloud run01 --config configuration/private/aws.json
python -m src.model run01
python -m src.inference holdout run01 --config configuration/private/aws.json
python -m src.inference recreate run01 --config configuration/private/aws.json
```

`src.cloud` uploads just the training and validation channels and downloads the completed training artifact. `src.model` loads the saved artifact against its SHA-256, scores validation locally using the matching XGBoost runtime and writes `models/model_config.json`. The `holdout` action runs the client, submits all 1,500 test feature rows plus six separately saved valid demonstration readings and evaluates the AWS outputs. `recreate` creates a second SageMaker Model from the same artifact and repeats the six cases. [Batch Transform and output order](https://docs.aws.amazon.com/sagemaker/latest/dg/batch-transform.html)

To run one additional reading, use the six fields in `examples/reading.json`. It starts a one-record Batch Transform job when supplied with an existing frozen training run. The numeric score is an XGBoost logistic score. Calibration has not been measured.

```console
python -m src.inference predict run01 examples/reading.json --config configuration/private/aws.json
```

## Evidence, resources and cleanup

For a completed run, preserve `results/training/run01/`, `results/predictions/run01/`, `models/run01/model.tar.gz`, the frozen model config and feature schema. Keep account-specific logs and screenshots private. The expected Batch Transform outputs list the class, model version, and score for each matching record. `heldout_evaluation.csv` joins original record IDs and actual labels to scores. `metrics.json` compares the deployed scores with the same held-out baseline records. `consistency.csv` compares both AWS runs.

Batch Transform fits grouped demonstrations and ends the compute job after processing. A real-time endpoint suits immediate per-reading responses and requires active endpoint capacity. This sequence combines the held-out evaluation and the six-case test in one transform job, then uses a second job to verify recreation. Measure durations, record counts, artifact bytes and job counts from completed run files. Record a financial budget only if AWS Academy shows one.

Before cleanup, open the downloaded files, compare the artifact hash with the frozen configuration, check both batch jobs completed, and verify a clean extraction of the local backup. In SageMaker, delete only the project-owned Model objects named in the completed job records. If S3 deletion is permitted, remove exported staging objects under the exact project run prefix. Record any `AccessDenied` result and what remains. Preserve the notebook and evidence locally, then use the sandbox’s **End Lab** procedure and record its response. The Batch Transform workflow creates no real-time endpoint.

Random splits of generated observations cannot establish transfer to real equipment or performance on later operating periods. This prototype also depends on batch scheduling and has no calibrated score or live workshop validation.

The workflow follows the general concepts in IT7207 Module 3 and AWS’s public documentation. The implementation was written independently with acknowledged AI assistance. See `documentation/AI_ASSISTANCE.md`.

## Verified results from run01

`ai4i-xgb-4bd8fcba7c77` uses threshold `0.35` chosen on validation. On 1,500 held-out predictions from SageMaker Batch Transform, it achieved 98.67% accuracy, 84.44% failure precision, 74.51% failure recall and F1 0.792. It detected 38 of the 51 failures and produced 7 false alarms. The majority baseline had 96.60% accuracy and detected zero failures on the same records.

The six demonstration classes and scores matched after the same artifact was deployed under a new model registration. See `documentation/AWS_RESULTS.md` for actual job measurements and `results/predictions/run01/` for raw scores, joined labels and evaluation.
