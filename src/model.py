import argparse
import platform
import tarfile
import time
from pathlib import Path

from src.evaluation import choose_threshold, read_labels
from src.schema import Preprocessor, read_json, sha256_file, write_bytes, write_json


XGBOOST_TAG = "1.7-1"
XGBOOST_VERSION = "1.7.4"
HYPERPARAMETERS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "max_depth": "4",
    "eta": "0.10",
    "num_round": "160",
    "min_child_weight": "2",
    "subsample": "0.90",
    "tree_method": "hist",
    "seed": "7207",
}


def assert_prepared_file(root, name):
    path = root / "data/processed" / name
    summary = read_json(root / "results/data/split_summary.json")
    if sha256_file(path) != summary["processed_file_sha256"][name]:
        raise ValueError(f"Prepared file changed after the split was recorded: {name}")
    return path


def load_validation_model(artifact, digest):
    import xgboost as xgb

    if xgb.__version__ != XGBOOST_VERSION:
        raise ValueError(f"Expected XGBoost {XGBOOST_VERSION}, found {xgb.__version__}")
    if sha256_file(artifact) != digest:
        raise ValueError("The locally saved training artifact does not match the training record")
    with tarfile.open(artifact, mode="r:gz") as archive:
        models = [item for item in archive.getmembers()
                  if item.isfile() and Path(item.name).name == "xgboost-model"]
        if len(models) != 1:
            raise ValueError("Expected one native xgboost-model member in the training artifact")
        with archive.extractfile(models[0]) as stream:
            data = bytearray(stream.read())
    model = xgb.Booster(params={"nthread": 1})
    model.load_model(data)
    return model


def select_model(root, run_name):
    import numpy as np
    import xgboost as xgb

    training_record = read_json(root / "results/training" / run_name / "job.json")
    if training_record["service"] != "Amazon SageMaker Training" or training_record["status"] != "Completed":
        raise ValueError("A completed SageMaker training record is required")
    if training_record["container_tag"] != XGBOOST_TAG:
        raise ValueError("Training container does not match the supported XGBoost runtime")
    artifact_path = root / "models" / run_name / "model.tar.gz"
    schema_path = root / "preprocessing/feature_schema.json"
    preprocessor = Preprocessor.load(schema_path)
    if sha256_file(schema_path) != training_record["schema_sha256"]:
        raise ValueError("Saved preprocessing differs from the training record")
    if sha256_file(assert_prepared_file(root, "validation.csv")) != training_record["validation_input_sha256"]:
        raise ValueError("Current validation rows differ from the training job's validation split")
    features = assert_prepared_file(root, "validation_features.csv")
    labels = read_labels(assert_prepared_file(root, "validation_labels.csv"))

    start = time.perf_counter()
    model = load_validation_model(artifact_path, training_record["model_sha256"])
    matrix = np.loadtxt(features, delimiter=",", ndmin=2, dtype=np.float32)
    if matrix.shape != (len(labels), len(preprocessor.feature_names)):
        raise ValueError("Validation features and record identifiers are not aligned")
    scores = model.predict(xgb.DMatrix(matrix, nthread=1)).tolist()
    predict_seconds = time.perf_counter() - start
    start = time.perf_counter()
    threshold, comparison = choose_threshold([label for _, label in labels], scores)
    comparison_seconds = time.perf_counter() - start

    frozen = root / "models/model_config.json"
    version = f"ai4i-xgb-{training_record['model_sha256'][:12]}"
    settings = {
        "model_version": version, "training_run": run_name,
        "model_sha256": training_record["model_sha256"], "model_bytes": artifact_path.stat().st_size,
        "schema_sha256": sha256_file(schema_path), "container_tag": XGBOOST_TAG,
        "validation_xgboost_version": XGBOOST_VERSION,
        "validation_python_version": platform.python_version(), "threshold": threshold,
        "threshold_comparison": [0.50, 0.35], "selection_split": "validation",
        "selection_rule": "Highest failure-class F1, then highest failure-class recall, then 0.50",
        "score_meaning": "Binary logistic XGBoost score. Calibration has not been measured.",
    }
    if frozen.exists() and read_json(frozen) != settings:
        raise ValueError("A different model configuration is already frozen in this workspace")

    results = root / "results/training" / run_name
    write_json(results / "validation_experiment.json", {
        "score_origin": "Local predictions from the saved SageMaker training artifact",
        "validation_input_sha256": sha256_file(features), "score_runtime_seconds": predict_seconds,
        "threshold_comparison_seconds": comparison_seconds,
        "majority_baseline": read_json(root / "results/data/majority_baseline.json")["validation"],
        "comparison": comparison, "selected_threshold": threshold, "model_version": version,
    })
    report = ["record_id,actual,score\n"]
    for (record_id, label), score in zip(labels, scores, strict=True):
        report.append(f"{record_id},{label},{score}\n")
    write_bytes(results / "validation_scores.csv", "".join(report).encode("utf-8"))
    write_json(frozen, settings)
    return settings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select a threshold using the saved model and validation records")
    parser.add_argument("run_name")
    args = parser.parse_args()
    print(select_model(Path("."), args.run_name))
