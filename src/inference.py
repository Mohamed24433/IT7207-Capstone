import argparse
import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from src.cloud import AwsConfig, AwsJobs, BatchInput, resource_name
from src.evaluation import decide, evaluate_deployed, read_labels, read_scores
from src.model import assert_prepared_file
from src.schema import RAW_FIELDS, Preprocessor, ReadingError, read_json, read_raw_rows, sha256_file, write_bytes, write_json


@dataclass(frozen=True)
class Prediction:
    predicted_class: int
    score: float
    model_version: str


def save_csv(path, rows):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    write_bytes(path, buffer.getvalue().encode("utf-8"))


class InferenceClient:
    def __init__(self, root):
        self.root = Path(root)
        self.schema = Preprocessor.load(self.root / "preprocessing/feature_schema.json")

    def encode(self, reading):
        return self.schema.encode(reading)

    def predict(self, reading, run, jobs):
        row = self.encode(reading)
        purpose = f"client-{uuid4().hex[:10]}"
        path = self.root / "results/predictions" / run / purpose / "input/reading.csv"
        save_csv(path, [row])
        output, summary = jobs.batch(self.root, run, purpose, 1, [BatchInput(path, 1)])
        scores = read_scores(output / "raw/reading.csv.out")
        return Prediction(decide(scores, summary["threshold"])[0], scores[0], summary["model_version"])


def run_invalid_tests(client, example_path, output_path):
    valid = read_json(example_path)
    client.encode(valid)
    missing = dict(valid)
    missing.pop("Torque [Nm]")
    cases = [
        ("missing_field", missing, "Missing required field"),
        ("unsupported_type", {**valid, "Type": "X"}, "Unsupported Type"),
        ("non_numeric", {**valid, "Rotational speed [rpm]": "fast"}, "Non-numeric value"),
        ("non_finite", {**valid, "Air temperature [K]": "Infinity"}, "Non-finite value"),
    ]
    results = []
    for case, reading, expected in cases:
        try:
            client.predict(reading, "validation-only", jobs=None)
        except ReadingError as error:
            results.append({"case": case, "reading": reading, "expected": expected,
                            "actual": str(error), "passed": str(error).startswith(expected),
                            "validated_in": "Python inference client before AWS submission"})
        else:
            raise AssertionError(f"The client failed to reject {case}")
    write_json(output_path, results)
    if not all(result["passed"] for result in results):
        raise AssertionError("At least one invalid-input test returned the wrong reason")
    return results


def prepare_demonstration(client, folder):
    root = client.root
    labels = read_labels(assert_prepared_file(root, "holdout_labels.csv"))
    raw_rows = read_raw_rows(assert_prepared_file(root, "holdout_raw.csv"))
    if [key for key, _ in labels] != [key for key, _ in raw_rows]:
        raise ValueError("Held-out labels and raw equipment rows are not aligned")
    features = assert_prepared_file(root, "holdout.csv")
    requested = {0: 3, 1: 3}
    demonstration = []
    with features.open(newline="", encoding="utf-8") as stream:
        for (record_id, actual), (_, reading), values in zip(labels, raw_rows, csv.reader(stream), strict=True):
            encoded = client.encode(reading)
            if encoded != [float(value) for value in values]:
                raise ValueError(f"Client and held-out feature order or preprocessing differ for record {record_id}")
            if requested[actual]:
                demonstration.append((record_id, actual, reading, encoded))
                requested[actual] -= 1
    if any(requested.values()):
        raise ValueError("Expected three held-out records per target class for the six-case demonstration")

    csv_path = folder / "demo.csv"
    labels_path = folder / "demo_labels.csv"
    reading_path = folder / "demo_readings.csv"
    save_csv(csv_path, [encoded for _, _, _, encoded in demonstration])
    save_csv(labels_path, [["record_id", "actual"], *[(key, label) for key, label, _, _ in demonstration]])
    save_csv(reading_path, [["record_id", *RAW_FIELDS], *[
        [key, *(reading[field] for field in RAW_FIELDS)] for key, _, reading, _ in demonstration
    ]])
    return [BatchInput(features, len(labels), sha256_file(root / "data/processed/holdout_labels.csv")),
            BatchInput(csv_path, len(demonstration), sha256_file(labels_path))]


def run_demonstration(root, run, jobs):
    resource_name(run, "holdout")
    client = InferenceClient(root)
    result_dir = root / "results/predictions" / run
    demo_inputs = result_dir / "demonstration_inputs"
    inputs = prepare_demonstration(client, demo_inputs)
    run_invalid_tests(client, root / "examples/reading.json", result_dir / "invalid_cases.json")
    out, job = jobs.batch(root, run, "holdout", 1, inputs)
    labels = read_labels(demo_inputs / "demo_labels.csv")
    readings = read_raw_rows(demo_inputs / "demo_readings.csv")
    scores = read_scores(out / "raw/demo.csv.out")
    predicted = decide(scores, job["threshold"])
    if [key for key, _ in labels] != [key for key, _ in readings]:
        raise ValueError("Demonstration readings and labels are not aligned")
    results = [["record_id", *RAW_FIELDS, "expected_behavior", "actual", "score", "predicted",
                "model_version", "system_test_pass", "classification_correct"]]
    for (record_id, actual), (_, reading), score, prediction in zip(labels, readings, scores, predicted, strict=True):
        results.append([record_id, *(reading[field] for field in RAW_FIELDS), "Valid reading returns a class and version",
                        actual, score, prediction, job["model_version"], True, actual == prediction])
    save_csv(out / "valid_cases.csv", results)
    evaluate_deployed(out, root)
    return job


def run_recreation(root, run, jobs):
    result_dir = root / "results/predictions" / run
    original = result_dir / "holdout"
    first = read_json(original / "job.json")
    labels_path = result_dir / "demonstration_inputs/demo_labels.csv"
    labels = read_labels(labels_path)
    path = result_dir / "demonstration_inputs/demo.csv"
    raw = original / "raw/demo.csv.out"
    manifest = first["files"]["demo.csv"]
    if (sha256_file(path) != manifest["input_sha256"] or sha256_file(labels_path) != manifest["labels_sha256"]
            or sha256_file(raw) != manifest["output_sha256"]):
        raise ValueError("Recreation inputs or original predictions differ from the first cloud job")
    out, second = jobs.batch(root, run, "recreation", 2, [BatchInput(path, len(labels), sha256_file(labels_path))])
    if (first["model_name"] == second["model_name"] or first["model_version"] != second["model_version"]
            or first["model_sha256"] != second["model_sha256"] or first["threshold"] != second["threshold"]):
        raise ValueError("Recreation must use a new SageMaker Model with the same frozen artifact and threshold")

    first_scores = read_scores(raw)
    second_scores = read_scores(out / "raw/demo.csv.out")
    first_classes = decide(first_scores, first["threshold"])
    second_classes = decide(second_scores, second["threshold"])
    comparison = [["record_id", "actual", "first_score", "recreated_score", "first_class", "recreated_class",
                   "model_version", "matches"]]
    all_match = True
    for (record_id, actual), score, repeat, first_class, second_class in zip(
            labels, first_scores, second_scores, first_classes, second_classes, strict=True):
        match = (math.isclose(score, repeat, rel_tol=1e-6, abs_tol=1e-6) and first_class == second_class)
        comparison.append([record_id, actual, score, repeat, first_class, second_class, first["model_version"], match])
        all_match &= match
    save_csv(out / "consistency.csv", comparison)
    write_json(out / "consistency.json", {
        "first_job": first["job_name"], "recreated_job": second["job_name"],
        "same_saved_model_sha256": first["model_sha256"], "model_version": first["model_version"],
        "records_compared": len(labels), "score_absolute_and_relative_tolerance": 1e-6,
        "all_predictions_match": all_match,
    })
    if not all_match:
        raise ValueError("At least one recreated score or class differs. Consult consistency.csv.")
    return second


def main():
    root = Path(".")
    parser = argparse.ArgumentParser(description="Validate raw readings and run SageMaker Batch Transform")
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("invalid", help="Run the four client-side rejection tests locally")
    for name in ("predict", "holdout", "recreate"):
        subparser = subcommands.add_parser(name)
        subparser.add_argument("run")
        subparser.add_argument("--config", type=Path, required=True)
        if name == "predict":
            subparser.add_argument("reading", type=Path)
    args = parser.parse_args()
    if args.action == "invalid":
        print(run_invalid_tests(InferenceClient(root), root / "examples/reading.json", root / "results/invalid_cases.json"))
        return

    try:
        resource_name(args.run, args.action)
        if args.action == "predict":
            client = InferenceClient(root)
            reading = read_json(args.reading)
            client.encode(reading)
            print(vars(client.predict(reading, args.run, AwsJobs(AwsConfig.load(args.config)))))
        elif args.action == "holdout":
            print(run_demonstration(root, args.run, AwsJobs(AwsConfig.load(args.config))))
        else:
            print(run_recreation(root, args.run, AwsJobs(AwsConfig.load(args.config))))
    except (ReadingError, ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Inference stopped: {error}\n")


if __name__ == "__main__":
    main()
