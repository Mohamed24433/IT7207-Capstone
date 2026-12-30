import argparse
import csv
import math
from pathlib import Path

from src.schema import read_json, sha256_file, write_json


def binary_metrics(actual, predicted):
    if len(actual) != len(predicted) or not actual:
        raise ValueError("Actual and predicted labels must be nonempty and have the same length")
    cells = [[0, 0], [0, 0]]
    for expected, result in zip(actual, predicted, strict=True):
        if expected not in (0, 1) or result not in (0, 1):
            raise ValueError("Labels must be 0 or 1")
        cells[expected][result] += 1
    (tn, fp), (fn, tp) = cells
    return {
        "records": len(actual), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "confusion_matrix": cells, "accuracy": (tp + tn) / len(actual),
        "precision_failure": tp / (tp + fp) if tp + fp else 0.0,
        "recall_failure": tp / (tp + fn) if tp + fn else 0.0,
        "f1_failure": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def read_labels(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["record_id", "actual"]:
            raise ValueError("Expected label file columns record_id,actual")
        rows = [(int(row["record_id"]), int(row["actual"])) for row in reader]
    if not rows or len({record_id for record_id, _ in rows}) != len(rows):
        raise ValueError(f"Missing or duplicate label record identifiers in {path}")
    if set(label for _, label in rows) - {0, 1}:
        raise ValueError("Labels must be 0 or 1")
    return rows


def read_scores(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.reader(stream))
    if not rows or any(len(row) != 1 for row in rows):
        raise ValueError("Expected exactly one score per output line")
    scores = [float(row[0]) for row in rows]
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Expected finite binary XGBoost scores in [0, 1]")
    return scores


def decide(scores, threshold):
    if not 0 < threshold < 1:
        raise ValueError("Decision threshold must be between zero and one")
    return [int(value >= threshold) for value in scores]


def choose_threshold(labels, scores):
    comparison = []
    for threshold in (0.50, 0.35):
        metrics = binary_metrics(labels, decide(scores, threshold))
        comparison.append({"threshold": threshold, **metrics})
    selected = max(comparison, key=lambda row: (row["f1_failure"], row["recall_failure"]))
    return selected["threshold"], comparison


def plot_confusion(metrics, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(5.8, 4.7), layout="constrained")
    matrix = metrics["confusion_matrix"]
    axes.imshow(matrix, cmap="Blues")
    contrast = max(max(matrix[0]), max(matrix[1])) / 2
    for row, values in enumerate(matrix):
        for column, value in enumerate(values):
            axes.text(column, row, f"{value:,}", ha="center", va="center",
                      color="white" if value > contrast else "#10243a", fontweight="bold")
    axes.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No failure", "Failure"],
             yticklabels=["No failure", "Failure"], xlabel="Predicted class", ylabel="Actual class",
             title="Held-out predictions from SageMaker")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def evaluate_deployed(batch_folder, root=Path(".")):
    batch_folder = Path(batch_folder)
    root = Path(root)
    summary = read_json(batch_folder / "job.json")
    model = read_json(root / "models/model_config.json")
    label_path = root / "data/processed/holdout_labels.csv"
    feature_path = root / "data/processed/holdout.csv"
    raw_output = batch_folder / "raw/holdout.csv.out"
    held_out = summary["files"]["holdout.csv"]
    if summary["service"] != "Amazon SageMaker Batch Transform" or summary["status"] != "Completed":
        raise ValueError("A completed SageMaker transform job is required")
    if summary["model_version"] != model["model_version"] or summary["threshold"] != model["threshold"]:
        raise ValueError("Batch model or threshold differs from the frozen model")
    if sha256_file(feature_path) != held_out["input_sha256"]:
        raise ValueError("The original held-out features differ from the uploaded input")
    if sha256_file(raw_output) != held_out["output_sha256"]:
        raise ValueError("The original AWS score output differs from the job record")
    labels = read_labels(label_path)
    if sha256_file(label_path) != held_out["labels_sha256"] or len(labels) != held_out["records"]:
        raise ValueError("Held-out labels differ from the manifest used for inference")
    scores = read_scores(raw_output)
    actual = [label for _, label in labels]
    predicted = decide(scores, model["threshold"])
    deployed = binary_metrics(actual, predicted)
    if len(scores) != held_out["records"]:
        raise ValueError("The number of AWS scores differs from the number of submitted records")
    baseline = read_json(root / "results/data/majority_baseline.json")["predicted_class"]
    joined = batch_folder / "heldout_evaluation.csv"
    with joined.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record_id", "actual", "score", "predicted", "model_version"])
        for (record_id, label), score, prediction in zip(labels, scores, predicted, strict=True):
            writer.writerow([record_id, label, score, prediction, model["model_version"]])
    result = {
        "job_name": summary["job_name"], "model_version": model["model_version"],
        "threshold": model["threshold"], "raw_output_sha256": held_out["output_sha256"],
        "baseline": binary_metrics(actual, [baseline] * len(actual)), "deployed": deployed,
    }
    write_json(batch_folder / "metrics.json", result)
    plot_confusion(deployed, batch_folder / "confusion_matrix.png")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate completed AWS outputs against held-out labels")
    parser.add_argument("batch_folder", type=Path)
    args = parser.parse_args()
    print(evaluate_deployed(args.batch_folder))
