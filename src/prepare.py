import argparse
import platform
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import train_test_split

from src.evaluation import binary_metrics
from src.schema import EXCLUDED, RAW_FIELDS, TARGET, TYPE, Preprocessor, sha256_file, write_bytes, write_json


SEED = 7207
DATASET_SHA256 = "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"


def save_table(table, path, *, header=True):
    content = table.to_csv(index=False, header=header, lineterminator="\n")
    write_bytes(path, content.encode("utf-8"))


def plots(training, folder):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = training[TARGET].value_counts().reindex([0, 1], fill_value=0)
    figure, axes = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    bars = axes.bar(["No failure (0)", "Failure (1)"], counts, color=["#306686", "#b1462d"], width=0.58)
    axes.bar_label(bars, labels=[f"{count:,}" for count in counts], padding=5)
    axes.set(ylabel="Training records", title="Machine failures are rare in the training split")
    axes.set_ylim(0, max(counts) * 1.13)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(folder / "class_distribution.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(figsize=(7.3, 4.8), layout="constrained")
    for label, name, color, alpha in [(0, "No failure", "#306686", 0.20), (1, "Failure", "#b1462d", 0.77)]:
        group = training[training[TARGET] == label]
        axes.scatter(group["Rotational speed [rpm]"], group["Torque [Nm]"],
                     label=name, color=color, alpha=alpha, s=13 if label == 0 else 20, linewidths=0)
    axes.set(xlabel="Rotational speed (rpm)", ylabel="Torque (Nm)",
             title="Speed and torque by failure class in training")
    axes.legend(frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(folder / "speed_torque.png", dpi=170)
    plt.close(figure)


def prepare(root=Path(".")):
    root = Path(root)
    source = root / "data/raw/ai4i2020.csv"
    processed = root / "data/processed"
    results = root / "results/data"
    results.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if source_hash != DATASET_SHA256:
        raise ValueError("Raw CSV differs from the verified UCI source")
    data = pd.read_csv(source, encoding="utf-8-sig")
    if set(data.columns) != {*RAW_FIELDS, *EXCLUDED, TARGET} or len(data.columns) != 14:
        raise ValueError("Unexpected UCI source headers")
    if not data["UDI"].is_unique or set(data[TARGET]) != {0, 1}:
        raise ValueError("Expected unique UDI values and binary labels")
    missing = data.isna().sum().to_dict()
    if any(missing.values()):
        raise ValueError(f"Unexpected missing values in the verified UCI CSV: {missing}")

    def class_counts(table):
        return {str(label): int(count) for label, count in table[TARGET].value_counts().sort_index().items()}

    write_json(results / "dataset_inspection.json", {
        "source": "UCI AI4I 2020 Predictive Maintenance Dataset",
        "doi": "10.24432/C5HS5C", "license": "CC BY 4.0", "sha256": source_hash,
        "rows": len(data), "columns": data.shape[1],
        "dtypes": {name: str(dtype) for name, dtype in data.dtypes.items()},
        "missing_values_by_column": missing, "exact_duplicate_rows": int(data.duplicated().sum()),
        "repeated_feature_rows_after_first": int(data.duplicated(subset=list(RAW_FIELDS)).sum()),
        "class_counts": class_counts(data),
    })

    train, remainder = train_test_split(data, test_size=0.30, random_state=SEED, stratify=data[TARGET])
    validation, test = train_test_split(remainder, test_size=0.50, random_state=SEED, stratify=remainder[TARGET])
    splits = {name: frame.sort_values("UDI") for name, frame in [
        ("train", train), ("validation", validation), ("test", test),
    ]}
    encoder = Preprocessor.fit(splits["train"][TYPE].tolist())
    schema_path = root / "preprocessing/feature_schema.json"
    encoder.save(schema_path)
    files = {}
    manifest_parts = []
    for name, frame in splits.items():
        raw_features = frame.loc[:, list(RAW_FIELDS)]
        values = [encoder.encode(row) for row in raw_features.to_dict("records")]
        encoded = pd.DataFrame(values, index=frame.index, columns=encoder.feature_names)
        labels = frame[["UDI", TARGET]].rename(columns={"UDI": "record_id", TARGET: "actual"})
        manifest_parts.append(labels[["record_id"]].assign(split=name))

        if name in ("train", "validation"):
            path = processed / f"{name}.csv"
            save_table(pd.concat([frame[TARGET], encoded], axis=1), path, header=False)
            files[path.name] = sha256_file(path)

        if name in ("validation", "test"):
            stem = "validation" if name == "validation" else "holdout"
            feature_path = processed / ("validation_features.csv" if name == "validation" else "holdout.csv")
            label_path = processed / f"{stem}_labels.csv"
            save_table(encoded, feature_path, header=False)
            save_table(labels, label_path)
            files[feature_path.name] = sha256_file(feature_path)
            files[label_path.name] = sha256_file(label_path)

        if name == "test":
            raw = pd.concat([labels["record_id"], raw_features], axis=1)
            path = processed / "holdout_raw.csv"
            save_table(raw, path)
            files[path.name] = sha256_file(path)

    manifest = pd.concat(manifest_parts).sort_values("record_id")
    if not manifest["record_id"].is_unique or len(manifest) != len(data):
        raise ValueError("Split manifest did not partition all original records exactly once")
    save_table(manifest, processed / "split_manifest.csv")

    majority = int(splits["train"][TARGET].mode().iloc[0])
    validation_labels = splits["validation"][TARGET].tolist()
    write_json(results / "majority_baseline.json", {
        "chosen_from": "train", "evaluated_on": "validation", "predicted_class": majority,
        "validation": binary_metrics(validation_labels, [majority] * len(validation_labels)),
    })
    plots(splits["train"], results)

    summary = {
        "seed": SEED, "method": "Two stratified sklearn train_test_split calls, then ascending UDI within each split",
        "splits": {name: {"records": len(frame), "class_counts": class_counts(frame)} for name, frame in splits.items()},
        "schema_sha256": sha256_file(schema_path), "processed_file_sha256": files,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "scikit_learn": sklearn_version, "matplotlib": matplotlib.__version__,
                        "python_executable": Path(sys.executable).name},
    }
    write_json(results / "split_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect and prepare the original AI4I CSV")
    parser.add_argument("--root", default=Path("."), type=Path)
    arguments = parser.parse_args()
    output = prepare(arguments.root)
    print({"seed": output["seed"], "splits": output["splits"]})
