import csv
import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile


TYPE = "Type"
NUMERIC_FIELDS = {
    "Air temperature [K]": "K",
    "Process temperature [K]": "K",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "Nm",
    "Tool wear [min]": "min",
}
RAW_FIELDS = (TYPE, *NUMERIC_FIELDS)
RAW_FIELDS_SET = frozenset(RAW_FIELDS)
TYPES = ("L", "M", "H")
TARGET = "Machine failure"
EXCLUDED = ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF")
MAX_FLOAT32 = 3.4028234663852886e38


class ReadingError(ValueError):
    """An invalid equipment reading was rejected before inference."""


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Preprocessor:
    categories: tuple[str, ...]
    fit_rows: int

    def __post_init__(self):
        if self.categories != TYPES or self.fit_rows <= 0:
            raise ValueError("Unexpected Type categories or preprocessing fit count")

    @classmethod
    def fit(cls, training_types):
        observed = set(training_types)
        if observed != set(TYPES):
            raise ValueError("Training Type values must contain exactly L, M, and H")
        return cls(tuple(category for category in TYPES if category in observed), len(training_types))

    @property
    def feature_names(self):
        return tuple(f"Type_{category}" for category in self.categories) + tuple(NUMERIC_FIELDS)

    def encode(self, reading):
        if not isinstance(reading, Mapping):
            raise ReadingError("Expected an object with the six equipment fields")
        missing = [name for name in RAW_FIELDS if name not in reading]
        if missing:
            raise ReadingError(f"Missing required field: {', '.join(missing)}")
        unexpected = sorted(str(name) for name in reading.keys() - RAW_FIELDS_SET)
        if unexpected:
            raise ReadingError(f"Unexpected field: {', '.join(unexpected)}")

        device_type = reading[TYPE]
        if device_type not in self.categories:
            raise ReadingError("Unsupported Type: expected L, M, or H")

        encoded = [int(device_type == category) for category in self.categories]
        for field in NUMERIC_FIELDS:
            value = reading[field]
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                raise ReadingError(f"Non-numeric value for {field}")
            try:
                number = float(value)
            except ValueError as error:
                raise ReadingError(f"Non-numeric value for {field}") from error
            except OverflowError as error:
                raise ReadingError(f"Value outside the supported numeric range for {field}") from error
            if not math.isfinite(number):
                raise ReadingError(f"Non-finite value for {field}")
            if abs(number) > MAX_FLOAT32:
                raise ReadingError(f"Value outside the supported numeric range for {field}")
            encoded.append(number)
        return encoded

    def save(self, path):
        write_json(path, {
            "schema_version": 1,
            "fit_split": "train",
            "fit_rows": self.fit_rows,
            "type_categories": list(self.categories),
            "numeric_units": NUMERIC_FIELDS,
            "raw_feature_order": list(RAW_FIELDS),
            "encoded_feature_order": list(self.feature_names),
            "target": TARGET,
            "excluded_model_fields": list(EXCLUDED),
        })

    @classmethod
    def load(cls, path):
        settings = read_json(path)
        if settings["schema_version"] != 1 or settings["fit_split"] != "train":
            raise ValueError("Unsupported preprocessing configuration")
        model = cls(tuple(settings["type_categories"]), settings["fit_rows"])
        if settings["raw_feature_order"] != list(RAW_FIELDS):
            raise ValueError("Saved raw fields differ from the client schema")
        if settings["encoded_feature_order"] != list(model.feature_names):
            raise ValueError("Saved encoded feature order differs from the client schema")
        if settings["numeric_units"] != NUMERIC_FIELDS:
            raise ValueError("Saved feature units differ from the client schema")
        return model


def read_raw_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        if rows.fieldnames != ["record_id", *RAW_FIELDS]:
            raise ValueError("Expected record_id followed by the six raw feature names")
        return [(int(row.pop("record_id")), row) for row in rows]
