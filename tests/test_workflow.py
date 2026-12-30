import csv
import io
import shutil
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from botocore.session import Session
from botocore.validate import validate_parameters
from sklearn.metrics import confusion_matrix, f1_score

from src.cloud import AwsConfig, AwsJobs, resource_name
from src.evaluation import binary_metrics, decide, read_labels, read_scores
from src.inference import InferenceClient, run_demonstration, run_invalid_tests, run_recreation
from src.model import load_validation_model
from src.prepare import prepare
from src.schema import read_json, sha256_file, write_bytes, write_json


PROJECT = Path(__file__).resolve().parents[1]


class MockAws:
    """In-memory AWS API stand-in. All output scores are test fixtures."""

    def __init__(self):
        self.objects = {}
        self.models = {}
        self.transforms = {}
        self.service_model = Session().get_service_model("sagemaker")

    def client(self, service, *, region_name):
        return self

    def put_object(self, *, Bucket, Key, Body, ContentType, Metadata, IfNoneMatch):
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    @staticmethod
    def not_found(operation):
        from botocore.exceptions import ClientError
        return ClientError({"Error": {"Code": "ValidationException", "Message": "Could not find requested resource"}}, operation)

    def describe_model(self, *, ModelName):
        if ModelName not in self.models:
            raise self.not_found("DescribeModel")
        return self.models[ModelName]

    def create_model(self, **request):
        validate_parameters(request, self.service_model.operation_model("CreateModel").input_shape)
        self.models[request["ModelName"]] = request

    def describe_transform_job(self, *, TransformJobName):
        if TransformJobName not in self.transforms:
            raise self.not_found("DescribeTransformJob")
        return self.transforms[TransformJobName]

    def create_transform_job(self, **request):
        validate_parameters(request, self.service_model.operation_model("CreateTransformJob").input_shape)
        incoming = request["TransformInput"]["DataSource"]["S3DataSource"]["S3Uri"]
        outgoing = request["TransformOutput"]["S3OutputPath"]
        bucket, input_prefix = incoming.removeprefix("s3://").split("/", 1)
        _, output_prefix = outgoing.removeprefix("s3://").split("/", 1)
        for (name, key), content in tuple(self.objects.items()):
            if name == bucket and key.startswith(input_prefix):
                data = list(csv.reader(content.decode().splitlines()))
                if any(len(row) != 8 for row in data):
                    raise AssertionError("Expected eight numeric features and no target or ID")
                scores = ["0.8" if float(row[-2]) >= 50 else "0.2" for row in data]
                self.objects[(bucket, output_prefix + Path(key).name + ".out")] = ("\n".join(scores) + "\n").encode()
        self.transforms[request["TransformJobName"]] = {**request, "TransformJobStatus": "Completed"}


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        for name in ("data/raw/ai4i2020.csv", "examples/reading.json"):
            path = cls.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / name, path)
        cls.first_split = prepare(cls.root)

    def test_reproducible_stratified_splits_and_csv_layouts(self):
        other = prepare(self.root)
        self.assertEqual(self.first_split, other)
        self.assertEqual(other["splits"]["train"]["class_counts"], {"0": 6763, "1": 237})
        self.assertEqual(other["splits"]["validation"]["class_counts"], {"0": 1449, "1": 51})
        self.assertEqual(other["splits"]["test"]["class_counts"], {"0": 1449, "1": 51})
        processed = self.root / "data/processed"
        self.assertEqual(pd.read_csv(processed / "train.csv", header=None).shape, (7000, 9))
        self.assertEqual(pd.read_csv(processed / "holdout.csv", header=None).shape, (1500, 8))
        manifest = pd.read_csv(processed / "split_manifest.csv")
        self.assertTrue(manifest.record_id.is_unique)
        self.assertEqual(len(manifest), 10000)

    def test_client_rejects_all_four_invalid_cases_without_a_transport(self):
        client = InferenceClient(self.root)
        observed = run_invalid_tests(client, self.root / "examples/reading.json", self.root / "invalid.json")
        self.assertEqual(len(observed), 4)
        self.assertTrue(all(item["passed"] for item in observed))
        reading = read_json(self.root / "examples/reading.json")
        self.assertEqual(client.encode(reading), [0, 1, 0, 298.9, 309.1, 1475.0, 42.7, 104.0])

    def test_metrics_agree_with_sklearn_and_threshold_includes_boundary(self):
        actual = [0, 1, 0, 1, 1, 0]
        predicted = decide([0.49, 0.50, 0.51, 0.70, 0.15, 0.01], 0.50)
        observed = binary_metrics(actual, predicted)
        self.assertEqual(observed["confusion_matrix"], confusion_matrix(actual, predicted).tolist())
        self.assertAlmostEqual(observed["f1_failure"], f1_score(actual, predicted))

    def test_mocked_batch_and_recreation_keep_labels_versions_and_scores_aligned(self):
        config = AwsConfig("us-east-1", "example-test-bucket", "IT7207_Capstone",
                           "arn:aws:iam::111122223333:role/ExampleTestRole",
                           "111122223333.dkr.ecr.us-east-1.amazonaws.com/sagemaker-xgboost:1.7-1",
                           "ml.m4.xlarge", "ml.m4.xlarge")
        fake = MockAws()
        jobs = AwsJobs(config, fake)
        run = "fixture"
        model = self.root / "models" / run / "model.tar.gz"
        payload = b"Mock-only fixture used to test transport linkage"
        write_bytes(model, payload)
        digest = sha256_file(model)
        key = "IT7207_Capstone/fixture/model.tar.gz"
        fake.objects[(config.bucket, key)] = payload
        write_json(self.root / "configuration/private/fixture-artifact.json", {"s3_uri": jobs.uri(key), "sha256": digest})
        write_json(self.root / "models/model_config.json", {
            "training_run": run, "container_tag": "1.7-1", "model_sha256": digest, "model_version": "fixture-only",
            "schema_sha256": sha256_file(self.root / "preprocessing/feature_schema.json"), "threshold": 0.50,
        })
        first = run_demonstration(self.root, run, jobs)
        second = run_recreation(self.root, run, jobs)
        self.assertEqual(len(fake.transforms), 2)
        self.assertEqual(len(fake.models), 2)
        self.assertEqual(first["records"], 1506)
        self.assertEqual(second["records"], 6)
        self.assertNotEqual(first["model_name"], second["model_name"])
        out = self.root / "results/predictions/fixture"
        result = read_json(out / "recreation/consistency.json")
        self.assertTrue(result["all_predictions_match"])
        labels = read_labels(self.root / "data/processed/holdout_labels.csv")
        expected_ids = [key for key, _ in labels]
        joined = pd.read_csv(out / "holdout/heldout_evaluation.csv")
        self.assertEqual(joined.record_id.tolist(), expected_ids)
        self.assertEqual(len(read_scores(out / "holdout/raw/holdout.csv.out")), 1500)
        self.assertEqual(resource_name(run, "holdout"), first["job_name"])

    def test_native_archive_loader_reads_only_the_expected_artifact_member(self):
        try:
            import numpy as np
            import xgboost as xgb
        except ImportError:
            self.skipTest("Native XGBoost runtime is optional for local data and client tests")
        if xgb.__version__ != "1.7.4":
            self.skipTest("Native artifact smoke test requires the container's XGBoost build")
        matrix = xgb.DMatrix(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]), label=[0, 0, 1, 1], nthread=1)
        native = xgb.train({"objective": "binary:logistic", "nthread": 1}, matrix, num_boost_round=2)
        data = bytes(native.save_raw())
        artifact = self.root / "toy-smoke-test.tar.gz"
        with tarfile.open(artifact, "w:gz") as bundle:
            member = tarfile.TarInfo("xgboost-model")
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
        digest = sha256_file(artifact)
        loaded = load_validation_model(artifact, digest)
        np.testing.assert_array_equal(native.predict(matrix), loaded.predict(matrix))
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_validation_model(artifact, "invalid-checksum")


if __name__ == "__main__":
    unittest.main()
