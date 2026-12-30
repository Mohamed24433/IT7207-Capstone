import argparse
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import boto3
from botocore.exceptions import ClientError

from src.evaluation import read_scores
from src.model import HYPERPARAMETERS, XGBOOST_TAG, assert_prepared_file
from src.schema import read_json, sha256_file, write_bytes, write_json


@dataclass(frozen=True)
class AwsConfig:
    region: str
    bucket: str
    prefix: str
    role_arn: str
    image_uri: str
    training_instance: str
    inference_instance: str

    @classmethod
    def load(cls, path):
        config = cls(**read_json(path))
        if any(not value or not isinstance(value, str) for value in vars(config).values()):
            raise ValueError("Fill all approved AWS settings in a private configuration file")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", config.bucket):
            raise ValueError("Expected the assigned S3 bucket name")
        if not re.fullmatch(r"[A-Za-z0-9_/-]+", config.prefix) or config.prefix.startswith("/"):
            raise ValueError("Expected a project prefix inside the assigned bucket")
        if not config.role_arn.startswith("arn:aws:iam::") or ":role/" not in config.role_arn:
            raise ValueError("Expected the supplied execution role ARN")
        if not config.image_uri.endswith(f"/sagemaker-xgboost:{XGBOOST_TAG}"):
            raise ValueError(f"Use the matching XGBoost {XGBOOST_TAG} training and inference image")
        if f".ecr.{config.region}.amazonaws.com/" not in config.image_uri:
            raise ValueError("XGBoost image and sandbox region differ")
        for instance in (config.training_instance, config.inference_instance):
            if not re.fullmatch(r"ml\.[a-z0-9]+\.[a-z0-9]+", instance):
                raise ValueError("Expected the approved SageMaker instance type")
        return config


@dataclass(frozen=True)
class BatchInput:
    path: Path
    records: int
    labels_sha256: str | None = None


def resource_name(run, operation):
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,23}[a-z0-9])?", run):
        raise ValueError("Choose a run identifier of up to 25 lowercase letters, numbers or hyphens")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", operation):
        raise ValueError("Expected a lowercase AWS operation label")
    name = f"it7207-{run}-{operation}"
    if len(name) > 63:
        raise ValueError("SageMaker resource name is longer than 63 characters")
    return name


def elapsed_seconds(start, end):
    return (end - start).total_seconds() if start is not None and end is not None else None


def lookup(describe, parameter, name):
    try:
        return describe(**{parameter: name})
    except ClientError as error:
        data = error.response["Error"]
        code = data["Code"]
        message = data.get("Message", "").lower()
        if code in {"ResourceNotFound", "ResourceNotFoundException"}:
            return None
        if code == "ValidationException" and any(part in message for part in ("could not find", "not found", "does not exist")):
            return None
        raise


def wait_for_job(describe, parameter, name, status_field, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    while True:
        record = describe(**{parameter: name})
        status = record[status_field]
        if status == "Completed":
            return record
        if status in {"Failed", "Stopped"}:
            raise RuntimeError(f"{name} {status}: {record.get('FailureReason', 'No failure reason returned')}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{name} is {status}. Run the same command to resume monitoring.")
        time.sleep(min(15, max(0, deadline - time.monotonic())))


class AwsJobs:
    def __init__(self, config, session=None):
        self.config = config
        self.session = session or boto3.Session(region_name=config.region)
        self.s3 = self.session.client("s3", region_name=config.region)
        self.sm = self.session.client("sagemaker", region_name=config.region)

    def uri(self, key):
        return f"s3://{self.config.bucket}/{key}"

    def put_file(self, path, key):
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        try:
            self.s3.put_object(Bucket=self.config.bucket, Key=key, Body=content,
                               ContentType="text/csv", Metadata={"sha256": digest}, IfNoneMatch="*")
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"PreconditionFailed", "412"}:
                raise
            existing = self.read_object(key)
            if hashlib.sha256(existing).hexdigest() != digest:
                raise ValueError(f"An existing project input differs from {path.name}") from error
        return digest

    def read_object(self, key):
        with self.s3.get_object(Bucket=self.config.bucket, Key=key)["Body"] as stream:
            return stream.read()

    def project_key(self, url):
        parsed = urlsplit(url)
        key = parsed.path.lstrip("/")
        if parsed.scheme != "s3" or parsed.netloc != self.config.bucket or not key.startswith(f"{self.config.prefix.rstrip('/')}/"):
            raise ValueError("Expected an artifact under the configured project S3 prefix")
        return key

    def train(self, root, run):
        name = resource_name(run, "train")
        train_path = assert_prepared_file(root, "train.csv")
        validation_path = assert_prepared_file(root, "validation.csv")
        split = read_json(root / "results/data/split_summary.json")
        schema_path = root / "preprocessing/feature_schema.json"
        if sha256_file(schema_path) != split["schema_sha256"]:
            raise ValueError("Prepared training inputs do not match saved preprocessing")
        prefix = f"{self.config.prefix.rstrip('/')}/{run}/training"
        channels = []
        for channel, path in [("train", train_path), ("validation", validation_path)]:
            digest = sha256_file(path)
            key = f"{prefix}/input/{channel}/{digest[:16]}/{path.name}"
            self.put_file(path, key)
            channels.append({
                "ChannelName": channel, "ContentType": "text/csv",
                "DataSource": {"S3DataSource": {
                    "S3DataType": "S3Prefix", "S3Uri": self.uri(key), "S3DataDistributionType": "FullyReplicated",
                }},
            })

        request = {
            "TrainingJobName": name, "RoleArn": self.config.role_arn,
            "AlgorithmSpecification": {"TrainingImage": self.config.image_uri, "TrainingInputMode": "File"},
            "InputDataConfig": channels,
            "OutputDataConfig": {"S3OutputPath": self.uri(f"{prefix}/output/")},
            "ResourceConfig": {"InstanceType": self.config.training_instance, "InstanceCount": 1, "VolumeSizeInGB": 10},
            "HyperParameters": HYPERPARAMETERS,
            "StoppingCondition": {"MaxRuntimeInSeconds": 900},
        }
        existing = lookup(self.sm.describe_training_job, "TrainingJobName", name)
        if existing is None:
            self.sm.create_training_job(**request)
        else:
            existing_uris = {item["ChannelName"]: item["DataSource"]["S3DataSource"]["S3Uri"]
                             for item in existing["InputDataConfig"]}
            requested_uris = {item["ChannelName"]: item["DataSource"]["S3DataSource"]["S3Uri"] for item in channels}
            if (existing_uris != requested_uris or existing["HyperParameters"] != HYPERPARAMETERS
                    or existing["AlgorithmSpecification"]["TrainingImage"] != self.config.image_uri
                    or existing["ResourceConfig"]["InstanceType"] != self.config.training_instance
                    or existing["RoleArn"] != self.config.role_arn):
                raise ValueError("This training run name already refers to different inputs or settings")

        completed = wait_for_job(self.sm.describe_training_job, "TrainingJobName", name, "TrainingJobStatus", 1200)
        artifact_url = completed["ModelArtifacts"]["S3ModelArtifacts"]
        artifact_key = self.project_key(artifact_url)
        if not artifact_key.startswith(f"{prefix}/output/"):
            raise ValueError("Training returned an unexpected model artifact path")
        data = self.read_object(artifact_key)
        if not data:
            raise ValueError("The SageMaker model artifact is empty")
        path = root / "models" / run / "model.tar.gz"
        digest = hashlib.sha256(data).hexdigest()
        if path.exists() and sha256_file(path) != digest:
            raise ValueError("The downloaded model differs from the saved artifact for this run")
        write_bytes(path, data)

        result = {
            "service": "Amazon SageMaker Training", "status": "Completed", "job_name": name,
            "model_sha256": digest, "model_bytes": len(data), "container_tag": XGBOOST_TAG,
            "instance": self.config.training_instance, "instance_count": 1,
            "volume_gb": completed["ResourceConfig"]["VolumeSizeInGB"],
            "hyperparameters": HYPERPARAMETERS, "schema_sha256": split["schema_sha256"],
            "training_input_sha256": sha256_file(train_path), "validation_input_sha256": sha256_file(validation_path),
            "training_seconds": completed.get("TrainingTimeInSeconds"),
            "billable_seconds_if_reported": completed.get("BillableTimeInSeconds"),
            "wall_seconds": elapsed_seconds(completed.get("CreationTime"), completed.get("TrainingEndTime")),
        }
        out = root / "results/training" / run
        write_json(root / "configuration/private" / f"{run}-artifact.json", {"s3_uri": artifact_url, "sha256": digest})
        write_json(out / "job.json", result)
        self.save_training_logs(root, name)
        return result

    def save_training_logs(self, root, job_name):
        log_path = root / "configuration/private/training-logs" / f"{job_name}.json"
        logs = self.session.client("logs", region_name=self.config.region)
        try:
            pages = logs.get_paginator("filter_log_events").paginate(
                logGroupName="/aws/sagemaker/TrainingJobs", logStreamNamePrefix=job_name)
            events = [{"timestamp": event["timestamp"], "message": event["message"]}
                      for page in pages for event in page.get("events", [])]
            write_json(log_path, {"events": events, "logs_returned": len(events)})
        except ClientError as error:
            write_json(log_path, {"error_code": error.response["Error"]["Code"]})

    def ensure_model(self, root, run, generation):
        name = resource_name(run, f"model-{generation}")
        frozen = read_json(root / "models/model_config.json")
        artifact = read_json(root / "configuration/private" / f"{run}-artifact.json")
        local_path = root / "models" / run / "model.tar.gz"
        if frozen["training_run"] != run or frozen["container_tag"] != XGBOOST_TAG:
            raise ValueError("Requested deployment does not match the frozen model")
        if not frozen["model_sha256"] == artifact["sha256"] == sha256_file(local_path):
            raise ValueError("Frozen model and saved training artifact checksums differ")
        remote = self.read_object(self.project_key(artifact["s3_uri"]))
        if hashlib.sha256(remote).hexdigest() != frozen["model_sha256"]:
            raise ValueError("The S3 model artifact differs from the selected saved model")

        container = {"Image": self.config.image_uri, "ModelDataUrl": artifact["s3_uri"]}
        existing = lookup(self.sm.describe_model, "ModelName", name)
        if existing is None:
            self.sm.create_model(ModelName=name, PrimaryContainer=container, ExecutionRoleArn=self.config.role_arn)
        elif (any(existing["PrimaryContainer"].get(key) != value for key, value in container.items())
              or existing["ExecutionRoleArn"] != self.config.role_arn):
            raise ValueError("This model name already refers to a different artifact, image or execution role")
        return name

    def batch(self, root, run, purpose, generation, inputs):
        job_name = resource_name(run, purpose)
        if not inputs or any(item.records < 1 for item in inputs):
            raise ValueError("At least one nonempty feature CSV is required")
        if len({item.path.name for item in inputs}) != len(inputs):
            raise ValueError("Transform input files must have distinct base names")
        frozen = read_json(root / "models/model_config.json")
        if sha256_file(root / "preprocessing/feature_schema.json") != frozen["schema_sha256"]:
            raise ValueError("Current preprocessing differs from the frozen feature schema")
        out = root / "results/predictions" / run / purpose
        local_checksums = {item.path.name: sha256_file(item.path) for item in inputs}
        fingerprint = hashlib.sha256(repr(sorted(local_checksums.items())).encode()).hexdigest()[:16]
        prefix = f"{self.config.prefix.rstrip('/')}/{run}/batch/{purpose}"
        input_prefix = f"{prefix}/input/{fingerprint}/"
        output_prefix = f"{prefix}/output/{fingerprint}/"
        for item in inputs:
            recorded = self.put_file(item.path, input_prefix + item.path.name)
            if recorded != local_checksums[item.path.name]:
                raise ValueError("Transform input changed during upload")
        model_name = self.ensure_model(root, run, generation)
        request = {
            "TransformJobName": job_name, "ModelName": model_name,
            "MaxConcurrentTransforms": 1, "MaxPayloadInMB": 1, "BatchStrategy": "SingleRecord",
            "TransformInput": {
                "DataSource": {"S3DataSource": {"S3DataType": "S3Prefix", "S3Uri": self.uri(input_prefix)}},
                "ContentType": "text/csv", "SplitType": "Line",
            },
            "TransformOutput": {"S3OutputPath": self.uri(output_prefix), "Accept": "text/csv", "AssembleWith": "Line"},
            "TransformResources": {"InstanceType": self.config.inference_instance, "InstanceCount": 1},
        }
        existing = lookup(self.sm.describe_transform_job, "TransformJobName", job_name)
        if existing is None:
            self.sm.create_transform_job(**request)
        elif (existing["ModelName"] != model_name
              or existing["TransformInput"]["DataSource"]["S3DataSource"]["S3Uri"] != self.uri(input_prefix)
              or existing["TransformOutput"]["S3OutputPath"] != self.uri(output_prefix)
              or existing["TransformResources"]["InstanceType"] != self.config.inference_instance):
            raise ValueError("This transform job name already refers to different inputs or settings")

        completed = wait_for_job(self.sm.describe_transform_job, "TransformJobName", job_name, "TransformJobStatus", 1200)
        file_results = {}
        for item in inputs:
            filename = item.path.name
            output = out / "raw" / f"{filename}.out"
            payload = self.read_object(output_prefix + f"{filename}.out")
            write_bytes(output, payload)
            if len(read_scores(output)) != item.records:
                raise ValueError(f"SageMaker output count does not match the submitted rows for {filename}")
            file_results[filename] = {
                "records": item.records, "input_sha256": local_checksums[filename],
                "output_sha256": sha256_file(output), "labels_sha256": item.labels_sha256,
                "input_bytes": item.path.stat().st_size, "output_bytes": output.stat().st_size,
            }
        result = {
            "service": "Amazon SageMaker Batch Transform", "status": "Completed", "job_name": job_name,
            "model_name": model_name, "model_version": frozen["model_version"],
            "model_sha256": frozen["model_sha256"], "threshold": frozen["threshold"],
            "instance": self.config.inference_instance, "instance_count": 1,
            "records": sum(item.records for item in inputs), "files": file_results,
            "wall_seconds": elapsed_seconds(completed.get("CreationTime"), completed.get("TransformEndTime")),
            "active_seconds": elapsed_seconds(completed.get("TransformStartTime"), completed.get("TransformEndTime")),
        }
        write_json(out / "job.json", result)
        return out, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the capstone model in the authorized SageMaker sandbox")
    parser.add_argument("run")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    print(AwsJobs(AwsConfig.load(args.config)).train(Path("."), args.run))
