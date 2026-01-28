import sys
import os
import subprocess
import boto3
from datetime import datetime, timezone

# -----------------------------
# Config
# -----------------------------

REGION = os.getenv("AWS_REGION", "us-east-1")

ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"
IMAGE_URI = "995610519414.dkr.ecr.us-east-1.amazonaws.com/distill-the-judge-training:latest"

BUCKET = "distill-the-judge-kartick-us-east-1"

# Pull dataset version from environment (REQUIRED for auditability)
DATASET_VERSION = os.environ.get("DTJ_DATASET_VERSION")
if not DATASET_VERSION:
    print("❌ ERROR: DTJ_DATASET_VERSION not set")
    print("Run in PowerShell first:")
    print("  $env:DTJ_DATASET_VERSION=\"v13-contrast\"")
    sys.exit(1)

TRAIN_S3_URI = f"s3://{BUCKET}/datasets/{DATASET_VERSION}/train.jsonl"
VAL_S3_URI = f"s3://{BUCKET}/datasets/{DATASET_VERSION}/val.jsonl"

INSTANCE_TYPE = "ml.g5.2xlarge"
VOLUME_SIZE = 100
MAX_RUN = 24 * 60 * 60

# -----------------------------
# Git Hash (for artifact traceability)
# -----------------------------

def get_git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "nogit"

GIT_HASH = get_git_hash()

TIMESTAMP = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

JOB_NAME = f"dtj-v3-{DATASET_VERSION}-{GIT_HASH}-{TIMESTAMP}"

# -----------------------------
# SageMaker Client
# -----------------------------

session = boto3.Session(region_name=REGION)
sm = session.client("sagemaker")

print(f"🚀 Launching {JOB_NAME}")
print(f"📦 Dataset: {DATASET_VERSION}")
print(f"🔖 Git hash: {GIT_HASH}")
print(f"🪣 Train S3: {TRAIN_S3_URI}")

# -----------------------------
# Launch
# -----------------------------

try:
    resp = sm.create_training_job(
        TrainingJobName=JOB_NAME,
        RoleArn=ROLE,

        AlgorithmSpecification={
            "TrainingImage": IMAGE_URI,
            "TrainingInputMode": "File",
            "MetricDefinitions": [
                {"Name": "train:loss", "Regex": "'loss': ([0-9\\.]+)"},
                {"Name": "eval:loss", "Regex": "'eval_loss': ([0-9\\.]+)"},
                {"Name": "train:lr", "Regex": "'learning_rate': ([0-9\\.e-]+)"},
                {"Name": "train:epoch", "Regex": "'epoch': ([0-9\\.]+)"}
            ]
        },

        InputDataConfig=[
            {
                "ChannelName": "training",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": TRAIN_S3_URI,
                        "S3DataDistributionType": "FullyReplicated"
                    }
                }
            },
            {
                "ChannelName": "validation",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": VAL_S3_URI,
                        "S3DataDistributionType": "FullyReplicated"
                    }
                }
            }
        ],

        OutputDataConfig={
            "S3OutputPath": f"s3://{BUCKET}/training-output/{JOB_NAME}/"
        },

        ResourceConfig={
            "InstanceType": INSTANCE_TYPE,
            "InstanceCount": 1,
            "VolumeSizeInGB": VOLUME_SIZE
        },

        StoppingCondition={
            "MaxRuntimeInSeconds": MAX_RUN
        },

        Environment={
            "HF_SECRET_NAME": "distill-the-judge/huggingface",
            "AWS_REGION": REGION,
            "DTJ_DATASET_VERSION": DATASET_VERSION,
            "DTJ_GIT_HASH": GIT_HASH
        },

        Tags=[
            {"Key": "Project", "Value": "Distill-The-Judge"},
            {"Key": "Stage", "Value": "V3-Training"},
            {"Key": "Dataset", "Value": DATASET_VERSION},
            {"Key": "GitHash", "Value": GIT_HASH}
        ]
    )

    print(f"✅ Job ARN: {resp['TrainingJobArn']}")

except Exception as e:
    print(f"❌ Failed: {e}")
    sys.exit(1)
