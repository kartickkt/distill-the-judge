import sys
import os
import boto3
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

# ======================
# CONFIGURATION
# ======================
REGION = os.getenv("AWS_REGION", "us-east-1")

ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"

IMAGE_URI = "995610519414.dkr.ecr.us-east-1.amazonaws.com/distill-the-judge-training:latest"

BUCKET = "distill-the-judge-kartick-us-east-1"

TRAIN_S3_URI = f"s3://{BUCKET}/datasets/v11/train.jsonl"
VAL_S3_URI = f"s3://{BUCKET}/datasets/v11/val.jsonl"

INSTANCE_TYPE = "ml.g5.2xlarge"
VOLUME_SIZE = 100

MAX_RUN = 24 * 60 * 60  # 24 hours

JOB_NAME = f"dtj-qlora-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

# ======================
# AWS CLIENTS
# ======================
session = boto3.Session(
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=REGION
)

sm = session.client("sagemaker")

# ======================
# SUBMIT JOB
# ======================
print(f"🚀 Launching {JOB_NAME}...")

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
                },
                "ContentType": "application/jsonlines"
            },
            {
                "ChannelName": "validation",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": VAL_S3_URI,
                        "S3DataDistributionType": "FullyReplicated"
                    }
                },
                "ContentType": "application/jsonlines"
            }
        ],

        OutputDataConfig={
            "S3OutputPath": f"s3://{BUCKET}/training-output/"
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
            "AWS_REGION": REGION
        },

        Tags=[
            {"Key": "Project", "Value": "Distill-The-Judge"},
            {"Key": "Stage", "Value": "FineTuning"}
        ]
    )

    print(f"✅ Job ARN: {resp['TrainingJobArn']}")

except Exception as e:
    print(f"❌ Failed: {e}")
    sys.exit(1)
