import sys
import os
import boto3
from datetime import datetime, timezone

REGION = os.getenv("AWS_REGION", "us-east-1")

ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"
IMAGE_URI = "995610519414.dkr.ecr.us-east-1.amazonaws.com/distill-the-judge-training:latest"

BUCKET = "distill-the-judge-kartick-us-east-1"
DATASET_VERSION = "v12-schema2"

TRAIN_S3_URI = f"s3://{BUCKET}/datasets/{DATASET_VERSION}/train.jsonl"
VAL_S3_URI = f"s3://{BUCKET}/datasets/{DATASET_VERSION}/val.jsonl"

INSTANCE_TYPE = "ml.g5.2xlarge"
VOLUME_SIZE = 100
MAX_RUN = 24 * 60 * 60

JOB_NAME = f"dtj-v2-{DATASET_VERSION}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

session = boto3.Session(region_name=REGION)
sm = session.client("sagemaker")

print(f"🚀 Launching {JOB_NAME}")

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
            "DTJ_DATASET_VERSION": DATASET_VERSION
        },

        Tags=[
            {"Key": "Project", "Value": "Distill-The-Judge"},
            {"Key": "Stage", "Value": "V2-Training"},
            {"Key": "Dataset", "Value": DATASET_VERSION}
        ]
    )

    print(f"✅ Job ARN: {resp['TrainingJobArn']}")

except Exception as e:
    print(f"❌ Failed: {e}")
    sys.exit(1)
