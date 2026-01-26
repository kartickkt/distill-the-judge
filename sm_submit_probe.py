import boto3
import json
from datetime import datetime, timezone

REGION = "us-east-1"
ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"
JOB_NAME = f"dtj-probe-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

sm = boto3.client("sagemaker", region_name=REGION)

print("Submitting probe job:", JOB_NAME)

resp = sm.create_training_job(
    TrainingJobName=JOB_NAME,
    RoleArn=ROLE,
    AlgorithmSpecification={
        "TrainingImage": "382416733822.dkr.ecr.us-east-1.amazonaws.com/linear-learner:latest",
        "TrainingInputMode": "File"
    },
    OutputDataConfig={
        "S3OutputPath": "s3://distill-the-judge-kartick-us-east-1/training-output/"
    },
    ResourceConfig={
        "InstanceType": "ml.m5.large",
        "InstanceCount": 1,
        "VolumeSizeInGB": 5
    },
    StoppingCondition={
        "MaxRuntimeInSeconds": 300
    }
)

print("Response:")
print(json.dumps(resp, indent=2))
