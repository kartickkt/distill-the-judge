import boto3
import json
from datetime import datetime, timezone

REGION = "us-east-1"
ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"


JOB_NAME = f"dtj-api-test-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

print("Submitting minimal training job:", JOB_NAME)

sm = boto3.client("sagemaker", region_name=REGION)

resp = sm.create_training_job(
    TrainingJobName=JOB_NAME,
    RoleArn=ROLE,
    AlgorithmSpecification={
        "TrainingImage": "382416733822.dkr.ecr.us-east-1.amazonaws.com/linear-learner:latest",
        "TrainingInputMode": "File",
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

print("Submitted:")
print(json.dumps(resp, indent=2))



Sagemaker commands:

1) python sagemaker\launch_training_boto3.py

2) aws sagemaker describe-training-job --training-job-name dtj-qlora-20260120-040701 --region us-east-1 (training job name retrieved from step 1)

3) aws logs describe-log-streams --log-group-name /aws/sagemaker/TrainingJobs --log-stream-name-prefix dtj-qlora-20260120-040701

4) aws logs tail /aws/sagemaker/TrainingJobs --log-stream-names dtj-qlora-20260120-174223/algo-1-xxxxxxxxx --follow (log stream name xxxxxxxx from step 3) 




