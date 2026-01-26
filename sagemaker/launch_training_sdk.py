"""
ARCHIVED

This launcher uses the SageMaker Python SDK.
We switched to direct boto3 control-plane calls for:
- Better Windows compatibility
- Cleaner job lifecycle debugging
- Explicit API visibility

Kept for future pipeline / tuning job integration.
-------------------------------------------------------------------------------------------------------------------

Control-plane launcher for Distill-the-Judge QLoRA training.

This script:
- Verifies AWS identity and permissions
- Validates dataset presence in S3
- Validates training container in ECR
- Provisions GPU infrastructure via SageMaker
- Injects secure secrets
- Launches containerized training runtime

This script does NOT perform training.
It only controls infrastructure and job submission.
"""

import sys
import boto3
import sagemaker
from sagemaker.estimator import Estimator
from sagemaker.session import Session
from datetime import datetime, timezone

# ======================
# CONFIG
# ======================

REGION = "us-east-1"

ROLE = "arn:aws:iam::995610519414:role/distill-the-judge-sagemaker-role"

IMAGE_URI = "995610519414.dkr.ecr.us-east-1.amazonaws.com/distill-the-judge-training:latest"
BUCKET = "distill-the-judge-kartick-us-east-1"

DATASET_KEY = "datasets/v11/logic_audit.jsonl"
MANIFEST_KEY = "datasets/v11/manifest.json"

INSTANCE_TYPE = "ml.g5.2xlarge"
VOLUME_SIZE = 100  # GB
MAX_RUN = 24 * 60 * 60  # seconds

JOB_NAME = f"dtj-qlora-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

# ======================
# UTIL
# ======================

def fail(msg):
    print(f"\n❌ {msg}\n")
    sys.exit(1)

def phase(msg):
    print(f"\n=== {msg} ===\n")

# ======================
# PRE-FLIGHT CHECKS
# ======================

def check_aws_identity(sts_client):
    try:
        ident = sts_client.get_caller_identity()
        print(f"✅ AWS Identity: {ident['Arn']}")
    except Exception as e:
        fail(f"Cannot validate AWS credentials: {e}")

def check_s3_object(s3_client, bucket, key):
    try:
        s3_client.head_object(Bucket=bucket, Key=key)
        print(f"✅ S3 OK: s3://{bucket}/{key}")
    except Exception as e:
        fail(f"S3 object not found or inaccessible: s3://{bucket}/{key}\n{e}")

def parse_ecr_image(image_uri: str):
    """
    Supports repo names with or without slashes.
    Example:
      995610519414.dkr.ecr.us-east-1.amazonaws.com/distill-the-judge-training:latest
    """
    try:
        path = image_uri.split(".amazonaws.com/")[1]
        repo, tag = path.rsplit(":", 1)
        return repo, tag
    except Exception:
        fail(f"Invalid ECR image URI format: {image_uri}")

def check_ecr_image(ecr_client, image_uri):
    repo, tag = parse_ecr_image(image_uri)
    try:
        ecr_client.describe_images(
            repositoryName=repo,
            imageIds=[{"imageTag": tag}]
        )
        print(f"✅ ECR image found: {image_uri}")
    except Exception as e:
        fail(f"ECR image not found or inaccessible: {image_uri}\n{e}")

def check_sagemaker_api(sm_client):
    try:
        sm_client.list_training_jobs(MaxResults=1)
        print("✅ SageMaker API reachable (CreateTrainingJob permission likely OK)")
    except Exception as e:
        fail(
            "SageMaker API unreachable or missing permissions.\n"
            "Required permissions include:\n"
            "  - sagemaker:CreateTrainingJob\n"
            "  - sagemaker:ListTrainingJobs\n"
            "  - iam:PassRole\n\n"
            f"Error:\n{e}"
        )

# ======================
# MAIN
# ======================

phase("Distill-the-Judge | SageMaker Training Launcher")

# Pin region everywhere — no implicit defaults
boto_session = boto3.Session(region_name=REGION)

sts = boto_session.client("sts")
s3 = boto_session.client("s3")
ecr = boto_session.client("ecr")
sm_api = boto_session.client("sagemaker")

# ---- Identity & Access ----
phase("Validating AWS Control Plane")
check_aws_identity(sts)
check_sagemaker_api(sm_api)

# ---- Data Plane ----
phase("Validating Dataset")
check_s3_object(s3, BUCKET, DATASET_KEY)
check_s3_object(s3, BUCKET, MANIFEST_KEY)

# ---- Container Plane ----
phase("Validating Training Image")
check_ecr_image(ecr, IMAGE_URI)

# ---- Launch Summary ----
phase("Launch Configuration")
print(f"Job Name : {JOB_NAME}")
print(f"Region  : {REGION}")
print(f"Instance: {INSTANCE_TYPE}")
print(f"Dataset : s3://{BUCKET}/{DATASET_KEY}")
print(f"Output  : s3://{BUCKET}/training-output/")

# ---- SageMaker Session ----
sm_session = Session(boto_session=boto_session)

# ======================
# ESTIMATOR
# ======================

estimator = Estimator(
    image_uri=IMAGE_URI,
    role=ROLE,
    instance_count=1,
    instance_type=INSTANCE_TYPE,
    volume_size=VOLUME_SIZE,
    max_run=MAX_RUN,
    output_path=f"s3://{BUCKET}/training-output/",
    environment={
        "DATASET_S3": f"s3://{BUCKET}/{DATASET_KEY}",
        "MANIFEST_S3": f"s3://{BUCKET}/{MANIFEST_KEY}",
        "HF_SECRET_NAME": "distill-the-judge/huggingface",
        "JOB_NAME": JOB_NAME,
        "AWS_REGION": REGION,
    },
    sagemaker_session=sm_session
)

# ======================
# SUBMIT JOB
# ======================

phase("Submitting Training Job")

estimator.fit(
    job_name=JOB_NAME,
    wait=True,
    logs=True
)
