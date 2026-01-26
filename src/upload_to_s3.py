import boto3
import os
from pathlib import Path
from dotenv import load_dotenv

# Load credentials from .env
load_dotenv()

# --- CONFIG ---
BUCKET = "distill-the-judge-kartick-us-east-1"
# Path to the folder created by your prepare_instructions.py script
LOCAL_DATA_DIR = Path("data/datasets/v11/prepared")
# The prefix (folder name) in S3
S3_PREFIX = "datasets/v11"

def upload_data():
    session = boto3.Session(
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION", "us-east-1")
    )
    s3 = session.client('s3')

    if not LOCAL_DATA_DIR.exists():
        print(f"❌ Error: {LOCAL_DATA_DIR} does not exist. Run prepare_instructions.py first!")
        return

    print(f"🚀 Starting upload to s3://{BUCKET}/{S3_PREFIX}...")

    # Upload both train.jsonl and val.jsonl
    for file_path in LOCAL_DATA_DIR.glob("*.jsonl"):
        s3_key = f"{S3_PREFIX}/{file_path.name}"
        print(f"Uploading {file_path.name}...")
        s3.upload_file(str(file_path), BUCKET, s3_key)

    print("✅ All files uploaded successfully!")

if __name__ == "__main__":
    upload_data()