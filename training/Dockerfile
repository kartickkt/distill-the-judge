FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# -----------------------------
# Layer 1: OS Packages (Rarely changes)
# -----------------------------
RUN apt-get update && apt-get install -y \
    git \
    python3 \
    python3-pip \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------
# Layer 2: Core Python + SageMaker
# -----------------------------
RUN pip3 install --upgrade pip sagemaker-training

# -----------------------------
# Layer 3: Heavyweight - PyTorch GPU Stack
# Cached unless you change CUDA or Torch
# -----------------------------
RUN pip3 install --no-cache-dir \
    torch==2.4.0+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# -----------------------------
# Layer 4: Python Dependencies
# -----------------------------
COPY training/requirements.txt /tmp/requirements.txt

RUN pip3 install --no-cache-dir \
    -r /tmp/requirements.txt \
    --extra-index-url https://pypi.org/simple

# -----------------------------
# Layer 5: SageMaker Contract
# -----------------------------
ENV SAGEMAKER_PROGRAM=train.py
ENV SAGEMAKER_SUBMIT_DIRECTORY=/opt/ml/code

WORKDIR /opt/ml/code

# -----------------------------
# Layer 6: Your Code (Fastest changing)
# -----------------------------
COPY training/train.py /opt/ml/code/train.py

# -----------------------------
# Entrypoint
# -----------------------------
ENTRYPOINT ["/usr/local/bin/train"]
