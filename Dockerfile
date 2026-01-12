# HRN 3D Face Reconstruction - RunPod Serverless
FROM runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    freeglut3-dev \
    libglew-dev \
    mesa-common-dev \
    build-essential \
    mesa-utils \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /workspace/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir numpy==1.23.5 && \
    pip install --no-cache-dir torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118 && \
    pip install --no-cache-dir tensorflow==2.12.0 && \
    pip install --no-cache-dir opencv-python-headless==4.8.0.76 && \
    pip install --no-cache-dir kornia pillow scipy scikit-image trimesh ninja imageio einops tqdm numba && \
    pip install --no-cache-dir face-alignment && \
    pip install --no-cache-dir runpod

# Install pytorch3d
RUN pip install --no-cache-dir "git+https://github.com/facebookresearch/pytorch3d.git@stable"

# Install nvdiffrast
RUN pip install --no-cache-dir git+https://github.com/NVlabs/nvdiffrast/

# Copy HRN source code
COPY . /workspace/

# Create directory for results
RUN mkdir -p /workspace/results

# Set environment variables
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# Entry point for RunPod
CMD ["python", "-u", "handler.py"]
