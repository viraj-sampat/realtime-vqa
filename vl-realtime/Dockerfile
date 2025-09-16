# CUDA-enabled image via cu124 pip wheels (requires NVIDIA driver supporting CUDA 12.4)
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
# Install Torch/vision/audio first from cu124 index, then the rest
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cu124 \
      torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 && \
    pip install -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["python","-m","src.server.api"]
