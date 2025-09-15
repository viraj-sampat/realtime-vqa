# GPU image (for CPU only, switch to python:3.11-slim and adjust torch install)
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["python","-m","src.server.api"]
