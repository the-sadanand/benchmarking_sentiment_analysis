FROM python:3.11-slim

WORKDIR /app

# Install system deps and build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy and install Python deps (with extended timeout for PyTorch)
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    -r requirements.txt

# Copy source
COPY src/ ./src/
COPY run_pipeline.py .

# Create output dir
RUN mkdir -p results logs

# Cache HuggingFace models in image layer if desired (optional)
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
ENV HF_XET_HIGH_PERFORMANCE=1

CMD ["python", "run_pipeline.py"]
