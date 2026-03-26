# ── Stage 1: Builder ──────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build-time deps (gcc needed for some pip packages)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy only installed packages from builder
COPY --from=builder /install /usr/local

# Copy project source code
COPY src/ src/
COPY scripts/ scripts/
COPY params.yaml .
COPY dvc.yaml .
COPY dvc.lock .

# Create directories for data and artifacts
RUN mkdir -p data/raw data/processed artifacts

# Default: run the full pipeline
CMD ["bash", "-c", "python scripts/generate_ci_data.py && python src/prepare.py && python src/train.py && python src/evaluate.py"]
