# Portable container specification for itoa (newly selected compatible Linux base).
# Exact recovered macOS arm64 host versions are documented in environment/constraints-py3.12-macos-arm64.txt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    ITOA_DATA_ROOT=/data \
    ITOA_RESULTS_ROOT=/workspace/validation_outputs

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        poppler-utils \
        r-base-core \
        build-essential \
        libcurl4-openssl-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml MANIFEST.in README.md ./
COPY environment/requirements.txt environment/requirements.txt
COPY src/ src/

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r environment/requirements.txt \
    && pip install --no-cache-dir --no-deps -e .

COPY . /workspace

CMD ["./run_all.sh", "check-env"]
