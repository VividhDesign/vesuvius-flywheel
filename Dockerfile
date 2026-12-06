# Reproducible CUDA container for 3D Ink Detection, First Letters, Paris 4 Title, and Grand Prize
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    git \
    curl \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/vesuvius-flywheel

COPY pyproject.toml README.md LICENSE ./
COPY configs ./configs
COPY data ./data
COPY src ./src
COPY tests ./tests
COPY docker-entrypoint.sh ./docker-entrypoint.sh

# Install pinned PyTorch CUDA 12.4 + dinovol-2 upstream + vesuvius-flywheel
RUN python3.12 -m pip install --upgrade pip setuptools wheel && \
    python3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    git clone --depth 1 https://github.com/ScrollPrize/dinovol.git /workspace/upstream/dinovol && \
    python3.12 -m pip install --no-deps -e /workspace/upstream/dinovol && \
    python3.12 -m pip install -e ".[dev]"

RUN chmod +x /workspace/vesuvius-flywheel/docker-entrypoint.sh

ENTRYPOINT ["/workspace/vesuvius-flywheel/docker-entrypoint.sh"]
CMD ["verify-compliance"]
