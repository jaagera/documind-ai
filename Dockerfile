
# --------------------------------------------------
# BUILD STAGE
# --------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --prefix=/install \
    -r requirements.txt


# --------------------------------------------------
# PRODUCTION STAGE
# --------------------------------------------------
FROM python:3.12-slim AS production

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHROMA_DIR=/app/chroma_db \
    STORAGE_DIR=/app/storage \
    UPLOAD_DIR=/app/storage/uploads

WORKDIR /app

# Install runtime libraries required by native dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python dependencies.
COPY --from=builder /install /usr/local

# Create a dedicated non-root application user.
RUN groupadd --system appuser \
    && useradd --system --gid appuser --no-create-home appuser \
    && mkdir -p /app/storage /app/chroma_db \
    && chown -R appuser:appuser /app

# Copy application files.
COPY --chown=appuser:appuser . .

# Run without root privileges.
USER appuser

EXPOSE 8000

# Container health monitoring.
HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=5)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
