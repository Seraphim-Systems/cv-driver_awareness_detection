FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
  PIP_NO_CACHE_DIR=off \
  POETRY_VIRTUALENVS_CREATE=false

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
  build-essential \
  curl \
  ffmpeg \
  libgl1 \
  libgles2 \
  libegl1 \
  libglib2.0-0 \
  ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifest first for caching
COPY requirements.txt ./

# Install all dependencies (fastapi + uvicorn are in requirements.txt)
RUN pip install --upgrade pip setuptools wheel \
  && pip install -r requirements.txt

# Copy application source
COPY . /app

# Non-root user
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
