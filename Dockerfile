FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
  PIP_NO_CACHE_DIR=off \
  POETRY_VIRTUALENVS_CREATE=false

RUN apt-get update \
  && apt-get install -y --no-install-recommends \
  build-essential \
  ffmpeg \
  libgl1 \
  libglib2.0-0 \
  ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency manifest first for caching
COPY requirements.txt ./

# Lightweight webserver deps (FastAPI + Uvicorn)
RUN pip install --upgrade pip setuptools wheel \
  && pip install -r requirements.txt \
  && pip install fastapi "uvicorn[standard]"

# Copy application source
COPY . /app

# Non-root user
RUN useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
