# OdontoAi Voice - Dockerfile
# Otimizado para CPU (sem GPU)

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    libsndfile1 \
    portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY client/ ./client/
COPY data/ ./data/
COPY scripts/ ./scripts/

# Cache dos modelos
RUN mkdir -p /root/.cache/kokoro-onnx /root/.cache/huggingface

EXPOSE 8080 8090

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Start script cuida de ambos os servicos
CMD ["./scripts/start.sh"]
