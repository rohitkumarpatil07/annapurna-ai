FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN grep -vE '^(torch|torchvision|torchaudio)([=<>!~].*)?$' requirements.txt > requirements.docker.txt && \
    pip install --no-cache-dir -r requirements.docker.txt && \
    rm requirements.docker.txt

COPY . .

RUN mkdir -p static/outputs/uploads static/outputs/crops static/outputs/thumbs static/outputs/exports

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
