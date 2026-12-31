FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEMO_ONLY=true \
    PORT=8000

WORKDIR /app

# Create non-root user for container security
RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md members.example.yaml ./
COPY src ./src
COPY demo ./demo

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /app/runs \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn minerva_ops.web_review:create_asgi_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
