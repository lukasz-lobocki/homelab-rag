FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag ./rag

RUN useradd --system --uid 10001 --no-create-home rag
USER rag

# `docker compose run --rm ingester <command>` runs any CLI command, e.g. `status`.
ENTRYPOINT ["python", "-m", "rag"]
CMD ["loop"]
