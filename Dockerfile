# syntax=docker/dockerfile:1

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/runtime \
    EVAL_CASES_PATH=/app/data/eval_cases.jsonl \
    REGRESSIONS_PATH=/app/data/regressions.jsonl \
    EVAL_REPORT_PATH=/app/data/eval_report.json \
    PORT=8000

WORKDIR /app

# Install dependencies first so source edits do not invalidate the pip layer.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Committed demo artifacts: the eval dataset, baseline report and regression cases.
COPY data/eval_cases.jsonl data/regressions.jsonl data/eval_report.json ./data/

# Run as a non-root user. /app/runtime holds the audit log and checkpoints.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/runtime \
    && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"]

CMD ["uvicorn", "intake_resolution.api:app", "--host", "0.0.0.0", "--port", "8000"]
