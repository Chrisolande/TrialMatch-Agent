FROM python:3.12-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY evals ./evals
COPY examples ./examples

RUN uv sync --frozen --no-dev \
    && useradd --create-home appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

USER appuser
ENV PYTHONPATH=/app
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "trialmatch", "serve", "--host", "0.0.0.0", "--port", "8000"]
