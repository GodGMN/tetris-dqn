FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

ARG TORCH_VARIANT=cpu
ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./

# Default CPU wheel (~180MB, fast build); pass TORCH_VARIANT=cuda with docker-compose.gpu.yml for NVIDIA GPU
RUN if [ "$TORCH_VARIANT" = "cuda" ]; then \
      uv sync --frozen --no-dev --no-install-project; \
    else \
      uv venv /app/.venv && \
      uv pip install --python /app/.venv/bin/python --no-cache \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        --index-strategy unsafe-best-match \
        torch numpy fastapi "uvicorn[standard]"; \
    fi

COPY backend ./backend
COPY frontend ./frontend

RUN mkdir -p /app/checkpoints

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "backend.server:app", "--host", "0.0.0.0", "--port", "8000"]
