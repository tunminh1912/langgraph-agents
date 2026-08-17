FROM python:3.12-slim

# Cài uv để dùng lock file y hệt local
RUN pip install --no-cache-dir uv==0.9.7

WORKDIR /app

# Copy lock file trước để cache layer
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY . .

EXPOSE 2024

# `langgraph dev` là in-memory; production nên dùng `langgraph up` với Postgres.
CMD ["uv", "run", "langgraph", "dev", "--host", "0.0.0.0", "--port", "2024", "--no-browser"]
