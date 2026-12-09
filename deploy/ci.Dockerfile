FROM ghcr.io/astral-sh/uv:0.13.8 AS uv
FROM node:22-bookworm-slim AS node
FROM mcr.microsoft.com/powershell:7.5-debian-12@sha256:7ab5bd5ca6f95a3351fa0c6a1205237d57048c94542355aab55519a0861a9b25 AS powershell
FROM python:3.13-slim-trixie
RUN apt-get update && apt-get install --no-install-recommends -y git libicu76 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=powershell /opt/microsoft/powershell/7 /opt/microsoft/powershell/7
ENV PATH="/opt/microsoft/powershell/7:${PATH}"
COPY --from=uv /uv /usr/local/bin/uv
COPY --from=node /usr/local/bin/node /usr/local/bin/node
WORKDIR /check
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --group ml --no-install-project
COPY . .
RUN uv sync --frozen --group ml --no-editable
RUN --network=none --mount=type=tmpfs,target=/tmp,size=1073741824 .venv/bin/ruff check . && .venv/bin/ruff format --check . \
    && node --test tests/*.test.mjs && nice -n 10 .venv/bin/python -m pytest
