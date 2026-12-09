FROM ghcr.io/astral-sh/uv:0.13.8 AS uv
FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 advisor \
    && mkdir /data && chown advisor:advisor /data
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
USER advisor
ENV GE_HOST=0.0.0.0 GE_DB_PATH=/data/ge-advisor.db
EXPOSE 8710
CMD ["/app/.venv/bin/python", "-m", "ge_advisor", "run"]
