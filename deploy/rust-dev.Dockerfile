FROM ghcr.io/astral-sh/uv:0.13.8 AS uv
FROM rust:1.93.1-trixie@sha256:ecbe59a8408895edd02d9ef422504b8501dd9fa1526de27a45b73406d734d659
RUN rustup component add clippy rustfmt
RUN apt-get update && apt-get install -y --no-install-recommends libpython3-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
RUN uv venv --python /usr/bin/python3 /build-tools \
    && uv pip install --python /build-tools/bin/python maturin==1.16.0
ENV PATH="/build-tools/bin:${PATH}"
