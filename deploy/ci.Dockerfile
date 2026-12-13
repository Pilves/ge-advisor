FROM ghcr.io/astral-sh/uv:0.13.8 AS uv
FROM rust:1.93.1-trixie@sha256:ecbe59a8408895edd02d9ef422504b8501dd9fa1526de27a45b73406d734d659 AS rust
RUN rustup component add clippy rustfmt
RUN apt-get update && apt-get install -y --no-install-recommends libpython3-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
RUN uv venv --python /usr/bin/python3 /build-tools \
    && uv pip install --python /build-tools/bin/python maturin==1.16.0
ENV PATH="/build-tools/bin:${PATH}"
ENV CARGO_BUILD_JOBS=4
WORKDIR /check
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
# Keep an immutable copy of the exact fetched registry for offline steps.
# BuildKit may evict or hand concurrent builds different cache mounts.
RUN --mount=type=cache,target=/fetch/registry,sharing=locked \
    CARGO_HOME=/fetch cargo fetch --locked \
    && cp -a /fetch/registry /usr/local/cargo/
COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
# Git archives use commit dates. A queued commit can have older timestamps
# than a previous build in the shared target cache. Refresh local sources and
# embedded assets on every cache miss so Cargo only reuses dependencies.
RUN --network=none --mount=type=cache,target=/check/target,sharing=locked \
    find crates src tests -exec touch {} + \
    && CARGO_NET_OFFLINE=true nice -n 10 scripts/check-rust \
    && CARGO_NET_OFFLINE=true nice -n 10 scripts/build-rust-wheel --compatibility linux --out /wheels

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
COPY --from=rust /wheels /wheels
COPY . .
RUN uv sync --frozen --group ml --no-editable
RUN --network=none --mount=type=tmpfs,target=/tmp,size=1073741824 .venv/bin/ruff check . && .venv/bin/ruff format --check . \
    && node --test tests/*.test.mjs && nice -n 10 .venv/bin/python -m pytest
# Verify the published study interface independently. Keep the two
# environments separate from editable source imports.
RUN --network=none --mount=type=tmpfs,target=/tmp,size=1073741824 \
    uv pip install --offline --no-deps --reinstall --python .venv/bin/python /wheels/*.whl \
    && .venv/bin/python -c 'from ge_advisor import _ge; print(_ge.__file__)' \
    && nice -n 10 .venv/bin/python -m pytest
