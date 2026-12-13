FROM lukemathwalker/cargo-chef:latest-rust-1.93.1@sha256:a5dba3bcdb078c5e7697bbbc89d0ff8f6685c9720f7248299849249baea94673 AS chef
FROM rust:1.93.1-trixie@sha256:ecbe59a8408895edd02d9ef422504b8501dd9fa1526de27a45b73406d734d659 AS tools
COPY --from=chef /usr/local/cargo/bin/cargo-chef /usr/local/cargo/bin/cargo-chef
ENV CARGO_BUILD_JOBS=4
WORKDIR /app

FROM tools AS planner
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
RUN rustup run 1.93.1 cargo chef prepare --recipe-path recipe.json

FROM tools AS builder
COPY --from=planner /app/recipe.json ./
RUN cargo chef cook --release --locked --package ge-advisor --recipe-path recipe.json
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY crates ./crates
COPY src ./src
RUN --network=none \
    rustup run 1.93.1 cargo build --offline --locked --release --package ge-advisor \
    && install -d -m 0700 /data && strip target/release/ge-advisor

FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
LABEL io.ge-advisor.runtime="rust"
COPY --from=builder --chown=10001:10001 /data /data
COPY --from=builder /app/target/release/ge-advisor /usr/local/bin/ge-advisor
USER 10001:10001
ENV GE_HOST=0.0.0.0 GE_DB_PATH=/data/ge-advisor.db
EXPOSE 8710
ENTRYPOINT ["/usr/local/bin/ge-advisor"]
CMD ["run"]
