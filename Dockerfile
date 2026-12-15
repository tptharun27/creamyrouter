FROM rust:1.85-slim-bookworm AS builder
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /app/target/release/creamy-router /usr/local/bin/creamy-router
COPY config ./config
COPY web ./web
ENV CREAMY_HOST=0.0.0.0
ENV CREAMY_PORT=8080
EXPOSE 8080
VOLUME ["/app/data"]
CMD ["creamy-router"]
