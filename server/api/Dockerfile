# syntax=docker/dockerfile:1.7
# Build from the repository root (the UI imports the TypeScript SDK's sources):
#   docker build -f server/api/Dockerfile -t grad-server .
# Dockerfile.dockerignore next to this file keeps the context to what it copies.

FROM node:22-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS ui
WORKDIR /src/server/ui
RUN corepack enable && corepack prepare pnpm@10.34.5 --activate

COPY server/ui/package.json server/ui/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY sdks/typescript/src /src/sdks/typescript/src
COPY server/ui/index.html server/ui/vite.config.ts server/ui/tsconfig.json ./
COPY server/ui/public ./public
COPY server/ui/src ./src
RUN pnpm exec vite build

FROM rust:1.97-bookworm@sha256:0e2bcaef56d041a486784e54104a81aebe0da44bd03019bd70bc0401e42e4a97 AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY spec/openapi.yaml spec/openapi.yaml
COPY auth/rust auth/rust
COPY sdks/rust sdks/rust
COPY sdks/python/grad/validators.py sdks/python/grad/_errors.py sdks/python/grad/
COPY cli cli
COPY core core
COPY tests/harness tests/harness
COPY server/api/migrations server/api/migrations
COPY server/store server/store
COPY server/trainer/Cargo.toml server/trainer/build.rs server/trainer/requirements.txt server/trainer/requirements-*.lock server/trainer/
COPY server/trainer/grad_trainer server/trainer/grad_trainer
COPY server/trainer/src server/trainer/src
COPY server/rust server/rust
COPY --from=ui /src/server/ui/dist server/ui/dist
# No cache mount: PR and release builds share a builder cache, and a mount is writable by any
# build (a dependency's build script included) without changing the cache key.
RUN GRAD_UI_ASSETS=/src/server/ui/dist cargo build --locked --release -p grad-server --bin grad-server --features grad-server/kms

FROM debian:bookworm-slim@sha256:e67eeead736ff7bbe258ef088bff683635c561b1fcfefad0806c1df4ab49ce0e AS runtime
COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=builder /src/target/release/grad-server /usr/local/bin/grad-server
RUN apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/* \
    && install -d -o 1000 -g 1000 /var/lib/grad
WORKDIR /var/lib/grad
ENV HOST=0.0.0.0 PORT=8787 GRAD_STORAGE_DIR=/var/lib/grad
USER 1000:1000
EXPOSE 8787
HEALTHCHECK --interval=15s --timeout=3s --start-period=200s --retries=3 \
  CMD ["grad-server", "health", "live"]
CMD ["grad-server"]
