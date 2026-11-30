# syntax=docker/dockerfile:1.7
#
# grad-sandboxd: Remote isolated environment daemon for Gradiated
# (Docker/Compose, Kubernetes/Kata, and AWS Firecracker drivers).

FROM python:3.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRAD_SANDBOX_HOST=0.0.0.0 \
    GRAD_SANDBOX_PORT=8790

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl tar gzip \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 grad

WORKDIR /app
COPY pyproject.toml README.md ./
COPY grad_sandboxd ./grad_sandboxd
COPY guest_agent ./guest_agent

RUN pip install --no-cache-dir .

USER 10001:10001
EXPOSE 8790

HEALTHCHECK --interval=10s --timeout=3s --retries=10 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8790/health', timeout=2)"

CMD ["grad-sandboxd"]
