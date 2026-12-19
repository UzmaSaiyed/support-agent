# Backend image (Step 13). ONE image runs three things, chosen by the command in
# docker-compose.prod.yml: the API (default CMD below), the MCP tool server, and one-off scripts
# (seed_db). One image = one build, and all three always run the same code version.
#
# Secrets are NEVER in the image: .dockerignore keeps .env out of the build, and there is no
# ENV/ARG with a key here. Anyone who gets the image (or `docker history`) sees no secret.
# The values arrive at RUN time from the server's .env through compose's env_file.

# Exact tag (not "3.12" or "latest"): the same Dockerfile builds the same Python next month.
# slim = Debian without compilers/docs (~130 MB instead of ~1 GB). All our deps ship wheels
# (psycopg[binary] included), so nothing needs compiling.
FROM python:3.12.16-slim-trixie

# PYTHONUNBUFFERED: logs appear in `docker compose logs` at once, not in 4 KB chunks.
# PYTHONDONTWRITEBYTECODE: no .pyc files written in the container.
# PIP_NO_CACHE_DIR: pip's download cache would only make the image bigger.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies BEFORE copying our code. Docker caches each step (layer): changing a .py
# file then reuses the cached pip install layer, so a rebuild takes seconds, not minutes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only the code that runs on the server. Tests, evals, docs and the frontend stay out.
COPY app/ app/
COPY scripts/ scripts/

# Run as a normal user, not root. If someone ever found a bug that lets them run code in this
# container, they would not be root inside it.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# --host 0.0.0.0: listen on the container's network (127.0.0.1 would be unreachable from Caddy).
# This port is NOT published to the internet; only Caddy (same Docker network) can reach it.
# --proxy-headers + --forwarded-allow-ips "*": take the customer's real IP from Caddy's
# X-Forwarded-For header (needed for the per-IP rate limit). Trusting "*" is safe ONLY because
# nothing outside the Docker network can reach this port.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
